"""Unified audio preprocessing utilities for TinyFrog.

All preprocessing (pretrain, finetune, inference) uses the same Mel spectrogram
pipeline to ensure feature consistency across the training pipeline.
"""
import torch
import torchaudio
from pathlib import Path
from typing import Tuple, Optional


# ── Constants ──────────────────────────────────────────────────────────────
SAMPLE_RATE = 16000
N_MELS = 64
N_FFT = 1024
HOP_LENGTH = 160

# For 4s audio at 16kHz: ~400 timesteps after STFT
EXPECTED_TIME_STEPS = int(SAMPLE_RATE * 4.0 / HOP_LENGTH)  # = 400


class MelFeatureExtractor:
    """Convert raw waveform to log-Mel spectrogram (dB scale).
    
    This is the SINGLE source of truth for spectrogram extraction.
    Output: [1, 64, time_steps], values in dB range [-35, 0].
    """

    def __init__(
        self,
        sample_rate: int = SAMPLE_RATE,
        n_mels: int = N_MELS,
        n_fft: int = N_FFT,
        hop_length: int = HOP_LENGTH,
        min_db: float = -35.0,
    ):
        self.sample_rate = sample_rate
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
        )
        self.min_db = min_db

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Args:
            waveform: [channels, samples] audio tensor
            
        Returns:
            Log-Mel spectrogram: [1, n_mels, time_steps]
        """
        mel = self.mel_spec(waveform)
        # Convert to dB scale (10 * log10)
        log_spec = torch.log10(mel.clamp(min=1e-10)) * 10.0
        # Clamp and handle NaN/Inf
        log_spec = torch.nan_to_num(log_spec, nan=self.min_db, posinf=0.0, neginf=self.min_db)
        log_spec = torch.clamp(log_spec, min=self.min_db)
        return log_spec

    def waveform_to_spectrogram(self, waveform: torch.Tensor) -> torch.Tensor:
        """Alias for __call__."""
        return self(waveform)


def load_audio(
    file_path: str,
    sample_rate: int = SAMPLE_RATE,
    mono: bool = True,
) -> Tuple[torch.Tensor, int]:
    """Load and standardize an audio file.
    
    Args:
        file_path: Path to audio file
        sample_rate: Target sample rate
        mono: Convert to mono if stereo
        
    Returns:
        waveform: [1, samples] tensor
        sr: Actual sample rate after processing
    """
    waveform, sr = torchaudio.load(str(file_path))

    # Validate
    if torch.isnan(waveform).any() or torch.isinf(waveform).any():
        raise ValueError(f"Invalid audio data in {file_path}")

    # Resample
    if sr != sample_rate:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=sample_rate)(waveform)
        sr = sample_rate

    # Mono
    if mono and waveform.shape[0] > 1:
        waveform = waveform[:1]

    return waveform, sr


def chunk_waveform(
    waveform: torch.Tensor,
    chunk_samples: int,
    overlap_ratio: float = 0.5,
) -> list:
    """Split waveform into overlapping chunks.
    
    Args:
        waveform: [1, samples] tensor
        chunk_samples: Number of samples per chunk
        overlap_ratio: Overlap between chunks (0.0 to 1.0)
        
    Returns:
        List of chunk tensors, each [1, chunk_samples]
    """
    stride = max(1, int(chunk_samples * (1 - overlap_ratio)))
    chunks = []

    start = 0
    while start + chunk_samples <= waveform.shape[1]:
        chunk = waveform[:, start : start + chunk_samples]
        chunks.append(chunk)
        start += stride

    # Handle remainder if it's long enough (at least half a second)
    min_remainder = int(SAMPLE_RATE * 0.5)
    if start < waveform.shape[1]:
        remainder = waveform[:, start:]
        if remainder.shape[1] >= min_remainder:
            # Pad to exact chunk size
            padding = chunk_samples - remainder.shape[1]
            chunks.append(torch.nn.functional.pad(remainder, (0, padding)))

    return chunks


def chunk_waveform_centered(
    waveform: torch.Tensor,
    chunk_samples: int,
    num_chunks: int = 1,
) -> list:
    """Extract centered chunks from a waveform.
    
    For short files (< chunk_samples), pads to exact length.
    For longer files, extracts evenly spaced chunks.
    
    Args:
        waveform: [1, samples] tensor
        chunk_samples: Number of samples per chunk
        num_chunks: Number of chunks to extract
        
    Returns:
        List of chunk tensors
    """
    total_samples = waveform.shape[1]

    if total_samples <= chunk_samples:
        # Pad short files
        padding = chunk_samples - total_samples
        return [torch.nn.functional.pad(waveform, (0, padding))]

    # Evenly spaced chunks
    chunks = []
    segment_len = total_samples // num_chunks
    for i in range(num_chunks):
        center = (i + 0.5) * segment_len
        start = max(0, int(center) - chunk_samples // 2)
        start = min(start, total_samples - chunk_samples)
        chunk = waveform[:, start : start + chunk_samples]
        if chunk.shape[1] < chunk_samples:
            padding = chunk_samples - chunk.shape[1]
            chunk = torch.nn.functional.pad(chunk, (0, padding))
        chunks.append(chunk)

    return chunks


def pad_waveform(waveform: torch.Tensor, target_samples: int) -> torch.Tensor:
    """Pad waveform to target length."""
    if waveform.shape[1] >= target_samples:
        return waveform
    padding = target_samples - waveform.shape[1]
    return torch.nn.functional.pad(waveform, (0, padding))


# ── Backward-compatible legacy API ─────────────────────────────────────
# These maintain compatibility with existing code/tests.

import os as _os
from pathlib import Path as _Path
from typing import Tuple as _Tuple
import multiprocessing as _mp
from functools import partial as _partial


class AudioPreprocessor:
    """Legacy alias: wraps MelFeatureExtractor for backward compat."""

    def __init__(self, sample_rate=16000, n_mels=64, n_fft=1024, hop_length=160):
        self.sample_rate = sample_rate
        self._extractor = MelFeatureExtractor(
            sample_rate=sample_rate, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length,
        )
        # Expose transform for compat
        self.transform = self._extractor.mel_spec

    def __call__(self, waveform):
        mel = self._extractor.mel_spec(waveform)
        return torch.log2(mel + 1e-8)


def process_audio_file(file_path, data_dir, output_dir, chunk_len, overlap):
    """Legacy: process single audio file to chunks (same as before v2)."""
    try:
        waveform, sr = torchaudio.load(str(file_path))
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return
    if torch.isnan(waveform).any() or torch.isinf(waveform).any():
        print(f"Warning: {file_path} contains NaN/Inf, skipping.")
        return
    if waveform.shape[1] < sr * 0.1:
        print(f"Warning: {file_path} too short, skipping.")
        return
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)(waveform)
        sr = 16000
    window_size = int(chunk_len * sr)
    stride = max(1, int(window_size * (1 - overlap)))
    if stride > window_size:
        return
    try:
        unfolded = waveform.unfold(1, window_size, stride)
        n_chunks, actual_ws = unfolded.shape[1], unfolded.shape[2]
    except Exception:
        return
    output_dir = _Path(output_dir)
    relative_path = _Path(file_path).relative_to(data_dir)
    parent_dirs = "_".join(relative_path.parent.parts)
    if parent_dirs:
        parent_dirs += "_"
    for i in range(n_chunks):
        chunk = unfolded[:, i, :]
        fname = f"{parent_dirs}{_Path(file_path).stem}_{i:04d}.wav"
        try:
            torchaudio.save(str(output_dir / fname), chunk, sr)
        except Exception:
            continue
    remainder_start = n_chunks * stride
    if remainder_start < waveform.shape[1]:
        remainder = waveform[:, remainder_start:]
        if remainder.shape[1] >= sr * 0.5:
            fname = f"{parent_dirs}{_Path(file_path).stem}_{n_chunks:04d}_remainder.wav"
            try:
                torchaudio.save(str(output_dir / fname), remainder, sr)
            except Exception:
                pass


def chunk_audio(data_dir, output_dir, chunk_len=4.0, overlap=0.5, extensions=None, num_workers=12):
    """Legacy: batch chunk audio files from a directory."""
    if extensions is None:
        extensions = ['.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.wma']
    data_dir = _Path(data_dir)
    output_dir = _Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    audio_files = []
    for ext in extensions:
        audio_files.extend(data_dir.rglob(f"*{ext}"))
        audio_files.extend(data_dir.rglob(f"*{ext.upper()}"))
    print(f"Found {len(audio_files)} audio files in {data_dir}")
    process_func = _partial(process_audio_file, data_dir=data_dir, output_dir=output_dir,
                           chunk_len=chunk_len, overlap=overlap)
    if num_workers > 1:
        ctx = _mp.get_context('spawn')
        with ctx.Pool(processes=num_workers) as pool:
            pool.map(process_func, audio_files)
    else:
        for f in audio_files:
            process_func(f)


def get_chunk_paths(chunk_dir):
    """Legacy: get all chunk wav file paths."""
    return [str(f) for f in _Path(chunk_dir).rglob("*.wav")]
