"""Data preprocessing utilities for TinyFrog project."""
import torchaudio
import torch
import os
from pathlib import Path
import multiprocessing
from functools import partial


def process_audio_file(file_path, data_dir, output_dir, chunk_len, overlap):
    """
    Process a single audio file to create chunks.

    Args:
        file_path: Path to the audio file to process
        data_dir: Root directory containing audio files
        output_dir: Directory to save chunks
        chunk_len: Length of each chunk in seconds
        overlap: Overlap ratio between chunks
    """
    try:
        waveform, sr = torchaudio.load(str(file_path))
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return

    # Check for NaN or infinite values in the loaded audio
    if torch.isnan(waveform).any() or torch.isinf(waveform).any():
        print(f"Warning: {file_path} contains NaN or Inf values, skipping.")
        return

    # Check for empty or too short audio
    if waveform.shape[1] < sr * 0.1:  # Less than 0.1 seconds at original sample rate
        print(f"Warning: {file_path} is too short to be processed, skipping.")
        return

    # Resample to 16kHz if needed
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)
        waveform = resampler(waveform)
        sr = 16000

    # Calculate stride and window size in samples
    window_size = int(chunk_len * sr)
    stride = int(window_size * (1 - overlap))

    # Ensure we don't have negative stride
    stride = max(1, stride)

    # Check that stride is not too large (which could cause issues)
    if stride > window_size:
        print(f"Warning: Invalid stride for {file_path}, skipping.")
        return

    # Unfold creates the sliding window slices
    # Shape: [Channels, N_Chunks * Window_Size] -> [Channels, N_Chunks, Window_Size]
    try:
        unfolded = waveform.unfold(1, window_size, stride)
        n_chunks, actual_window_size = unfolded.shape[1], unfolded.shape[2]
    except Exception as e:
        print(f"Error during unfolding for {file_path}: {e}")
        return

    # Save each chunk as a new file
    # Preserve directory structure in output
    relative_path = file_path.relative_to(data_dir)
    parent_dirs = "_".join(relative_path.parent.parts)  # Flatten directory structure
    if parent_dirs:
        parent_dirs = parent_dirs + "_"

    for i in range(n_chunks):
        chunk = unfolded[:, i, :]  # Shape: [channels, window_size] - correct for torchaudio.save
        output_filename = f"{parent_dirs}{file_path.stem}_{i:04d}.wav"
        output_path = output_dir / output_filename
        try:
            torchaudio.save(str(output_path), chunk, sr)
        except Exception as e:
            print(f"Error saving chunk {output_filename} from {file_path}: {e}")
            continue

    # Handle remaining audio that doesn't fit in full chunks
    remainder_start = n_chunks * stride
    if remainder_start < waveform.shape[1]:
        remainder = waveform[:, remainder_start:]
        if remainder.shape[1] >= sr * 0.5:  # At least 0.5 seconds
            output_filename = f"{parent_dirs}{file_path.stem}_{n_chunks:04d}_remainder.wav"
            output_path = output_dir / output_filename
            try:
                torchaudio.save(str(output_path), remainder, sr)
            except Exception as e:
                print(f"Error saving remainder chunk {output_filename} from {file_path}: {e}")


def chunk_audio(data_dir, output_dir, chunk_len=4.0, overlap=0.5, extensions=None, num_workers=12):
    """
    Slices audio files from a directory (including subdirectories) into smaller chunks for processing using multiprocessing.

    Args:
        data_dir: Directory containing audio files (including subdirectories)
        output_dir: Directory to save chunks
        chunk_len: Length of each chunk in seconds (default 4.0s)
        overlap: Overlap ratio between chunks (default 0.5 = 50%)
        extensions: List of audio file extensions to include (default: common audio formats)
        num_workers: Number of worker processes to use (default 12)
    """
    if extensions is None:
        extensions = ['.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.wma']

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Recursively find all audio files
    audio_files = []
    for ext in extensions:
        audio_files.extend(data_dir.rglob(f"*{ext}"))
        audio_files.extend(data_dir.rglob(f"*{ext.upper()}"))  # Also look for uppercase extensions

    print(f"Found {len(audio_files)} audio files in {data_dir} (including subdirectories)")

    # Create partial function with fixed parameters
    process_func = partial(process_audio_file,
                          data_dir=data_dir,
                          output_dir=output_dir,
                          chunk_len=chunk_len,
                          overlap=overlap)

    # Use multiprocessing for parallel processing, or sequential if num_workers <= 1
    if num_workers > 1:
        # Use 'spawn' context to avoid fork-related deadlocks in test environments
        ctx = multiprocessing.get_context('spawn')
        with ctx.Pool(processes=num_workers) as pool:
            pool.map(process_func, audio_files)
    else:
        for audio_file in audio_files:
            process_func(audio_file)


def get_chunk_paths(chunk_dir):
    """Helper function to get all chunk file paths."""
    chunk_dir = Path(chunk_dir)
    return [str(f) for f in chunk_dir.rglob("*.wav")]


class AudioPreprocessor:
    """Preprocesses audio for the TinyFrog model."""
    
    def __init__(self, sample_rate=16000, n_mels=64, n_fft=1024, hop_length=160):
        """
        Initializes the preprocessor with MelSpectrogram parameters.
        
        Args:
            sample_rate: Target sample rate (16kHz for efficiency)
            n_mels: Number of mel filterbanks
            n_fft: FFT size
            hop_length: Hop length for STFT
        """
        self.sample_rate = sample_rate
        self.transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate, 
            n_fft=n_fft, 
            hop_length=hop_length, 
            n_mels=n_mels
        )
        
    def __call__(self, waveform):
        """
        Applies MelSpectrogram transformation to waveform.
        
        Args:
            waveform: Audio waveform tensor of shape [channels, samples]
            
        Returns:
            Log-scaled Mel spectrogram of shape [channels, n_mels, time]
        """
        # Apply Mel spectrogram
        mel_spec = self.transform(waveform)
        
        # Apply log scaling (log2 with small epsilon to avoid log(0))
        log_spec = torch.log2(mel_spec + 1e-8)
        
        return log_spec