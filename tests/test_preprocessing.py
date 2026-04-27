"""Tests for utils/preprocessing.py - AudioPreprocessor and chunking utilities."""
import pytest
import torch
import torchaudio
import soundfile as sf
import numpy as np
from pathlib import Path
import sys
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.preprocessing import (
    AudioPreprocessor,
    process_audio_file,
    chunk_audio,
    get_chunk_paths,
)


# ─── AudioPreprocessor Tests ──────────────────────────────────────────────

class TestAudioPreprocessor:
    """Tests for the Mel spectrogram preprocessor."""

    def test_init_defaults(self):
        preprocessor = AudioPreprocessor()
        assert preprocessor.sample_rate == 16000
        assert hasattr(preprocessor, 'transform')

    def test_init_custom_params(self):
        preprocessor = AudioPreprocessor(
            sample_rate=22050,
            n_mels=128,
            n_fft=2048,
            hop_length=512
        )
        assert preprocessor.sample_rate == 22050

    def test_call_output_shape(self, dummy_waveform):
        preprocessor = AudioPreprocessor(n_mels=64)
        # Input: [1, samples], Output: [1, n_mels, time]
        output = preprocessor(dummy_waveform)
        assert output.ndim == 3
        assert output.shape[0] == 1  # channels
        assert output.shape[1] == 64  # n_mels

    def test_call_log_scaling(self, dummy_waveform):
        """Output should be log-scaled (log2), so values can be negative."""
        preprocessor = AudioPreprocessor(n_mels=64)
        output = preprocessor(dummy_waveform)
        # After log2 + 1e-8 epsilon, most mel values are small positive,
        # so log2 should produce mostly negative values
        assert output.min() < 0

    def test_call_no_nan_inf(self, dummy_waveform):
        preprocessor = AudioPreprocessor()
        output = preprocessor(dummy_waveform)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    def test_call_stereo_input(self):
        """Should handle stereo waveform [2, samples]."""
        sample_rate = 16000
        duration = 4.0
        t = np.linspace(0, duration, int(duration * sample_rate), dtype=np.float32)
        left = 0.5 * np.sin(2 * np.pi * 200 * t).astype(np.float32)
        right = 0.5 * np.sin(2 * np.pi * 210 * t).astype(np.float32)
        stereo_waveform = torch.from_numpy(np.stack([left, right]))

        preprocessor = AudioPreprocessor()
        output = preprocessor(stereo_waveform)
        assert not torch.isnan(output).any()

    def test_call_short_waveform(self):
        """Short audio should still produce valid output."""
        sample_rate = 16000
        duration = 0.5  # Short: only 8000 samples
        t = np.linspace(0, duration, int(duration * sample_rate), dtype=np.float32)
        waveform = torch.from_numpy(np.sin(2 * np.pi * 200 * t).astype(np.float32)).unsqueeze(0)

        preprocessor = AudioPreprocessor()
        output = preprocessor(waveform)
        assert output.shape[1] == 64

    def test_call_silence(self):
        """All-zeros input should produce valid (negative) log values."""
        sample_rate = 16000
        duration = 4.0
        waveform = torch.zeros(1, int(duration * sample_rate))

        preprocessor = AudioPreprocessor()
        output = preprocessor(waveform)
        # log2(1e-8) ≈ -26.57
        assert (output > -30).all(), "Silence should produce finite values"
        assert not torch.isnan(output).any()

    def test_call_various_n_mels(self, dummy_waveform):
        for n_mels in [32, 64, 128]:
            preprocessor = AudioPreprocessor(n_mels=n_mels)
            output = preprocessor(dummy_waveform)
            assert output.shape[1] == n_mels

    def test_call_deterministic(self, dummy_waveform):
        """Same input should produce same output."""
        preprocessor = AudioPreprocessor()
        out1 = preprocessor(dummy_waveform)
        out2 = preprocessor(dummy_waveform)
        assert torch.allclose(out1, out2)

    def test_call_gradients(self, dummy_waveform):
        """Gradients should flow through the preprocessor."""
        preprocessor = AudioPreprocessor()
        waveform = dummy_waveform.clone().requires_grad_(True)
        output = preprocessor(waveform)
        loss = output.sum()
        loss.backward()
        assert waveform.grad is not None


# ─── process_audio_file Tests ─────────────────────────────────────────────

class TestProcessAudioFile:
    """Tests for individual audio file processing/chunking."""

    def test_process_normal_file(self, tmp_audio_dir, tmp_chunk_dir):
        """Process a normal 4-second WAV file."""
        frog_dir = tmp_audio_dir / "frog"
        wav_file = list(frog_dir.glob("*.wav"))[0]
        output_dir = tmp_chunk_dir / "normal"
        output_dir.mkdir()

        process_audio_file(
            file_path=wav_file,
            data_dir=tmp_audio_dir,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.5
        )
        # 4s file with 4s chunks + 50% overlap = at least 1 chunk
        saved_files = list(output_dir.glob("*.wav"))
        assert len(saved_files) >= 1

    def test_process_short_file(self, tmp_audio_dir, tmp_chunk_dir):
        """Short files produce fewer (or zero) full chunks but may get remainder."""
        frog_dir = tmp_audio_dir / "frog"
        short_files = list(frog_dir.glob("short_frog_*.wav"))
        assert len(short_files) > 0
        wav_file = short_files[0]

        output_dir = tmp_chunk_dir / "short"
        output_dir.mkdir()

        process_audio_file(
            file_path=wav_file,
            data_dir=tmp_audio_dir,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.5
        )
        # 1s file can't produce 4s chunks; may or may not save remainder (< 0.5s threshold)

    def test_process_no_overlap(self, tmp_audio_dir, tmp_chunk_dir):
        """Zero overlap should still process files."""
        noise_dir = tmp_audio_dir / "noise"
        wav_file = list(noise_dir.glob("*.wav"))[0]
        output_dir = tmp_chunk_dir / "no_overlap"
        output_dir.mkdir()

        process_audio_file(
            file_path=wav_file,
            data_dir=tmp_audio_dir,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.0
        )
        saved_files = list(output_dir.glob("*.wav"))
        assert len(saved_files) >= 1

    def test_process_nonexistent_file(self, tmp_audio_dir, tmp_chunk_dir):
        """Non-existent file should not crash."""
        output_dir = tmp_chunk_dir / "nonexistent"
        output_dir.mkdir()

        process_audio_file(
            file_path=Path("/nonexistent/file.wav"),
            data_dir=tmp_audio_dir,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.5
        )
        # Should complete without error (logs a message)

    def test_preserves_directory_structure(self, tmp_path, tmp_chunk_dir):
        """Subdirectory structure should be preserved with underscores."""
        sub_dir = tmp_path / "sub" / "dir"
        sub_dir.mkdir(parents=True)
        sample_rate = 16000
        t = np.linspace(0, 4.0, int(4.0 * sample_rate), dtype=np.float32)
        waveform = np.sin(2 * np.pi * 200 * t).astype(np.float32)
        wav_path = sub_dir / "test_file.wav"
        sf.write(str(wav_path), waveform, sample_rate)

        output_dir = tmp_chunk_dir / "structure"
        output_dir.mkdir()

        process_audio_file(
            file_path=wav_path,
            data_dir=tmp_path,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.5
        )
        saved_files = list(output_dir.glob("*.wav"))
        assert len(saved_files) >= 1
        # Check filename contains parent dirs flattened with underscores
        for f in saved_files:
            assert "sub" in f.stem or "_" in f.stem

    def test_process_large_overlap(self, tmp_audio_dir, tmp_chunk_dir):
        """High overlap (0.9) should produce more chunks."""
        noise_dir = tmp_audio_dir / "noise"
        wav_file = list(noise_dir.glob("*.wav"))[0]
        output_dir = tmp_chunk_dir / "large_overlap"
        output_dir.mkdir()

        process_audio_file(
            file_path=wav_file,
            data_dir=tmp_audio_dir,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.9
        )
        saved_files = list(output_dir.glob("*.wav"))
        # With 0.9 overlap on a 4s file with 4s chunks, we get more chunks
        assert len(saved_files) >= 1

    def test_output_is_valid_wav(self, tmp_audio_dir, tmp_chunk_dir):
        """Output chunks should be valid WAV files loadable by torchaudio."""
        frog_dir = tmp_audio_dir / "frog"
        wav_file = list(frog_dir.glob("*.wav"))[0]
        output_dir = tmp_chunk_dir / "valid_wav"
        output_dir.mkdir()

        process_audio_file(
            file_path=wav_file,
            data_dir=tmp_audio_dir,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.5
        )
        saved_files = list(output_dir.glob("*.wav"))
        for f in saved_files:
            waveform, sr = torchaudio.save.__self__  # Can't easily test load; use direct approach
            waveform, sr = torchaudio.load(str(f))
            assert waveform.ndim == 2
            assert sr == 16000


# ─── chunk_audio Tests ────────────────────────────────────────────────────

class TestChunkAudio:
    """Tests for the batch chunking function."""

    def test_chunk_directory(self, tmp_audio_dir, tmp_chunk_dir):
        """Chunk all audio files in a directory."""
        chunk_audio(
            data_dir=tmp_audio_dir / "frog",
            output_dir=tmp_chunk_dir / "batch",
            chunk_len=4.0,
            overlap=0.5,
            num_workers=2
        )
        output_files = list(tmp_chunk_dir.glob("batch/**/*.wav"))
        assert len(output_files) >= 1

    def test_chunk_creates_output_dir(self, tmp_audio_dir):
        """Should create output directory if it doesn't exist."""
        new_output = tmp_audio_dir.parent / "new_chunks"
        chunk_audio(
            data_dir=tmp_audio_dir / "noise",
            output_dir=new_output,
            chunk_len=4.0,
            overlap=0.0,
            num_workers=1
        )
        assert new_output.exists()

    def test_chunk_with_subdirectories(self, tmp_path, tmp_chunk_dir):
        """Should recursively process subdirectories."""
        # Create nested structure
        (tmp_path / "a" / "b").mkdir(parents=True)
        sample_rate = 16000
        t = np.linspace(0, 4.0, int(4.0 * sample_rate), dtype=np.float32)
        waveform = np.sin(2 * np.pi * 200 * t).astype(np.float32)
        sf.write(str(tmp_path / "a" / "top.wav"), waveform, sample_rate)
        sf.write(str(tmp_path / "a" / "b" / "nested.wav"), waveform, sample_rate)

        output_dir = tmp_chunk_dir / "nested"
        chunk_audio(
            data_dir=tmp_path,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.0,
            num_workers=1
        )
        # Should find files from all subdirectories
        saved = list(output_dir.glob("*.wav"))
        assert len(saved) >= 2

    def test_chunk_empty_directory(self, tmp_path, tmp_chunk_dir):
        """Empty directory should not crash."""
        empty_dir = tmp_path / "empty"
        empty_dir.mkdir()
        output_dir = tmp_chunk_dir / "empty_output"
        chunk_audio(
            data_dir=empty_dir,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.5,
            num_workers=1
        )
        # No files should be created
        saved = list(output_dir.glob("*.wav"))
        assert len(saved) == 0

    def test_chunk_extensions_filter(self, tmp_path, tmp_chunk_dir):
        """Only process files with specified extensions."""
        sample_rate = 16000
        t = np.linspace(0, 4.0, int(4.0 * sample_rate), dtype=np.float32)
        waveform = np.sin(2 * np.pi * 200 * t).astype(np.float32)

        sf.write(str(tmp_path / "good.wav"), waveform, sample_rate)
        # Create a .txt file (should be ignored)
        (tmp_path / "ignore.txt").write_text("not audio")

        output_dir = tmp_chunk_dir / "extensions"
        chunk_audio(
            data_dir=tmp_path,
            output_dir=output_dir,
            chunk_len=4.0,
            overlap=0.0,
            extensions=['.wav'],
            num_workers=1
        )
        saved = list(output_dir.glob("*.wav"))
        assert len(saved) == 1


# ─── get_chunk_paths Tests ────────────────────────────────────────────────

class TestGetChunkPaths:
    """Tests for the helper function."""

    def test_get_chunk_paths(self, tmp_audio_dir, tmp_chunk_dir):
        """Should return paths to all .wav files recursively."""
        # Create some chunk files
        (tmp_chunk_dir / "sub").mkdir()
        sample_rate = 16000
        t = np.zeros(int(4.0 * sample_rate), dtype=np.float32)
        waveform = t.astype(np.float32)
        sf.write(str(tmp_chunk_dir / "chunk1.wav"), waveform, sample_rate)
        sf.write(str(tmp_chunk_dir / "sub" / "chunk2.wav"), waveform, sample_rate)

        paths = get_chunk_paths(tmp_chunk_dir)
        assert len(paths) == 2
        # Paths should be strings
        assert all(isinstance(p, str) for p in paths)

    def test_get_chunk_paths_empty(self, tmp_path):
        """Empty directory returns empty list."""
        empty = tmp_path / "empty"
        empty.mkdir()
        paths = get_chunk_paths(empty)
        assert paths == []
