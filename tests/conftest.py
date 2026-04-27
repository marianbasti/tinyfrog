"""Shared fixtures for TinyFrog tests."""
import pytest
import torch
import torchaudio
import soundfile as sf
import numpy as np
from pathlib import Path
import tempfile
import os


@pytest.fixture
def tmp_audio_dir(tmp_path):
    """Create temporary directory with synthetic audio WAV files."""
    sample_rate = 16000

    # Create subdirectories for frog and noise
    frog_dir = tmp_path / "frog"
    noise_dir = tmp_path / "noise"
    frog_dir.mkdir(parents=True)
    noise_dir.mkdir(parents=True)

    def create_wav(directory, prefix, count=5, duration=4.0):
        for i in range(count):
            # Generate synthetic audio (different frequency per file)
            t = np.linspace(0, duration, int(duration * sample_rate), dtype=np.float32)
            freq = 100 + i * 50  # Different frequency per file
            waveform = 0.5 * np.sin(2 * np.pi * freq * t).astype(np.float32)
            # Add some noise
            waveform += 0.05 * np.random.randn(len(waveform)).astype(np.float32)

            path = directory / f"{prefix}_{i:04d}.wav"
            sf.write(str(path), waveform, sample_rate)

    create_wav(frog_dir, "frog_call", count=5, duration=4.0)
    create_wav(noise_dir, "noise", count=5, duration=4.0)

    # Add some short files (less than 4 seconds) to test padding
    for i in range(2):
        t = np.linspace(0, 1.0, int(1.0 * sample_rate), dtype=np.float32)
        waveform = 0.3 * np.sin(2 * np.pi * 300 * t).astype(np.float32)
        path = frog_dir / f"short_frog_{i:04d}.wav"
        sf.write(str(path), waveform, sample_rate)

    # Add a stereo file to test mono conversion
    t = np.linspace(0, 4.0, int(4.0 * sample_rate), dtype=np.float32)
    left = 0.5 * np.sin(2 * np.pi * 200 * t).astype(np.float32)
    right = 0.5 * np.sin(2 * np.pi * 210 * t).astype(np.float32)
    stereo_waveform = np.column_stack([left, right])
    sf.write(str(frog_dir / "stereo_frog_0000.wav"), stereo_waveform, sample_rate)

    return tmp_path


@pytest.fixture
def tmp_chunk_dir(tmp_path):
    """Create temporary directory for chunk outputs."""
    chunk_dir = tmp_path / "chunks"
    chunk_dir.mkdir(parents=True)
    return chunk_dir


@pytest.fixture
def dummy_input():
    """Return a dummy spectrogram input tensor [batch=2, channels=1, height=64, width=400]."""
    return torch.randn(2, 1, 64, 400)


@pytest.fixture
def single_input():
    """Return a single spectrogram input tensor."""
    return torch.randn(1, 1, 64, 400)


@pytest.fixture
def dummy_waveform():
    """Return a synthetic audio waveform [channels=1, samples=64000] (4s at 16kHz)."""
    sample_rate = 16000
    duration = 4.0
    t = np.linspace(0, duration, int(duration * sample_rate), dtype=np.float32)
    waveform = 0.5 * np.sin(2 * np.pi * 200 * t).astype(np.float32)
    return torch.from_numpy(waveform).unsqueeze(0)  # [1, samples]


@pytest.fixture
def dummy_embeddings():
    """Return dummy embeddings array (100 samples x 128 features)."""
    np.random.seed(42)
    return np.random.randn(100, 128).astype(np.float32)


@pytest.fixture
def dummy_labels():
    """Return dummy cluster labels for test embeddings."""
    np.random.seed(42)
    labels = np.random.randint(0, 5, size=100)
    return labels
