"""Tests for training/dataset.py - Dataset classes for audio classification."""
import pytest
import torch
from torch.utils.data import DataLoader
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.dataset import (
    FrogNoiseDataset,
    ChunkedFrogNoiseDataset,
    LabeledAudioDataset,
    LazyLabeledAudioDataset,
    BioacousticsDataset,
    OnTheFlyChunkDataset,
    get_finetune_dataloader,
    get_dataloader,
)


# ─── FrogNoiseDataset Tests ───────────────────────────────────────────────

class TestFrogNoiseDataset:
    """Tests for the binary classification dataset."""

    def test_init_basic(self, tmp_audio_dir):
        dataset = FrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise"
        )
        assert len(dataset) > 0

    def test_init_only_frog_dir(self, tmp_audio_dir):
        """Should work with only frog directory (no noise)."""
        dataset = FrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir="/nonexistent/noise"
        )
        assert len(dataset) > 0
        # All labels should be 1 (frog)
        for i in range(len(dataset)):
            _, label = dataset[i]
            assert label == 1

    def test_init_only_noise_dir(self, tmp_audio_dir):
        """Should work with only noise directory."""
        dataset = FrogNoiseDataset(
            frog_dir="/nonexistent/frog",
            noise_dir=tmp_audio_dir / "noise"
        )
        assert len(dataset) > 0
        # All labels should be 0 (noise)
        for i in range(len(dataset)):
            _, label = dataset[i]
            assert label == 0

    def test_init_both_nonexistent(self):
        """Both directories missing should give empty dataset."""
        dataset = FrogNoiseDataset(
            frog_dir="/nonexistent/frog",
            noise_dir="/nonexistent/noise"
        )
        assert len(dataset) == 0

    def test_getitem_returns_spectrogram_and_label(self, tmp_audio_dir):
        dataset = FrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise"
        )
        spec, label = dataset[0]
        assert isinstance(spec, torch.Tensor)
        assert spec.ndim == 3
        assert spec.shape[0] == 1  # channels
        assert spec.shape[1] == 64  # n_mels

    def test_getitem_labels_correct(self, tmp_audio_dir):
        dataset = FrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise"
        )
        for i in range(len(dataset)):
            _, label = dataset[i]
            assert label in (0, 1)

    def test_getitem_no_nan_inf(self, tmp_audio_dir):
        dataset = FrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise"
        )
        for i in range(len(dataset)):
            spec, _ = dataset[i]
            assert not torch.isnan(spec).any()
            assert not torch.isinf(spec).any()

    def test_getitem_custom_params(self, tmp_audio_dir):
        """Test with custom n_mels and sample_rate."""
        dataset = FrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise",
            n_mels=128,
            sample_rate=16000
        )
        spec, _ = dataset[0]
        assert spec.shape[1] == 128

    def test_dataloader_integration(self, tmp_audio_dir):
        """Dataset should work with DataLoader."""
        dataset = FrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise"
        )
        loader = DataLoader(dataset, batch_size=2, shuffle=True, num_workers=0)
        for batch_spec, batch_labels in loader:
            assert batch_spec.ndim == 4  # [batch, ch, mels, time]
            assert batch_labels.ndim == 1
            break

    def test_stereo_file_handling(self, tmp_audio_dir):
        """Stereo files should be converted to mono."""
        dataset = FrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise"
        )
        # The stereo file we created in conftest should load fine
        for i in range(len(dataset)):
            spec, label = dataset[i]
            assert spec.shape[0] == 1

    def test_short_file_handling(self, tmp_audio_dir):
        """Short files should still produce valid spectrograms."""
        dataset = FrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise"
        )
        for i in range(len(dataset)):
            spec, label = dataset[i]
            assert spec.ndim == 3


# ─── ChunkedFrogNoiseDataset Tests ────────────────────────────────────────

class TestChunkedFrogNoiseDataset:
    """Tests for the chunking dataset."""

    def test_init(self, tmp_audio_dir):
        dataset = ChunkedFrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise"
        )
        assert len(dataset) > 0

    def test_getitem_returns_valid_data(self, tmp_audio_dir):
        dataset = ChunkedFrogNoiseDataset(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise",
            chunk_duration=4.0
        )
        for i in range(min(5, len(dataset))):
            spec, label = dataset[i]
            assert isinstance(spec, torch.Tensor)
            assert spec.ndim == 3

    def test_chunk_parameters(self, tmp_audio_dir):
        """Test with different chunk durations."""
        for duration in [2.0, 4.0]:
            dataset = ChunkedFrogNoiseDataset(
                frog_dir=tmp_audio_dir / "frog",
                noise_dir=tmp_audio_dir / "noise",
                chunk_duration=duration
            )
            assert dataset.chunk_samples == int(duration * 16000)

    def test_overlap_parameter(self, tmp_audio_dir):
        """Test with different overlap ratios."""
        for overlap in [0.0, 0.25, 0.5]:
            dataset = ChunkedFrogNoiseDataset(
                frog_dir=tmp_audio_dir / "frog",
                noise_dir=tmp_audio_dir / "noise",
                chunk_duration=4.0,
                overlap=overlap
            )
            expected_stride = int(int(4.0 * 16000) * (1 - overlap))
            assert dataset.stride_samples == max(1, expected_stride)


# ─── LabeledAudioDataset Tests ────────────────────────────────────────────

class TestLabeledAudioDataset:
    """Tests for the labeled audio dataset with chunking."""

    def test_init(self, tmp_audio_dir):
        samples = [
            (str(tmp_audio_dir / "frog" / "frog_call_0000.wav"), 1),
            (str(tmp_audio_dir / "noise" / "noise_0000.wav"), 0),
        ]
        dataset = LabeledAudioDataset(samples, chunk_duration=4.0)
        assert len(dataset) > 0

    def test_getitem(self, tmp_audio_dir):
        samples = [
            (str(tmp_audio_dir / "frog" / "frog_call_0000.wav"), 1),
        ]
        dataset = LabeledAudioDataset(samples, chunk_duration=4.0)
        spec, label = dataset[0]
        assert spec.ndim == 3

    def test_short_file_padding(self, tmp_audio_dir):
        """Short files should be padded to chunk duration."""
        samples = [
            (str(tmp_audio_dir / "frog" / "short_frog_0000.wav"), 1),
        ]
        dataset = LabeledAudioDataset(samples, chunk_duration=4.0)
        spec, label = dataset[0]
        assert spec.ndim == 3
        assert not torch.isnan(spec).any()

    def test_multiple_chunks(self, tmp_audio_dir):
        """Multiple chunks from same file should be accessible."""
        samples = [
            (str(tmp_audio_dir / "noise" / "noise_0000.wav"), 0),
        ]
        dataset = LabeledAudioDataset(samples, chunk_duration=4.0)
        # ~3 chunks per file by default
        for i in range(min(3, len(dataset))):
            spec, label = dataset[i]
            assert spec.ndim == 3


# ─── LazyLabeledAudioDataset Tests ────────────────────────────────────────

class TestLazyLabeledAudioDataset:
    """Tests for the lazy-loaded dataset (one chunk per file)."""

    def test_init(self, tmp_audio_dir):
        samples = [
            (str(tmp_audio_dir / "frog" / f"frog_call_{i:04d}.wav"), 1)
            for i in range(5)
        ]
        dataset = LazyLabeledAudioDataset(samples)
        assert len(dataset) == 5

    def test_getitem(self, tmp_audio_dir):
        samples = [
            (str(tmp_audio_dir / "frog" / "frog_call_0000.wav"), 1),
            (str(tmp_audio_dir / "noise" / "noise_0000.wav"), 0),
        ]
        dataset = LazyLabeledAudioDataset(samples)
        spec, label = dataset[0]
        assert spec.ndim == 3
        assert label == 1

    def test_middle_chunk_extraction(self, tmp_audio_dir):
        """Should take a chunk from the middle of the file."""
        samples = [
            (str(tmp_audio_dir / "noise" / "noise_0000.wav"), 0),
        ]
        dataset = LazyLabeledAudioDataset(samples)
        spec, _ = dataset[0]
        assert not torch.isnan(spec).any()

    def test_short_file_padding(self, tmp_audio_dir):
        """Short files should be padded."""
        samples = [
            (str(tmp_audio_dir / "frog" / "short_frog_0000.wav"), 1),
        ]
        dataset = LazyLabeledAudioDataset(samples)
        spec, label = dataset[0]
        assert spec.ndim == 3

    def test_len_matches_samples(self, tmp_audio_dir):
        """Lazy dataset length should equal number of samples."""
        samples = [
            (str(tmp_audio_dir / "frog" / f"frog_call_{i:04d}.wav"), 1)
            for i in range(5)
        ] + [
            (str(tmp_audio_dir / "noise" / f"noise_{i:04d}.wav"), 0)
            for i in range(5)
        ]
        dataset = LazyLabeledAudioDataset(samples)
        assert len(dataset) == 10

    def test_nonexistent_file_error_handling(self):
        """Non-existent files should return dummy data."""
        samples = [("/nonexistent/file.wav", 0)]
        dataset = LazyLabeledAudioDataset(samples)
        spec, label = dataset[0]
        assert spec.ndim == 3


# ─── BioacousticsDataset Tests ────────────────────────────────────────────

class TestBioacousticsDataset:
    """Tests for the bioacoustics dataset."""

    def test_init(self, tmp_audio_dir):
        dataset = BioacousticsDataset(audio_dir=tmp_audio_dir / "frog")
        assert len(dataset) > 0

    def test_getitem(self, tmp_audio_dir):
        dataset = BioacousticsDataset(audio_dir=tmp_audio_dir / "frog")
        spec, label = dataset[0]
        assert spec.ndim == 3
        # All labels are 0 for unlabeled data
        assert label == 0

    def test_custom_n_mels(self, tmp_audio_dir):
        dataset = BioacousticsDataset(audio_dir=tmp_audio_dir / "frog", n_mels=128)
        spec, _ = dataset[0]
        assert spec.shape[1] == 128

    def test_empty_directory(self, tmp_path):
        """Empty directory should give empty dataset."""
        empty = tmp_path / "empty"
        empty.mkdir()
        dataset = BioacousticsDataset(audio_dir=empty)
        assert len(dataset) == 0


# ─── OnTheFlyChunkDataset Tests ───────────────────────────────────────────

class TestOnTheFlyChunkDataset:
    """Tests for the on-the-fly chunking dataset."""

    def test_init(self, tmp_audio_dir):
        dataset = OnTheFlyChunkDataset(audio_dir=tmp_audio_dir / "frog")
        assert len(dataset) > 0

    def test_getitem(self, tmp_audio_dir):
        dataset = OnTheFlyChunkDataset(audio_dir=tmp_audio_dir / "frog")
        spec, label = dataset[0]
        assert spec.ndim == 3
        assert label == 0

    def test_chunk_parameters(self, tmp_audio_dir):
        for chunk_len in [2.0, 4.0]:
            dataset = OnTheFlyChunkDataset(
                audio_dir=tmp_audio_dir / "frog",
                chunk_len=chunk_len
            )
            assert dataset.chunk_samples == int(chunk_len * 16000)

    def test_overlap_stride(self, tmp_audio_dir):
        dataset = OnTheFlyChunkDataset(
            audio_dir=tmp_audio_dir / "frog",
            overlap=0.5
        )
        expected_stride = int(int(4.0 * 16000) * (1 - 0.5))
        assert dataset.stride == expected_stride


# ─── DataLoader Factory Functions Tests ───────────────────────────────────

class TestDataLoaderFactories:
    """Tests for dataloader factory functions."""

    def test_get_dataloader(self, tmp_audio_dir):
        loader = get_dataloader(
            audio_dir=tmp_audio_dir / "frog",
            batch_size=2,
            num_workers=0
        )
        assert loader is not None
        for batch_spec, batch_labels in loader:
            assert batch_spec.ndim == 4
            break

    def test_get_finetune_dataloader(self, tmp_audio_dir):
        """Test train/val split dataloaders."""
        train_loader, val_loader = get_finetune_dataloader(
            frog_dir=tmp_audio_dir / "frog",
            noise_dir=tmp_audio_dir / "noise",
            batch_size=2,
            num_workers=0,
            split_ratio=0.8
        )
        assert train_loader is not None
        assert val_loader is not None
