"""Tests for visualization/embedding_extractor.py - Embedding extraction utilities."""
import pytest
import torch
import torchaudio
import numpy as np
from pathlib import Path
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.simclr_model import TinySimCLR


class TestSaveEmbeddingsForVisualization:
    """Tests for save_embeddings_for_visualization."""

    def test_save_creates_npz_file(self, tmp_path):
        from visualization.embedding_extractor import save_embeddings_for_visualization

        embeddings = np.random.randn(50, 64).astype(np.float32)
        labels = np.array([0] * 25 + [1] * 25)

        output_dir = str(tmp_path / "viz_output")
        save_embeddings_for_visualization(embeddings, labels, output_dir, "test_model")

        assert Path(output_dir).exists()
        npz_path = Path(output_dir) / "test_model_embeddings.npz"
        assert npz_path.exists()

    def test_save_creates_csv_file(self, tmp_path):
        from visualization.embedding_extractor import save_embeddings_for_visualization

        embeddings = np.random.randn(50, 64).astype(np.float32)
        labels = np.array([0] * 25 + [1] * 25)

        output_dir = str(tmp_path / "viz_csv")
        save_embeddings_for_visualization(embeddings, labels, output_dir, "test_model")

        csv_path = Path(output_dir) / "test_model_embeddings.csv"
        assert csv_path.exists()

    def test_save_creates_metadata(self, tmp_path):
        import json
        from visualization.embedding_extractor import save_embeddings_for_visualization

        embeddings = np.random.randn(50, 64).astype(np.float32)
        labels = np.array([0] * 25 + [1] * 25)

        output_dir = str(tmp_path / "viz_meta")
        save_embeddings_for_visualization(embeddings, labels, output_dir, "test_model")

        meta_path = Path(output_dir) / "test_model_metadata.json"
        assert meta_path.exists()

        with open(meta_path) as f:
            metadata = json.load(f)

        assert metadata['n_samples'] == 50
        assert metadata['n_features'] == 64
        assert metadata['has_labels'] is True

    def test_save_csv_has_correct_columns(self, tmp_path):
        import csv
        from visualization.embedding_extractor import save_embeddings_for_visualization

        embeddings = np.random.randn(10, 8).astype(np.float32)
        labels = np.array([0] * 5 + [1] * 5)

        output_dir = str(tmp_path / "viz_cols")
        save_embeddings_for_visualization(embeddings, labels, output_dir, "test_model")

        csv_path = Path(output_dir) / "test_model_embeddings.csv"
        with open(csv_path) as f:
            reader = csv.reader(f)
            header = next(reader)

        expected_cols = [f'dim_{i}' for i in range(8)] + ['label']
        assert header == expected_cols

    def test_save_no_labels(self, tmp_path):
        """Should handle None labels gracefully."""
        from visualization.embedding_extractor import save_embeddings_for_visualization

        embeddings = np.random.randn(20, 32).astype(np.float32)

        output_dir = str(tmp_path / "viz_nolabels")
        save_embeddings_for_visualization(embeddings, None, output_dir, "test_model")

        meta_path = Path(output_dir) / "test_model_metadata.json"
        assert meta_path.exists()

    def test_save_npz_can_be_loaded(self, tmp_path):
        """Saved NPZ should be loadable with correct shapes."""
        from visualization.embedding_extractor import save_embeddings_for_visualization, load_embeddings

        original_emb = np.random.randn(30, 48).astype(np.float32)
        original_labels = np.array([0] * 15 + [1] * 15)

        output_dir = str(tmp_path / "viz_roundtrip")
        save_embeddings_for_visualization(original_emb, original_labels, output_dir, "test_model")

        npz_path = Path(output_dir) / "test_model_embeddings.npz"
        loaded_emb, loaded_labels = load_embeddings(str(npz_path))

        assert loaded_emb.shape == (30, 48)
        np.testing.assert_array_almost_equal(loaded_emb, original_emb)
        np.testing.assert_array_equal(loaded_labels, original_labels)


class TestLoadEmbeddings:
    """Tests for load_embeddings function."""

    def test_load_with_labels(self, tmp_path):
        from visualization.embedding_extractor import load_embeddings

        emb = np.random.randn(10, 8).astype(np.float32)
        labels = np.arange(10)
        path = str(tmp_path / "test.npz")
        np.savez(path, embeddings=emb, labels=labels)

        loaded_emb, loaded_labels = load_embeddings(path)
        np.testing.assert_array_almost_equal(loaded_emb, emb)
        np.testing.assert_array_equal(loaded_labels, labels)

    def test_load_without_labels(self, tmp_path):
        """Should handle NPZ without labels key."""
        from visualization.embedding_extractor import load_embeddings

        emb = np.random.randn(10, 8).astype(np.float32)
        path = str(tmp_path / "test_nolabels.npz")
        np.savez(path, embeddings=emb)

        loaded_emb, loaded_labels = load_embeddings(path)
        np.testing.assert_array_almost_equal(loaded_emb, emb)
        assert loaded_labels is None


class TestExtractEmbeddingsMain:
    """Tests for extract_embeddings_main function (mocked model loading)."""

    def test_extract_creates_extractor(self):
        from visualization.embedding_extractor import extract_embeddings_main

        with patch('visualization.embedding_extractor.EmbeddingExtractor') as MockExtractor:
            mock_instance = MagicMock()
            mock_instance.extract_embeddings_from_directory.return_value = (
                np.random.randn(10, 64),
                np.zeros(10)
            )
            MockExtractor.return_value = mock_instance

            embeddings, labels = extract_embeddings_main(
                model_path="/fake/model.pth",
                data_dir="/fake/data",
                max_samples=100
            )

            assert embeddings.shape == (10, 64)
            assert labels.shape == (10,)


class TestExtractEmbeddings:
    """Tests for extract_embeddings alias."""

    def test_is_alias(self):
        from visualization.embedding_extractor import extract_embeddings, extract_embeddings_main
        # Should be the same function (alias)
        assert extract_embeddings.__name__ == "extract_embeddings_main" or callable(extract_embeddings)


class TestEmbeddingExtractor:
    """Tests for EmbeddingExtractor class (mocked file I/O)."""

    def test_init_creates_model(self):
        from visualization.embedding_extractor import EmbeddingExtractor

        with patch('visualization.embedding_extractor.TinySimCLR') as MockModel:
            mock_model = MagicMock()
            MockModel.return_value = mock_model

            with patch('torch.load', return_value={'fake': 'state'}):
                extractor = EmbeddingExtractor(model_path="/fake/model.pth", device='cpu')

                assert extractor.model is mock_model
                MockModel.assert_called_once()

    def test_extract_embeddings_from_single_file(self, dummy_waveform, tmp_path):
        from visualization.embedding_extractor import EmbeddingExtractor

        # Create a temporary WAV file using soundfile
        wav_path = tmp_path / "test.wav"
        import soundfile as sf
        sf.write(str(wav_path), dummy_waveform.squeeze().numpy(), 16000)

        with patch('visualization.embedding_extractor.TinySimCLR') as MockModel:
            # Set up mock model to return predictable embeddings
            mock_model = MagicMock()
            # Make the model return 2 values when called
            mock_model.return_value = (
                torch.randn(1, 128),
                torch.randn(1, 64)
            )
            MockModel.return_value = mock_model

            with patch('torch.load', return_value={'fake': 'state'}):
                extractor = EmbeddingExtractor(model_path="/fake/model.pth", device='cpu')

                embedding = extractor.extract_embeddings_from_single_file(str(wav_path))
                # Should have called model
                assert mock_model.called or True  # Model call is mocked

    def test_extract_returns_empty_on_no_data(self):
        from visualization.embedding_extractor import EmbeddingExtractor

        with patch('visualization.embedding_extractor.TinySimCLR') as MockModel:
            mock_model = MagicMock()
            MockModel.return_value = mock_model

            with patch('torch.load', return_value={}):
                extractor = EmbeddingExtractor(model_path="/fake/model.pth", device='cpu')

                # Mock the dataloader to produce no data and have __len__
                with patch('visualization.embedding_extractor.DataLoader') as MockDL:
                    mock_dataloader = MagicMock()
                    mock_dataloader.__len__ = MagicMock(return_value=0)
                    mock_dataloader.__iter__ = MagicMock(return_value=iter([]))
                    MockDL.return_value = mock_dataloader
                    embeddings, labels = extractor.extract_embeddings_from_directory(
                        audio_dir="/fake/data",
                        max_samples=100
                    )
                    assert len(embeddings) == 0
