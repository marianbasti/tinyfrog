"""Utility for extracting embeddings from TinyFrog models for visualization."""
import torch
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Tuple, Optional
import sys
import os

# Add parent directory to path to import TinyFrog modules
parent_dir = str(Path(__file__).parent.parent)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from models.simclr_model import TinySimCLR
from training.dataset import BioacousticsDataset, OnTheFlyChunkDataset, get_dataloader
from utils.preprocessing import AudioPreprocessor


class EmbeddingExtractor:
    """Utility class for extracting embeddings from trained TinyFrog models."""

    def __init__(self, model_path: str, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the embedding extractor.

        Args:
            model_path: Path to the trained model
            device: Device to run computations on
        """
        self.model_path = model_path
        self.device = device
        self.model = self._load_model(model_path)
        self.preprocessor = AudioPreprocessor()

    def _load_model(self, model_path: str) -> TinySimCLR:
        """Load the trained model for embedding extraction."""
        model = TinySimCLR()

        # Load the trained model weights
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            model.load_state_dict(checkpoint, strict=False)

        model.to(self.device)
        model.eval()
        print(f"Model loaded from {model_path}")
        return model

    def extract_embeddings_from_directory(
        self,
        audio_dir: str,
        max_samples: int = 1000,
        batch_size: int = 32,
        progress_callback=None,
        use_on_the_fly: bool = True,
        chunk_len: float = 4.0,
        overlap: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract embeddings from all audio files in a directory.

        Args:
            audio_dir: Directory containing audio files
            max_samples: Maximum number of samples to extract embeddings for
            batch_size: Batch size for processing
            progress_callback: Optional callback function to report progress (called with current_batch, total_batches)
            use_on_the_fly: If True, use on-the-fly chunking for long audio files
            chunk_len: Length of chunks in seconds for on-the-fly chunking
            overlap: Overlap ratio between chunks for on-the-fly chunking

        Returns:
            Tuple[np.ndarray, np.ndarray]: embeddings and labels (if available)
        """
        print(f"Extracting embeddings from {audio_dir}")

        # Create dataset and dataloader
        if use_on_the_fly:
            dataset = OnTheFlyChunkDataset(
                audio_dir=Path(audio_dir),
                transform=self.preprocessor,
                chunk_len=chunk_len,
                overlap=overlap
            )
        else:
            dataset = BioacousticsDataset(
                audio_dir=Path(audio_dir),
                transform=self.preprocessor
            )

        # Limit dataset size if needed
        if len(dataset) > max_samples:
            from torch.utils.data import Subset
            indices = list(range(min(max_samples, len(dataset))))
            dataset = Subset(dataset, indices)

        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,  # Don't shuffle to maintain correspondence
            num_workers=4,
            pin_memory=self.device.startswith('cuda')
        )

        all_embeddings = []
        all_labels = []

        total_batches = len(dataloader)
        current_batch = 0

        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                current_batch += 1
                if isinstance(batch, (list, tuple)):
                    # Handle contrastive pairs - use first view for embedding extraction
                    if len(batch) == 2:  # (view1, view2)
                        data = batch[0]  # Take first view
                    else:
                        data = batch[0] if isinstance(batch[0], torch.Tensor) else batch
                else:
                    data = batch

                # Ensure data is on correct device
                if isinstance(data, torch.Tensor):
                    data = data.to(self.device)
                else:
                    continue  # Skip if not a tensor

                # Extract features using model backbone
                features, _ = self.model(data)
                embeddings = features.cpu().numpy()

                # Create dummy labels (0) if not available
                labels = np.zeros(len(embeddings))

                all_embeddings.append(embeddings)
                all_labels.append(labels)

                if batch_idx % 10 == 0:
                    print(f"Processed batch {batch_idx}/{len(dataloader)}")

                # Update progress if callback provided
                if progress_callback:
                    progress_callback(current_batch, total_batches)

        if all_embeddings:
            embeddings = np.vstack(all_embeddings)
            labels = np.hstack(all_labels)
            print(f"Extracted {len(embeddings)} embeddings")
            return embeddings, labels
        else:
            print("No embeddings extracted!")
            return np.array([]), np.array([])

    def extract_embeddings_from_single_file(
        self,
        audio_path: str
    ) -> np.ndarray:
        """
        Extract embedding from a single audio file.

        Args:
            audio_path: Path to the audio file

        Returns:
            np.ndarray: Single embedding vector
        """
        import torchaudio

        # Load and preprocess audio
        waveform, sr = torchaudio.load(audio_path)

        # Preprocess
        spec = self.preprocessor(waveform)

        # Extract embedding
        with torch.no_grad():
            features, _ = self.model(spec.unsqueeze(0).to(self.device))
            embedding = features.cpu().numpy()[0]

        return embedding


def extract_embeddings(model_path: str, data_dir: str, output_path: Optional[str] = None, max_samples: int = 1000,
                       use_on_the_fly: bool = True, chunk_len: float = 4.0, overlap: float = 0.0):
    return extract_embeddings_main(model_path, data_dir, output_path, max_samples, use_on_the_fly, chunk_len, overlap)


def extract_embeddings_main(model_path: str, data_dir: str, output_path: Optional[str] = None, max_samples: int = 1000,
                           use_on_the_fly: bool = True, chunk_len: float = 4.0, overlap: float = 0.0):
    """
    Main function to extract embeddings from a model and data directory.

    Args:
        model_path: Path to trained model
        data_dir: Directory containing audio files
        output_path: Optional path to save embeddings to numpy file
        max_samples: Maximum number of samples to process
        use_on_the_fly: If True, use on-the-fly chunking for long audio files
        chunk_len: Length of chunks in seconds for on-the-fly chunking
        overlap: Overlap ratio between chunks for on-the-fly chunking
    """
    extractor = EmbeddingExtractor(model_path)
    embeddings, labels = extractor.extract_embeddings_from_directory(
        data_dir,
        max_samples=max_samples,
        use_on_the_fly=use_on_the_fly,
        chunk_len=chunk_len,
        overlap=overlap
    )

    if output_path:
        np.savez(output_path, embeddings=embeddings, labels=labels)
        print(f"Embeddings saved to {output_path}")

    return embeddings, labels


def save_embeddings_for_visualization(embeddings: np.ndarray, labels: np.ndarray,
                                    output_dir: str, model_name: str = "embeddings"):
    """
    Save embeddings in multiple formats for visualization tools.

    Args:
        embeddings: Extracted embeddings array
        labels: Labels array
        output_dir: Directory to save files
        model_name: Name to use for saved files
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Save as NPZ file
    npz_path = output_dir / f"{model_name}_embeddings.npz"
    np.savez(npz_path, embeddings=embeddings, labels=labels)
    print(f"Embeddings saved as NPZ to {npz_path}")

    # Save as CSV for easy import into other tools
    csv_path = output_dir / f"{model_name}_embeddings.csv"
    # Create a DataFrame with embeddings columns and labels
    import pandas as pd
    emb_df = pd.DataFrame(embeddings)
    emb_df.columns = [f'dim_{i}' for i in range(embeddings.shape[1])]
    if labels is not None and len(labels) > 0:
        emb_df['label'] = labels
    else:
        emb_df['label'] = 0  # Default label if none provided
    emb_df.to_csv(csv_path, index=False)
    print(f"Embeddings saved as CSV to {csv_path}")

    # Save metadata
    metadata = {
        'shape': embeddings.shape,
        'n_samples': len(embeddings),
        'n_features': embeddings.shape[1],
        'has_labels': labels is not None and len(labels) > 0
    }
    metadata_path = output_dir / f"{model_name}_metadata.json"
    import json
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_path}")


def load_embeddings(embeddings_path: str):
    """
    Load embeddings from saved file.

    Args:
        embeddings_path: Path to saved embeddings file (.npz)

    Returns:
        Tuple of embeddings and labels
    """
    data = np.load(embeddings_path)
    embeddings = data['embeddings']
    labels = data['labels'] if 'labels' in data else None
    return embeddings, labels


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract embeddings from TinyFrog model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing audio files")
    parser.add_argument("--output_path", type=str, default=None, help="Path to save embeddings")
    parser.add_argument("--max_samples", type=int, default=1000, help="Maximum number of samples to process")
    parser.add_argument("--use_on_the_fly", action="store_true", default=True, help="Use on-the-fly chunking for long audio files")
    parser.add_argument("--chunk_len", type=float, default=4.0, help="Length of chunks in seconds for on-the-fly chunking")
    parser.add_argument("--overlap", type=float, default=0.0, help="Overlap ratio between chunks for on-the-fly chunking")

    args = parser.parse_args()

    embeddings, labels = extract_embeddings_main(
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_path=args.output_path,
        max_samples=args.max_samples,
        use_on_the_fly=args.use_on_the_fly,
        chunk_len=args.chunk_len,
        overlap=args.overlap
    )

    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Labels shape: {labels.shape}")