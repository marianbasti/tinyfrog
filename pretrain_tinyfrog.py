#!/usr/bin/env python3
"""
Script to pretrain TinyFrog model with audio files from /mnt/inibioma
"""
import os
import sys
import argparse
from pathlib import Path
import torch
import torchaudio

# Add the project root to the path so we can import modules
sys.path.insert(0, str(Path(__file__).parent))

from utils.preprocessing import chunk_audio, get_chunk_paths, AudioPreprocessor
from models.simclr_model import TinySimCLR, FinalEdgeModel, count_parameters
from training.dataset import get_dataloader
from training.trainer import train_simclr


def main():
    parser = argparse.ArgumentParser(description='Pretrain TinyFrog model with audio from /mnt/inibioma')
    parser.add_argument('--data_dir', type=str, default='/mnt/inibioma',
                        help='Directory containing raw audio files (default: /mnt/inibioma)')
    parser.add_argument('--output_dir', type=str, default='/mnt/inibioma/tinyfrog_data',
                        help='Directory for processed data (should be on /mnt/inibioma due to space requirements)')
    parser.add_argument('--model_path', type=str, default='/mnt/inibioma/tinyfrog_models/pretrained_tinyfrog.pth',
                        help='Path to save the pretrained model (should be on /mnt/inibioma due to space requirements)')
    parser.add_argument('--chunk_len', type=float, default=4.0,
                        help='Length of audio chunks in seconds')
    parser.add_argument('--overlap', type=float, default=0.5,
                        help='Overlap ratio for chunking')
    parser.add_argument('--batch_size', type=int, default=1024,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--embedding_dim', type=int, default=64,
                        help='Embedding dimension for SimCLR')
    parser.add_argument('--save_every', type=int, default=5,
                        help='Save checkpoint every n epochs (0 to disable)')
    parser.add_argument('--use_on_the_fly', action='store_true',
                        help='Use on-the-fly chunking instead of pre-saving chunks to disk')
    parser.add_argument('--use_attention', action='store_true',
                        help='Use SE (Squeeze-and-Excitation) attention blocks in the model')
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                        help='Learning rate for training')

    args = parser.parse_args()

    print(f"Starting TinyFrog pretraining with data from: {args.data_dir}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Using on-the-fly chunking: {args.use_on_the_fly}")
    print(f"Using attention (SE blocks): {args.use_attention}")

    # Count audio files in the data directory
    audio_extensions = ['.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg']
    audio_files = []
    
    for root, dirs, files in os.walk(args.data_dir):
        for file in files:
            if any(file.lower().endswith(ext) for ext in audio_extensions):
                audio_files.append(os.path.join(root, file))
    
    print(f"Found {len(audio_files)} audio files in {args.data_dir}")

    if not args.use_on_the_fly:
        print("\n" + "="*50)
        print("STEP 1: Data Preprocessing")
        print("="*50)

        print("Running traditional preprocessing (saving chunks to disk)...")
        
        # Create output directories
        chunks_train_dir = Path(args.output_dir) / 'chunks_train'
        chunks_val_dir = Path(args.output_dir) / 'chunks_val'
        chunks_train_dir.mkdir(parents=True, exist_ok=True)
        chunks_val_dir.mkdir(parents=True, exist_ok=True)

        # Chunk audio files directly from data_dir (including subdirectories)
        print("Chunking all audio files from data directory (including subdirectories)...")
        chunk_audio(args.data_dir, chunks_train_dir, args.chunk_len, args.overlap, num_workers=12)

        # Get all chunked files and split into train/val (80/20)
        all_chunks = list(Path(chunks_train_dir).glob("*.wav"))
        print(f"Total number of chunks: {len(all_chunks)}")

        # Split into train/val (80/20)
        split_idx = int(0.8 * len(all_chunks))
        train_chunks = all_chunks[:split_idx]
        val_chunks = all_chunks[split_idx:]

        print(f"Using {len(train_chunks)} chunks for training and {len(val_chunks)} for validation")

        # Move validation chunks to val directory
        for chunk in val_chunks:
            import shutil
            shutil.move(str(chunk), str(chunks_val_dir / chunk.name))

        print(f"Training chunks saved to: {chunks_train_dir}")
        print(f"Validation chunks saved to: {chunks_val_dir}")
    else:
        print("On-the-fly preprocessing selected - no pre-chunking needed.")
        print(f"Audio files will be loaded directly from: {args.data_dir}")
        # Create placeholder directories for consistency
        chunks_train_dir = Path(args.output_dir) / 'chunks_train'
        chunks_val_dir = Path(args.output_dir) / 'chunks_val'
        chunks_train_dir.mkdir(parents=True, exist_ok=True)
        chunks_val_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "="*50)
    print("STEP 2: Self-Supervised Training (SimCLR)")
    print("="*50)

    # Configuration for training
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        print(f"CUDA version: {torch.version.cuda}")

    config = {
        'train_data_dir': args.data_dir if args.use_on_the_fly else str(Path(args.output_dir) / 'chunks_train'),
        'val_data_dir': args.data_dir if args.use_on_the_fly else str(Path(args.output_dir) / 'chunks_val'),
        'batch_size': args.batch_size,
        'embedding_dim': args.embedding_dim,
        'temperature': 0.5,
        'learning_rate': args.learning_rate,
        'epochs': args.epochs,
        'patience': 10,
        'device': device,
        'use_on_the_fly': args.use_on_the_fly,
        'chunk_len': args.chunk_len,
        'overlap': args.overlap,
        'use_attention': args.use_attention,
        'save_every': args.save_every
    }

    print(f"Training configuration: {config}")
    print(f"Model parameters: {count_parameters(TinySimCLR(embedding_dim=args.embedding_dim, use_attention=args.use_attention))}")

    # Update config with the model save path
    config['save_path'] = args.model_path

    # Run training
    train_simclr(config)

    # Create model directory if it doesn't exist
    model_dir = Path(args.model_path).parent
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"SimCLR pretraining completed. Model saved to: {args.model_path}")


if __name__ == "__main__":
    main()