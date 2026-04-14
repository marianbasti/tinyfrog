"""Main pipeline for TinyFrog: TinyML Amphibian Detection with Self-Supervised Learning."""
import os
import sys
from pathlib import Path
import argparse
import torch
import torchaudio
import shutil
from tinyfrog.utils.preprocessing import chunk_audio, get_chunk_paths, AudioPreprocessor
from tinyfrog.models.simclr_model import TinySimCLR, FinalEdgeModel, count_parameters
from tinyfrog.training.dataset import get_dataloader
from tinyfrog.training.trainer import train_simclr
from tinyfrog.training.cluster_finetune import cluster_and_finetune
from tinyfrog.deployment.deploy import create_micro_model


def main():
    parser = argparse.ArgumentParser(description='TinyFrog: TinyML Amphibian Detection')
    parser.add_argument('--mode', type=str, required=True,
                        choices=['preprocess', 'train', 'cluster', 'finetune', 'deploy', 'full'],
                        help='Mode to run: preprocess, train, cluster, finetune, deploy, or full')
    parser.add_argument('--data_dir', type=str, default='data/raw_audio',
                        help='Directory containing raw audio files')
    parser.add_argument('--output_dir', type=str, default='tinyfrog/data',
                        help='Directory for processed data')
    parser.add_argument('--model_path', type=str, default='tinyfrog/models/simclr_best.pth',
                        help='Path to save/load the best SimCLR model (checkpoints go in tinyfrog/models/checkpoints)')
    parser.add_argument('--chunk_len', type=float, default=4.0,
                        help='Length of audio chunks in seconds')
    parser.add_argument('--overlap', type=float, default=0.5,
                        help='Overlap ratio for chunking')
    parser.add_argument('--batch_size', type=int, default=1024,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=12,
                        help='Number of training epochs')
    parser.add_argument('--embedding_dim', type=int, default=64,
                        help='Embedding dimension for SimCLR')
    parser.add_argument('--save_every', type=int, default=0,
                        help='Save checkpoint every n epochs (0 to disable)')
    parser.add_argument('--use_on_the_fly', action='store_true',
                        help='Use on-the-fly chunking instead of pre-saving chunks to disk')
    parser.add_argument('--use_attention', action='store_true',
                        help='Use SE (Squeeze-and-Excitation) attention blocks in the model')

    args = parser.parse_args()

    print(f"Running TinyFrog in mode: {args.mode}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Using on-the-fly chunking: {args.use_on_the_fly}")
    print(f"Using attention (SE blocks): {args.use_attention}")

    if args.mode == 'preprocess' or args.mode == 'full':
        print("\n" + "="*50)
        print("STEP 1: Data Preprocessing")
        print("="*50)

        if not args.use_on_the_fly:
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
    
    if args.mode == 'train' or args.mode == 'full':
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
            'learning_rate': 1e-3,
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

        # Run training
        train_simclr(config)

        print(f"SimCLR training completed. Model saved to: {args.model_path}")
    
    if args.mode == 'cluster' or args.mode == 'full':
        print("\n" + "="*50)
        print("STEP 3: Clustering and Fine-tuning Preparation")
        print("="*50)

        if args.use_on_the_fly:
            print("Warning: Clustering requires pre-chunked files. This step is not compatible with on-the-fly chunking.")
            print("If you need clustering, run without --use_on_the_fly flag first.")
        else:
            # Perform clustering on the training data (only when not using on-the-fly chunking)
            cluster_and_finetune(
                pretrained_backbone_path=args.model_path.replace('.pth', '_backbone.pth'),
                data_dir=str(Path(args.output_dir) / 'chunks_train'),
                n_clusters=20,  # Adjust based on expected number of amphibian species + noise types
                num_classes=2   # frog vs non-frog (noise)
            )

            print("Clustering completed. Audio files grouped by cluster for manual labeling.")
    
    if args.mode == 'deploy':
        print("\n" + "="*50)
        print("STEP 4: Model Deployment (TFLite Conversion)")
        print("="*50)
        
        # Create and convert the final model
        backbone_path = args.model_path.replace('.pth', '_backbone.pth')
        
        if not Path(backbone_path).exists():
            print(f"Error: Backbone model not found at {backbone_path}")
            print("Please run training first or provide a valid backbone model path.")
            return
        
        # For deployment, we need both backbone and classifier
        # In a real scenario, you would load the classifier after fine-tuning
        create_micro_model(
            backbone_model_path=backbone_path,
            output_path='tinyfrog/deployment/final_model.tflite',
            quantize=True
        )
        
        print("Model deployment completed!")
    
    if args.mode == 'full':
        print("\n" + "="*50)
        print("FULL PIPELINE COMPLETED")
        print("="*50)
        print("Next steps:")
        print("1. Manually inspect audio from each cluster to assign semantic labels")
        print("2. Create labeled training data from these assignments")
        print("3. Fine-tune the final model with the labeled data")
        print("4. Re-run deployment with the fine-tuned model")


if __name__ == "__main__":
    main()