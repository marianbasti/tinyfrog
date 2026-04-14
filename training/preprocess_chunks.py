#!/usr/bin/env python3
"""Pre-process audio files into chunks and save to disk for faster training."""
import argparse
import sys
from pathlib import Path
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.preprocessing import chunk_audio


def main():
    parser = argparse.ArgumentParser(description='Pre-process audio for fine-tuning')
    parser.add_argument('--frog_dir', type=str, 
                        default='tinyfrog/data/Etiqueas_NOISE_depurado/Batrachyla_leptopus_1798audios',
                        help='Directory containing frog call audio files')
    parser.add_argument('--noise_dir', type=str, 
                        default='tinyfrog/data/Etiqueas_NOISE_depurado/NOISE_2248audios',
                        help='Directory containing noise audio files')
    parser.add_argument('--output_dir', type=str, default='tinyfrog/data/chunks',
                        help='Directory to save chunks')
    parser.add_argument('--chunk_duration', type=float, default=4.0,
                        help='Duration of audio chunks in seconds')
    parser.add_argument('--overlap', type=float, default=0.0,
                        help='Overlap ratio for chunking')
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    frog_chunks_dir = output_dir / 'frog'
    noise_chunks_dir = output_dir / 'noise'
    
    print("="*50)
    print("Pre-processing Audio Files")
    print("="*50)
    
    # Process frog calls
    print(f"\nProcessing frog calls from {args.frog_dir}...")
    frog_chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_audio(args.frog_dir, frog_chunks_dir, args.chunk_duration, args.overlap, num_workers=8)
    
    # Process noise
    print(f"\nProcessing noise from {args.noise_dir}...")
    noise_chunks_dir.mkdir(parents=True, exist_ok=True)
    chunk_audio(args.noise_dir, noise_chunks_dir, args.chunk_duration, args.overlap, num_workers=8)
    
    # Count chunks
    frog_count = len(list(frog_chunks_dir.glob("*.wav")))
    noise_count = len(list(noise_chunks_dir.glob("*.wav")))
    
    print(f"\nPre-processing complete!")
    print(f"  Frog chunks: {frog_count}")
    print(f"  Noise chunks: {noise_count}")
    print(f"  Total: {frog_count + noise_count}")


if __name__ == "__main__":
    main()