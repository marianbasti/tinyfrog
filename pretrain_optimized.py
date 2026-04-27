#!/usr/bin/env python3
"""
Optimized pretraining script for TinyFrog using SimCLR contrastive learning.

This script is designed for large-scale pretraining on unlabeled amphibian audio data.
It uses on-the-fly chunking to avoid disk I/O bottlenecks and maximize GPU utilization.

Usage:
    python pretrain_optimized.py --data_dir /mnt/inibioma
"""

import os
import sys
import argparse
import json
import time
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import multiprocessing
from functools import partial
import random
import warnings

# Suppress NNPACK warning (normal for CPUs or older GPUs without AVX2 support)
os.environ["USE_NNPACK"] = "0"
warnings.filterwarnings("ignore", category=UserWarning, module="torch.nn.functional")
warnings.filterwarnings("ignore", message=".*NNPACK.*")
warnings.filterwarnings("ignore")


# ==================== Dataset Classes ====================


class ContrastiveTransform:
    """Generates two augmented views of the same audio spectrogram."""

    def __init__(self, time_mask_param=40, freq_mask_param=15):
        """
        Args:
            time_mask_param: Max time masking length in samples (default ~100ms)
            freq_mask_param: Max frequency masking bands (default ~15)
        """
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=time_mask_param)
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=freq_mask_param)

    def __call__(self, x):
        """Generate two augmented views."""
        view1 = self._augment(x.clone())
        view2 = self._augment(x.clone())
        return view1, view2

    def _augment(self, spec):
        """Apply random augmentations."""
        # SpecAugment: Time masking
        if random.random() < 0.8:
            spec = self.time_mask(spec)

        # SpecAugment: Frequency masking
        if random.random() < 0.8:
            spec = self.freq_mask(spec)

        # Add Gaussian noise
        if random.random() < 0.5:
            noise = torch.randn_like(spec) * 0.02
            spec = torch.clamp(spec + noise, min=-30)

        return spec


class OnTheFlyDataset(Dataset):
    """Memory-efficient dataset with on-the-fly audio chunking."""

    def __init__(self, audio_dir, chunk_len=4.0, overlap=0.5, sample_rate=16000, augment=True, shuffle_files=True, max_workers=32):
        """
        Args:
            audio_dir: Root directory with audio files
            chunk_len: Chunk duration in seconds
            overlap: Overlap ratio between chunks
            sample_rate: Target sample rate
            augment: Whether to apply data augmentation
            shuffle_files: Shuffle file order at initialization
            max_workers: Max workers to build chunk index with
        """
        self.audio_dir = Path(audio_dir)
        self.chunk_len = chunk_len
        self.overlap = overlap
        self.sample_rate = sample_rate
        self.augment = augment
        self.transform = ContrastiveTransform()
        self.max_workers = max_workers

        # Find all audio files
        self.audio_files = self._collect_files()

        # Build chunk index WITHOUT loading audio data (using parallel metadata extraction)
        print("[+] Extracting audio metadata in parallel...")
        self.chunks = self._build_chunk_index_parallel()
        print(f"[+] Found {len(self.chunks)} chunks")

        if shuffle_files:
            random.shuffle(self.chunks)

        print(f"[+] Dataset initialized: {len(self.chunks)} total chunks from {len(self.audio_files)} files")

    def _collect_files(self):
        """Recursively collect all audio files."""
        extensions = (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma")
        files = []

        for ext in extensions:
            files.extend(self.audio_dir.rglob(f"*{ext}"))
            files.extend(self.audio_dir.rglob(f"*{ext.upper()}"))

        return sorted(set(files))

    def _build_chunk_index_parallel(self):
        """Build list of chunks in parallel using multiprocessing."""
        from concurrent.futures import ProcessPoolExecutor, as_completed

        window_size = int(self.chunk_len * self.sample_rate)
        stride = int(window_size * (1 - self.overlap))
        stride = max(1, stride)

        # Get metadata for all files in parallel
        chunk_data = []
        file_paths = [str(f) for f in self.audio_files]

        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self._get_file_chunks, fp, window_size, stride): fp for fp in file_paths}
            for future in as_completed(futures):
                try:
                    result = future.result()
                    chunk_data.extend(result)
                except Exception:
                    pass

        return chunk_data

    def _get_file_chunks(self, file_path, window_size, stride):
        """Get chunk indices for a single file."""
        chunks = []
        try:
            info = torchaudio.info(file_path)
            num_samples = info.num_frames
            orig_sr = info.sample_rate

            if num_samples < window_size:
                return chunks

            num_chunks = max(1, (num_samples - window_size) // stride + 1)

            for i in range(num_chunks):
                start = i * stride
                chunks.append((str(file_path), start, window_size, orig_sr))

            # Handle remainder
            remainder_start = (num_chunks - 1) * stride
            if num_samples - remainder_start >= self.sample_rate // 2:
                chunks.append((str(file_path), remainder_start, window_size, orig_sr))

        except Exception:
            pass

        return chunks

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        """Load and process a single chunk."""
        file_path, start, length, orig_sr = self.chunks[idx]

        try:
            waveform = self._load_and_prepare_audio(file_path, orig_sr)

            # Extract chunk
            chunk = waveform[:, start : start + length]

            # Handle chunk that might be shorter at end of file
            if chunk.shape[1] < length:
                padding = length - chunk.shape[1]
                chunk = torch.nn.functional.pad(chunk, (0, padding))

            # Convert to spectrogram
            spec = self._waveform_to_spectrogram(chunk)

            if self.augment:
                return self.transform(spec)
            else:
                view1 = self.transform._augment(spec)
                view2 = self.transform._augment(spec)
                return view1, view2

        except Exception:
            # Return dummy spectrogram on error
            default_spec = torch.zeros(1, 64, int(self.sample_rate * self.chunk_len / 10))
            view1, view2 = self.transform(default_spec)
            return view1, view2

    def _load_and_prepare_audio(self, file_path, orig_sr):
        """Load audio file and return waveform with standardized format."""
        waveform, sr = torchaudio.load(str(file_path))

        # Handle NaN/Inf
        if torch.isnan(waveform).any() or torch.isinf(waveform).any():
            raise ValueError("Invalid audio data")

        # Resample to 16kHz
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
            waveform = resampler(waveform)
            sr = self.sample_rate

        # Ensure mono
        if waveform.shape[0] > 1:
            waveform = waveform[:1]

        return waveform

    def _waveform_to_spectrogram(self, waveform):
        """Convert waveform to log-Mel spectrogram."""
        mel_transform = torchaudio.transforms.MelSpectrogram(sample_rate=self.sample_rate, n_fft=1024, hop_length=160, n_mels=64)
        spec = mel_transform(waveform).log10() * 10.0

        # Handle NaN/Inf
        spec = torch.nan_to_num(spec, nan=0.0, posinf=-30.0, neginf=-30.0)
        spec = torch.clamp(spec, min=-35.0)

        return spec


# ==================== Model Architecture ====================


class SEBlock(nn.Module):
    """Squeeze-and-Excitation attention block."""

    def __init__(self, channels, reduction=8):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels * 2)
        self.reduction = reduction

    def forward(self, x):
        b, c, h, w = x.shape
        # Global average pooling
        y = x.mean(dim=(2, 3))
        # FC layers
        y = torch.relu(self.fc1(y))
        y = self.fc2(y)
        # Apply attention weights
        weight = torch.sigmoid(y).view(b, c * 2, 1, 1)
        w1, w2 = weight.chunk(2, dim=1)
        return x * w1 + x * (1 - w2)


class DSBlock(nn.Module):
    """Depthwise Separable Convolution Block with SE attention."""

    def __init__(self, in_channels, out_channels, stride=1, use_se=True):
        super().__init__()

        self.conv_dw = nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride, padding=1, groups=in_channels)
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.prelu = nn.PReLU()

        self.conv_pw = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_channels)

        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv_dw(x)
        out = self.bn1(out)
        out = self.prelu(out)

        out = self.conv_pw(out)
        out = self.bn2(out)

        if self.use_se:
            out = self.se(out)

        # Skip connection for compatible shapes
        if self.stride == 1 and identity.shape[1] == out.shape[1]:
            out = out + identity

        out = self.prelu(out)
        return out


class TinySimCLR(nn.Module):
    """Tiny SimCLR model with DS-CNN backbone and SE attention."""

    def __init__(self, embedding_dim=64, use_attention=True, n_channels=1):
        super().__init__()

        self.use_attention = use_attention

        # Stem
        self.stem = nn.Sequential(nn.Conv2d(n_channels, 32, kernel_size=3, stride=2, padding=1), nn.BatchNorm2d(32), nn.PReLU())

        # DS Blocks
        self.ds_blocks = nn.Sequential(
            DSBlock(32, 64, stride=2, use_se=use_attention),
            DSBlock(64, 64, stride=1, use_se=use_attention),
            DSBlock(64, 128, stride=2, use_se=use_attention),
        )

        # Head convolution (optional)
        self.head = nn.Sequential(nn.Conv2d(128, 128, kernel_size=1), nn.BatchNorm2d(128), nn.PReLU())

        # Attention for final features
        if use_attention:
            self.head_se = SEBlock(128)

        # Adaptive pooling
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Projection head
        self.projection = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, embedding_dim), nn.LayerNorm(embedding_dim))

    def forward(self, x):
        """
        Args:
            x: Input spectrogram [batch, channels, freq, time]
        Returns:
            features: Feature representation [batch, 128]
            embedding: Projection output [batch, embedding_dim]
        """
        x = self.stem(x)
        x = self.ds_blocks(x)
        x = self.head(x)

        if self.use_attention:
            x = self.head_se(x)

        x = self.pool(x)
        x = x.squeeze(-1).squeeze(-1)

        embedding = self.projection(x)

        return embedding

    def get_feature_dim(self):
        """Return the feature dimension from the backbone."""
        return 128


# ==================== Loss Function ====================


class NTXentLoss(nn.Module):
    """NT-Xent contrastive loss with numerical stability."""

    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, z1, z2):
        """Compute NT-Xent loss."""
        batch_size = z1.size(0)

        # Normalize
        z1 = torch.nn.functional.normalize(z1, dim=1)
        z2 = torch.nn.functional.normalize(z2, dim=1)

        # Stack
        z = torch.cat([z1, z2], dim=0)

        # Similarity matrix
        sim_matrix = torch.mm(z, z.T) / self.temperature

        # Labels: each view should match its counterpart
        labels = torch.cat([torch.arange(batch_size, device=z.device), torch.arange(batch_size, device=z.device) + batch_size])

        loss = self.criterion(sim_matrix, labels)
        return loss


# ==================== Training System ====================


class TrainingSystem:
    """Main training system with SimCLR contrastive learning."""

    def __init__(self, config):
        """Initialize training system.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.writer = SummaryWriter(log_dir=config.get("tb_dir", f"tinyfrog_runs/{datetime.now().strftime('%Y%m%d_%H%M%S')}"))

        # Setup dashboard monitor
        self.monitor = None
        if config.get("dashboard"):
            try:
                from visualization.training_monitor import TrainingMonitor
                self.monitor = TrainingMonitor(
                    ws_url=config.get("ws_url", "ws://localhost:8001/ws"),
                    embedding_interval=5,
                    gradient_interval=10,
                    model=None  # Will be set after model setup
                )
                self.monitor.connect()
                print(f"[+] Dashboard enabled: {config.get('ws_url')}")
            except Exception as e:
                print(f"[!] Dashboard connection failed: {e}")
                self.monitor = None

        # Setup model
        self._setup_model()

        # Setup data
        self._setup_data()

        # Setup loss and optimizer
        self._setup_training()

        # Update monitor with model
        if self.monitor:
            self.monitor.model = self.model

        # Stats tracking
        self.stats = defaultdict(list)

        print(f"\n[+] Training system initialized on {self.device}")
        if torch.cuda.is_available():
            print(f"[+] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[+] Memory: {torch.cuda.mem_get_info(0)[0] / 1024:.1f} GB total")

    def _setup_model(self):
        """Initialize model and move to device."""
        self.model = TinySimCLR(embedding_dim=self.config["embedding_dim"], use_attention=self.config["use_attention"]).to(self.device)

        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        print(f"[+] Model: {total_params:,} total params, {trainable_params:,} trainable")

        if self.config.get("print_structure"):
            self._print_model_summary()

    def _print_model_summary(self):
        """Print detailed model architecture."""
        print("\n" + "=" * 60)
        print("MODEL ARCHITECTURE")
        print("=" * 60)
        for name, module in self.model.named_modules():
            if hasattr(module, "numel"):
                params = module.numel()
                if params > 0:
                    print(f"{name:20s}: {params:8,} params")
        print("=" * 60 + "\n")

    def _setup_data(self):
        """Initialize dataloaders."""
        print(f"\n[+] Loading dataset from: {self.config['data_dir']}")

        dataset = OnTheFlyDataset(
            audio_dir=self.config["data_dir"],
            chunk_len=self.config["chunk_len"],
            overlap=self.config["overlap"],
            sample_rate=self.config["sample_rate"],
            augment=True,
            shuffle_files=True,
        )

        # Create dataloaders - use many workers for parallel I/O
        num_workers = self.config.get("num_workers", 32)
        self.train_loader = DataLoader(
            dataset,
            batch_size=self.config["train_batch_size"],
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            prefetch_factor=4 if num_workers > 0 else None,
        )

        print(f"[+] Training set: {len(dataset)} chunks")
        print(f"[+] Batch size: {self.config['train_batch_size']}, Workers: {num_workers}")

        # For validation (if provided)
        if self.config.get("val_dir"):
            val_dataset = OnTheFlyDataset(
                audio_dir=self.config["val_dir"],
                chunk_len=self.config["chunk_len"],
                overlap=self.config["overlap"],
                sample_rate=self.config["sample_rate"],
                augment=False,
                shuffle_files=False,
            )
            self.val_loader = DataLoader(
                val_dataset, batch_size=self.config["val_batch_size"], shuffle=False, num_workers=min(8, multiprocessing.cpu_count()), pin_memory=True
            )
            print(f"[+] Validation set: {len(val_dataset)} chunks")
        else:
            self.val_loader = None

    def _setup_training(self):
        """Setup loss, optimizer, and learning rate scheduler."""
        # Loss
        self.criterion = NTXentLoss(temperature=self.config["temperature"]).to(self.device)

        # Optimizer
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config["learning_rate"], weight_decay=1e-4, betas=(0.9, 0.999))

        # Cosine annealing with warmup
        total_steps = self.config["epochs"] * len(self.train_loader)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=10, T_mult=2)

        print(f"[+] Optimizer: AdamW (lr={self.config['learning_rate']:.2e})")
        print(f"[+] Total training steps: {total_steps}")

        # Try to resume from checkpoint
        self.start_epoch = self._try_load_checkpoint()

    def _try_load_checkpoint(self):
        """Try to load a previous checkpoint if available."""
        checkpoint_dir = Path(self.config.get("checkpoint_dir", "tinyfrog/checkpoints"))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoints = list(checkpoint_dir.glob("epoch_*.pth"))

        if checkpoints:
            # Find latest checkpoint
            latest = sorted(checkpoints)[-1]
            print(f"\n[+] Found existing checkpoint: {latest.name}")

            ckpt = torch.load(latest, map_location=self.device)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = ckpt["epoch"] + 1

            print(f"[+] Resumed from epoch {ckpt['epoch']} (loss: {ckpt['loss']:.4f})")

            return start_epoch

        return 0

    def train(self, max_epochs=None):
        """Train the model with early stopping."""
        patience = self.config.get("patience", float("inf"))
        best_loss = float("inf")
        epoch_no_improve = 0

        start_time = time.time()

        # Notify dashboard
        if self.monitor:
            self.monitor.start_training(self.config)

        for epoch in range(self.start_epoch, max_epochs or 1000):
            epoch_start = time.time()
            train_loss = self._train_epoch(epoch)
            self.scheduler.step()

            # Validation
            val_loss = self._validate(epoch) if self.val_loader else None

            # Save stats
            epoch_time = time.time() - epoch_start
            save_stats = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "epoch_time": epoch_time, "total_time": time.time() - start_time}
            self.stats["epoch"].append(epoch)
            self.stats["train_loss"].append(train_loss)
            self.stats["val_loss"].append(val_loss)
            self.stats["epoch_time"].append(epoch_time)
            self.stats["total_time"].append(time.time() - start_time)

            # Print progress
            print(f"\nEpoch {epoch + 1}")
            print(f"  Train Loss: {train_loss:.4f} | Epoch Time: {epoch_time:.1f}s")
            if val_loss:
                print(f"  Val Loss:   {val_loss:.4f}")

            # Emit to dashboard
            if self.monitor:
                lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, 'get_last_lr') else self.config["learning_rate"]
                self.monitor.on_epoch_complete(
                    epoch=epoch,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    learning_rate=lr,
                    duration=epoch_time
                )
                self.monitor.emit_parameter_stats(epoch)

            # Save checkpoint
            self._save_checkpoint(epoch, train_loss if not val_loss else val_loss)

            # Save best model
            current_loss = val_loss if val_loss else train_loss
            if current_loss < best_loss:
                best_loss = current_loss
                epoch_no_improve = 0

                # Save best model
                best_path = Path(self.config.get("checkpoint_dir", "tinyfrog/checkpoints")) / "best_model.pth"
                torch.save(
                    {"epoch": epoch, "model_state_dict": self.model.state_dict(), "optimizer_state_dict": self.optimizer.state_dict(), "loss": current_loss},
                    best_path,
                )
                print(f"  ✓ Saved best model (loss: {current_loss:.4f})")
            else:
                epoch_no_improve += 1

            # Early stopping
            if epoch_no_improve >= patience:
                print(f"\n[✗] Early stopping after {epoch + 1} epochs")
                print(f"[+] Best validation loss: {best_loss:.4f}")
                break

        # Final summary
        if self.monitor:
            self.monitor.stop_training("completed")
            self.monitor.disconnect()
        total_time = (time.time() - start_time) / 3600
        print(f"\n{'=' * 60}")
        print(f"Training completed!")
        print(f"  Total epochs: {epoch + 1}")
        print(f"  Total time: {total_time:.1f} hours")
        print(f"  Best loss: {best_loss:.4f}")

        # Cleanup

        self.writer.close()

    def _train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        count = 0
        gradient_interval = 10

        for batch_idx, (view1, view2) in enumerate(self.train_loader):
            # Move to device
            view1 = view1.to(self.device, non_blocking=True)
            view2 = view2.to(self.device, non_blocking=True)

            # Forward pass
            z1 = self.model(view1)
            z2 = self.model(view2)

            # Compute loss
            loss = self.criterion(z1, z2)

            # Backward
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()

            total_loss += loss.item()
            count += 1

            # Progress logging
            if (batch_idx + 1) % 50 == 0:
                avg_loss = total_loss / (batch_idx + 1)
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)} - Loss: {avg_loss:.4f}")

            # Dashboard updates
            if self.monitor:
                step = epoch * len(self.train_loader) + batch_idx + 1
                self.monitor.on_batch_complete(
                    loss=total_loss / count,
                    step=step,
                    epoch=epoch
                )

        return total_loss / count

    def _validate(self, epoch):
        """Validate the model."""
        self.model.eval()
        total_loss = 0.0
        count = 0

        with torch.no_grad():
            for view1, view2 in self.val_loader:
                view1 = view1.to(self.device, non_blocking=True)
                view2 = view2.to(self.device, non_blocking=True)

                z1 = self.model(view1)
                z2 = self.model(view2)

                loss = self.criterion(z1, z2)

                total_loss += loss.item()
                count += 1

        return total_loss / count

    def _save_checkpoint(self, epoch, loss):
        """Save training checkpoint."""
        checkpoint_dir = Path(self.config.get("checkpoint_dir", "tinyfrog/checkpoints"))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # Save main checkpoint
        checkpoint_path = checkpoint_dir / f"epoch_{epoch}.pth"
        torch.save(
            {"epoch": epoch, "model_state_dict": self.model.state_dict(), "optimizer_state_dict": self.optimizer.state_dict(), "loss": loss, "config": self.config},
            checkpoint_path,
        )

        # Save backbone separately
        backbone_path = checkpoint_dir / f"backbone_epoch_{epoch}.pth"
        torch.save(self.model.state_dict(), backbone_path)


# ==================== Main ====================


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Optimized TinyFrog Pretraining with SimCLR", formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Data
    parser.add_argument("--data_dir", type=str, default="/mnt/inibioma", help="Directory containing raw audio files")
    parser.add_argument("--val_dir", type=str, default=None, help="Optional validation directory (auto-split if not provided)")

    # Training
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs (will stop early if no improvement)")
    parser.add_argument("--batch_size", type=int, default=128, help="Training batch size")
    parser.add_argument("--train_batch_size", type=int, default=128, help="Training batch size (alias for --batch_size)")
    parser.add_argument("--learning_rate", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--temperature", type=float, default=0.5, help="NT-Xent temperature")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience (epochs without improvement)")

    # Model
    parser.add_argument("--embedding_dim", type=int, default=64, help="Embedding dimension")
    parser.add_argument("--use_attention", action="store_true", help="Use SE attention blocks")
    parser.add_argument("--no_attention", action="store_false", dest="use_attention")

    # Audio
    parser.add_argument("--chunk_len", type=float, default=4.0, help="Chunk duration in seconds")
    parser.add_argument("--overlap", type=float, default=0.5, help="Overlap ratio between chunks")
    parser.add_argument("--sample_rate", type=int, default=16000, help="Target sample rate")

    # System
    parser.add_argument("--num_workers", type=int, default=None, help="Number of data loading workers")
    parser.add_argument("--checkpoint_dir", type=str, default="tinyfrog/checkpoints", help="Directory for saving checkpoints")
    parser.add_argument("--tb_dir", type=str, default=None, help="TensorBoard log directory")
    parser.add_argument("--print_structure", action="store_true", help="Print model architecture")
    parser.add_argument("--dashboard", action="store_true", help="Enable real-time dashboard")
    parser.add_argument("--ws_url", type=str, default="ws://localhost:8000/ws", help="WebSocket URL for dashboard")

    args = parser.parse_args()

    # Build config
    config = {
        # Data
        "data_dir": args.data_dir,
        "val_dir": args.val_dir,
        # Training
        "epochs": args.epochs,
        "train_batch_size": args.train_batch_size,
        "val_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "patience": args.patience,
        # Model
        "embedding_dim": args.embedding_dim,
        "use_attention": args.use_attention,
        # Audio
        "chunk_len": args.chunk_len,
        "overlap": args.overlap,
        "sample_rate": args.sample_rate,
        # System
        "num_workers": args.num_workers or min(32, multiprocessing.cpu_count()),
        "checkpoint_dir": args.checkpoint_dir,
        "tb_dir": args.tb_dir or f"tinyfrog_runs/{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "print_structure": args.print_structure,
        # Dashboard
        "dashboard": args.dashboard,
        "ws_url": args.ws_url,
    }

    # Print configuration
    print("\n" + "=" * 60)
    print("TINYFROG PRETRAINING")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Chunk length: {args.chunk_len}s (overlap: {args.overlap * 100:.0f}%)")
    print(f"Batch size: {args.train_batch_size}")
    print(f"Learning rate: {args.learning_rate:.2e}")
    print(f"Embedding dim: {args.embedding_dim}")
    print(f"Attention: {args.use_attention}")
    print(f"Max epochs: {args.epochs}")
    print(f"Early stopping: {args.patience} epochs")
    print(f"Workers: {config['num_workers']}")
    print("=" * 60 + "\n")

    # Initialize and train
    system = TrainingSystem(config)
    system.train(max_epochs=args.epochs)


if __name__ == "__main__":
    main()
