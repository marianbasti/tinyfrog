#!/usr/bin/env python3
"""
Optimized pretraining script for TinyFrog using SimCLR contrastive learning.

Uses on-the-fly chunking to avoid disk I/O bottlenecks.
Model architecture and preprocessing are imported from the unified modules.

Usage:
    python pretrain_optimized.py --data_dir /mnt/inibioma --run_name v2_pretrain
"""

import os
import sys
import argparse
import json
import time
import random
import warnings
from datetime import datetime
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import multiprocessing

os.environ["USE_NNPACK"] = "0"
warnings.filterwarnings("ignore")

# ── Unified imports ────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from models.simclr_model import TinySimCLR, count_parameters
from utils.preprocessing import (
    MelFeatureExtractor,
    load_audio,
    SAMPLE_RATE,
    N_MELS,
    N_FFT,
    HOP_LENGTH,
)

# ── Dataset ────────────────────────────────────────────────────────────────


class ContrastiveTransform:
    """Generates two augmented views of the same audio spectrogram.
    
    Applies SpecAugment (time/frequency masking) and Gaussian noise
    with random dropout for diversity.
    """

    def __init__(self, time_mask_param=40, freq_mask_param=15):
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param=time_mask_param)
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param=freq_mask_param)

    def __call__(self, x):
        return self._augment(x.clone()), self._augment(x.clone())

    def _augment(self, spec):
        if random.random() < 0.8:
            spec = self.time_mask(spec)
        if random.random() < 0.8:
            spec = self.freq_mask(spec)
        if random.random() < 0.5:
            noise = torch.randn_like(spec) * 0.02
            spec = torch.clamp(spec + noise, min=-30)
        return spec


class OnTheFlyDataset(Dataset):
    """Memory-efficient dataset: builds chunk index from metadata only, loads audio on demand."""

    def __init__(
        self,
        audio_dir: str,
        chunk_len: float = 4.0,
        overlap: float = 0.5,
        augment: bool = True,
        max_workers: int = 32,
    ):
        self.audio_dir = Path(audio_dir)
        self.chunk_len = chunk_len
        self.overlap = overlap
        self.augment = augment
        self.max_workers = max_workers
        self.chunk_samples = int(chunk_len * SAMPLE_RATE)

        # Build chunk index from metadata (no audio loaded)
        self.audio_files = self._collect_files()
        print(f"[+] Extracting audio metadata in parallel ({max_workers} workers)...")
        self.chunks = self._build_chunk_index_parallel()
        print(f"[+] Found {len(self.chunks):,} chunks from {len(self.audio_files)} files")

        if augment:
            self.transform = ContrastiveTransform()
        else:
            self.transform = None

        # Feature extractor (lazy init per worker)
        self._mel_extractor = None

    @property
    def mel_extractor(self):
        if self._mel_extractor is None:
            self._mel_extractor = MelFeatureExtractor()
        return self._mel_extractor

    def _collect_files(self):
        extensions = (".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma")
        files = set()
        for ext in extensions:
            files.update(self.audio_dir.rglob(f"*{ext}"))
            files.update(self.audio_dir.rglob(f"*{ext.upper()}"))
        return sorted(files)

    def _build_chunk_index_parallel(self):
        window_size = self.chunk_samples
        stride = max(1, int(window_size * (1 - self.overlap)))
        file_paths = [str(f) for f in self.audio_files]

        chunk_data = []
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._get_file_chunks, fp, window_size, stride): fp
                for fp in file_paths
            }
            for future in as_completed(futures):
                try:
                    chunk_data.extend(future.result())
                except Exception:
                    pass
        return chunk_data

    @staticmethod
    def _get_file_chunks(file_path: str, window_size: int, stride: int) -> list:
        chunks = []
        try:
            info = torchaudio.info(file_path)
            num_samples = info.num_frames
            if num_samples < window_size:
                return chunks
            num_chunks = max(1, (num_samples - window_size) // stride + 1)
            for i in range(num_chunks):
                start = i * stride
                chunks.append((file_path, start, window_size, info.sample_rate))
            # Remainder
            remainder_start = (num_chunks - 1) * stride
            if num_samples - remainder_start >= SAMPLE_RATE // 2:
                chunks.append((file_path, remainder_start, window_size, info.sample_rate))
        except Exception:
            pass
        return chunks

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        file_path, start, length, orig_sr = self.chunks[idx]
        try:
            waveform, sr = load_audio(file_path, SAMPLE_RATE)
            chunk = waveform[:, start : start + length]
            if chunk.shape[1] < length:
                chunk = torch.nn.functional.pad(chunk, (0, length - chunk.shape[1]))

            spec = self.mel_extractor(chunk)

            if self.transform:
                return self.transform(spec)
            v1 = ContrastiveTransform()._augment(spec.clone())
            v2 = ContrastiveTransform()._augment(spec.clone())
            return v1, v2
        except Exception:
            default = torch.zeros(1, N_MELS, int(SAMPLE_RATE * self.chunk_len / HOP_LENGTH))
            v1, v2 = ContrastiveTransform()(default)
            return v1, v2


# ── Loss ───────────────────────────────────────────────────────────────────


class NTXentLoss(nn.Module):
    """Normalized Temperature-scaled Cross Entropy loss for SimCLR."""

    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    def forward(self, z1, z2):
        b = z1.size(0)
        z1 = nn.functional.normalize(z1, dim=1)
        z2 = nn.functional.normalize(z2, dim=1)
        z = torch.cat([z1, z2], dim=0)
        sim = torch.mm(z, z.T) / self.temperature
        labels = torch.cat([
            torch.arange(b, device=z.device),
            torch.arange(b, device=z.device) + b,
        ])
        return self.criterion(sim, labels)


# ── Training System ────────────────────────────────────────────────────────


class TrainingSystem:
    """Manages the full SimCLR training loop."""

    def __init__(self, config: dict):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        run_id = config.get("run_name", datetime.now().strftime("%Y%m%d_%H%M%S"))
        self.run_id = run_id
        self.writer = SummaryWriter(log_dir=config.get("tb_dir", f"tinyfrog_runs/{run_id}"))

        # Dashboard monitor (optional)
        self.monitor = None
        if config.get("dashboard"):
            try:
                from visualization.training_monitor import TrainingMonitor
                self.monitor = TrainingMonitor(ws_url=config.get("ws_url", "ws://localhost:8001/ws"))
                self.monitor.connect()
                print(f"[+] Dashboard enabled: {config.get('ws_url')}")
            except Exception as e:
                print(f"[!] Dashboard unavailable: {e}")

        self._setup_model()
        self._setup_data()
        self._setup_training()

        if self.monitor:
            self.monitor.model = self.model

        self.stats = defaultdict(list)
        print(f"\n[+] Training on {self.device}")
        if torch.cuda.is_available():
            print(f"[+] GPU: {torch.cuda.get_device_name(0)}")
            total_mem = torch.cuda.mem_get_info(0)[0] / 1024**3
            print(f"[+] GPU memory: {total_mem:.1f} GB")

    def _setup_model(self):
        cfg = self.config
        self.model = TinySimCLR(
            embedding_dim=cfg["embedding_dim"],
            use_attention=cfg["use_attention"],
        ).to(self.device)

        total = count_parameters(self.model)
        print(f"[+] Model: {total:,} trainable parameters")
        if cfg.get("print_structure"):
            self._print_model_summary()

    def _print_model_summary(self):
        print("\n" + "=" * 60)
        print("MODEL ARCHITECTURE")
        print("=" * 60)
        for name, module in self.model.named_modules():
            if hasattr(module, "weight"):
                params = module.weight.numel() + (module.bias.numel() if module.bias is not None else 0)
                print(f"  {name:30s}: {params:8,} params")
        print("=" * 60)

    def _setup_data(self):
        print(f"\n[+] Loading dataset: {self.config['data_dir']}")

        dataset = OnTheFlyDataset(
            audio_dir=self.config["data_dir"],
            chunk_len=self.config["chunk_len"],
            overlap=self.config["overlap"],
            augment=True,
            max_workers=self.config.get("num_workers", 32),
        )

        nw = self.config.get("num_workers", 32)
        self.train_loader = DataLoader(
            dataset,
            batch_size=self.config["train_batch_size"],
            shuffle=True,
            num_workers=nw,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True if nw > 0 else False,
            prefetch_factor=4 if nw > 0 else None,
        )
        print(f"[+] Training: {len(dataset):,} chunks, batch={self.config['train_batch_size']}")

        if self.config.get("val_dir"):
            val_ds = OnTheFlyDataset(
                audio_dir=self.config["val_dir"],
                chunk_len=self.config["chunk_len"],
                overlap=self.config["overlap"],
                augment=False,
                max_workers=min(8, multiprocessing.cpu_count()),
            )
            self.val_loader = DataLoader(
                val_ds, batch_size=self.config.get("val_batch_size", 128),
                shuffle=False, num_workers=min(8, multiprocessing.cpu_count()), pin_memory=True,
            )
            print(f"[+] Validation: {len(val_ds):,} chunks")
        else:
            self.val_loader = None

    def _setup_training(self):
        self.criterion = NTXentLoss(temperature=self.config["temperature"]).to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config["learning_rate"],
            weight_decay=1e-4,
        )
        total_steps = self.config["epochs"] * len(self.train_loader)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=10, T_mult=2
        )
        print(f"[+] Optimizer: AdamW (lr={self.config['learning_rate']:.2e})")
        print(f"[+] Total steps: {total_steps:,}")

        self.start_epoch = self._try_load_checkpoint()

    def _try_load_checkpoint(self) -> int:
        checkpoint_dir = Path(self.config.get("checkpoint_dir", f"tinyfrog_runs/{self.run_id}/checkpoints"))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        checkpoints = sorted(checkpoint_dir.glob("epoch_*.pth"))
        if checkpoints:
            latest = checkpoints[-1]
            ckpt = torch.load(latest, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start = ckpt["epoch"] + 1
            print(f"[+] Resumed from epoch {ckpt['epoch']} (loss: {ckpt['loss']:.4f})")
            return start
        return 0

    # ── Training loop ────────────────────────────────────────────────────

    def train(self, max_epochs: int = None):
        patience = self.config.get("patience", float("inf"))
        best_loss = float("inf")
        no_improve = 0
        start_time = time.time()

        if self.monitor:
            self.monitor.start_training(self.config)

        for epoch in range(self.start_epoch, max_epochs or 1000):
            t0 = time.time()
            train_loss = self._train_epoch(epoch)
            self.scheduler.step()

            val_loss = self._validate(epoch) if self.val_loader else None
            elapsed = time.time() - t0

            print(f"\nEpoch {epoch + 1} | Train: {train_loss:.4f} | Time: {elapsed:.1f}s"
                  + (f" | Val: {val_loss:.4f}" if val_loss else ""))

            if self.monitor:
                lr = self.scheduler.get_last_lr()[0]
                self.monitor.on_epoch_complete(
                    epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                    learning_rate=lr, duration=elapsed,
                )

            # Checkpoint
            current = val_loss if val_loss else train_loss
            self._save_checkpoint(epoch, current)

            if current < best_loss:
                best_loss = current
                no_improve = 0
                best_path = Path(self.config.get("checkpoint_dir", f"tinyfrog_runs/{self.run_id}/checkpoints")) / "best_model.pth"
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "loss": current,
                }, best_path)
                print(f"  ✓ Best model (loss: {current:.4f})")
            else:
                no_improve += 1

            if no_improve >= patience:
                print(f"\n[✗] Early stopping at epoch {epoch + 1} (best: {best_loss:.4f})")
                break

        if self.monitor:
            self.monitor.stop_training("completed")
            self.monitor.disconnect()

        total_h = (time.time() - start_time) / 3600
        print(f"\n{'=' * 60}")
        print(f"Done! Epochs: {epoch + 1} | Time: {total_h:.1f}h | Best: {best_loss:.4f}")
        self.writer.close()

    def _train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        count = 0

        for batch_idx, (v1, v2) in enumerate(self.train_loader):
            v1, v2 = v1.to(self.device, non_blocking=True), v2.to(self.device, non_blocking=True)

            z1 = self.model(v1)  # TinySimCLR forward returns (features, embeddings)
            z2 = self.model(v2)
            # z1, z2 are tuples (features, embeddings); we want embeddings
            z1 = z1[1] if isinstance(z1, tuple) else z1
            z2 = z2[1] if isinstance(z2, tuple) else z2

            loss = self.criterion(z1, z2)

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            total_loss += loss.item()
            count += 1

            if (batch_idx + 1) % 100 == 0:
                print(f"  Batch {batch_idx + 1}/{len(self.train_loader)} - Loss: {total_loss / count:.4f}")

            if self.monitor:
                step = epoch * len(self.train_loader) + batch_idx + 1
                self.monitor.on_batch_complete(loss=total_loss / count, step=step, epoch=epoch)

        return total_loss / max(count, 1)

    def _validate(self, epoch):
        self.model.eval()
        total_loss = 0.0
        count = 0
        with torch.no_grad():
            for v1, v2 in self.val_loader:
                v1, v2 = v1.to(self.device), v2.to(self.device)
                z1 = self.model(v1)
                z2 = self.model(v2)
                z1 = z1[1] if isinstance(z1, tuple) else z1
                z2 = z2[1] if isinstance(z2, tuple) else z2
                total_loss += self.criterion(z1, z2).item()
                count += 1
        return total_loss / max(count, 1)

    def _save_checkpoint(self, epoch, loss):
        checkpoint_dir = Path(self.config.get("checkpoint_dir", f"tinyfrog_runs/{self.run_id}/checkpoints"))
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        torch.save({
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "loss": loss,
            "config": {k: v for k, v in self.config.items() if k != "dashboard"},
        }, checkpoint_dir / f"epoch_{epoch}.pth")


# ── CLI ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="TinyFrog v2 Pretraining with SimCLR",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Data
    parser.add_argument("--data_dir", type=str, default="/mnt/inibioma")
    parser.add_argument("--val_dir", type=str, default=None)

    # Training
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--train_batch_size", type=int, default=128)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--temperature", type=float, default=0.5)
    parser.add_argument("--patience", type=int, default=10)

    # Model
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--use_attention", action="store_true")
    parser.add_argument("--no_attention", action="store_false", dest="use_attention")
    parser.set_defaults(use_attention=False)

    # Audio
    parser.add_argument("--chunk_len", type=float, default=4.0)
    parser.add_argument("--overlap", type=float, default=0.5)

    # System
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--run_name", type=str, default=None,
                        help="Run identifier for checkpoint/log directory")
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--tb_dir", type=str, default=None)
    parser.add_argument("--print_structure", action="store_true")
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--ws_url", type=str, default="ws://localhost:8000/ws")

    args = parser.parse_args()
    run_name = args.run_name or f"v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    config = {
        "data_dir": args.data_dir,
        "val_dir": args.val_dir,
        "epochs": args.epochs,
        "train_batch_size": args.train_batch_size or args.batch_size,
        "val_batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "temperature": args.temperature,
        "patience": args.patience,
        "embedding_dim": args.embedding_dim,
        "use_attention": args.use_attention,
        "chunk_len": args.chunk_len,
        "overlap": args.overlap,
        "num_workers": args.num_workers or min(32, multiprocessing.cpu_count()),
        "run_name": run_name,
        "checkpoint_dir": args.checkpoint_dir or f"tinyfrog_runs/{run_name}/checkpoints",
        "tb_dir": args.tb_dir or f"tinyfrog_runs/{run_name}/tb",
        "print_structure": args.print_structure,
        "dashboard": args.dashboard,
        "ws_url": args.ws_url,
    }

    print("\n" + "=" * 60)
    print("TINYFROG v2 PRETRAINING")
    print("=" * 60)
    print(f"  Run: {run_name}")
    print(f"  Data: {args.data_dir}")
    print(f"  Chunks: {args.chunk_len}s ({args.overlap * 100:.0f}% overlap)")
    print(f"  Batch: {config['train_batch_size']} | LR: {args.learning_rate:.2e}")
    print(f"  Embedding: {args.embedding_dim} | Attention: {args.use_attention}")
    print(f"  Epochs: {args.epochs} | Patience: {args.patience}")
    print(f"  Workers: {config['num_workers']}")
    print(f"  Checkpoints: {config['checkpoint_dir']}")
    print("=" * 60 + "\n")

    system = TrainingSystem(config)
    system.train(max_epochs=args.epochs)


if __name__ == "__main__":
    main()
