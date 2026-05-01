#!/usr/bin/env python3
"""
Fine-tune TinyFrog for binary classification: frog vs noise.

Uses the unified model architecture and preprocessing from the v2 codebase.
Supports frozen backbone, partial unfreezing, and full fine-tuning modes.

Usage:
    python training/finetune.py \\
        --frog_dir data/Etiqueas_NOISE_depurado_v2/Batrachyla_leptopus_1798audios \\
        --noise_dir data/Etiqueas_NOISE_depurado_v2/NOISE_2248audios \\
        --pretrained_path tinyfrog_runs/v2_pretrain/checkpoints/best_model.pth \\
        --output_path models/frog_detector_v2.pth
"""

import argparse
import json
import sys
import time
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import torchaudio

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.simclr_model import TinySimCLR, FrogDetector, freeze_backbone, count_parameters
from utils.preprocessing import MelFeatureExtractor, load_audio, SAMPLE_RATE, N_MELS


# ── Dataset ────────────────────────────────────────────────────────────────


class LabeledAudioDataset(Dataset):
    """Dataset for labeled audio files with centered chunk extraction.
    
    Each file yields one spectrogram from the center of the audio (or padded
    if shorter than chunk_duration).
    """

    def __init__(
        self,
        samples: list,
        chunk_duration: float = 4.0,
    ):
        """
        Args:
            samples: List of (file_path, label) tuples
            chunk_duration: Duration in seconds for each chunk
        """
        self.samples = samples
        self.chunk_samples = int(chunk_duration * SAMPLE_RATE)
        self.mel_extractor = MelFeatureExtractor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        try:
            waveform, sr = load_audio(file_path, SAMPLE_RATE)

            # Centered chunk or pad
            if waveform.shape[1] > self.chunk_samples:
                start = (waveform.shape[1] - self.chunk_samples) // 2
                chunk = waveform[:, start : start + self.chunk_samples]
            else:
                padding = self.chunk_samples - waveform.shape[1]
                chunk = torch.nn.functional.pad(waveform, (0, padding))

            spec = self.mel_extractor(chunk)
            return spec, torch.tensor(label, dtype=torch.long)
        except Exception as e:
            print(f"  ⚠ Error: {file_path}: {e}")
            return (
                torch.zeros(1, N_MELS, int(SAMPLE_RATE * 4.0 / 160)),
                torch.tensor(0, dtype=torch.long),
            )


# ── Training ───────────────────────────────────────────────────────────────


def collect_samples(frog_dir: str, noise_dir: str) -> list:
    """Collect (file_path, label) pairs from frog and noise directories."""
    samples = []

    frog_path = Path(frog_dir)
    if frog_path.exists():
        for f in sorted(frog_path.rglob("*.wav")):
            samples.append((str(f), 1))

    noise_path = Path(noise_dir)
    if noise_path.exists():
        for f in sorted(noise_path.rglob("*.wav")):
            samples.append((str(f), 0))

    return samples


def load_pretrained_backbone(
    model_path: str,
    embedding_dim: int = 64,
    use_attention: bool = False,
    freeze: bool = True,
) -> TinySimCLR:
    """Load pretrained TinySimCLR backbone.
    
    Handles both full model checkpoints and backbone-only checkpoints.
    """
    model = TinySimCLR(
        embedding_dim=embedding_dim,
        use_attention=use_attention,
    )

    if Path(model_path).exists():
        print(f"Loading pretrained weights from {model_path}")
        state_dict = torch.load(model_path, map_location="cpu", weights_only=False)

        # Handle different checkpoint formats
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            # Training checkpoint wrapper
            state_dict = state_dict["model_state_dict"]

        model.load_state_dict(state_dict, strict=False)
        print("  ✓ Pretrained weights loaded")
    else:
        print(f"  ⚠ No pretrained model at {model_path}, training from scratch")

    if freeze:
        freeze_backbone(model)
        print("  ✓ Backbone frozen")

    return model


def train_classifier(
    model: TinySimCLR,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 20,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    unfreeze_at: int = None,
    unfreeze_lr: float = 1e-5,
    monitor = None,
) -> tuple:
    """Train a classifier head on top of a frozen (or partially frozen) backbone.
    
    Args:
        model: TinySimCLR with frozen backbone
        train_loader: Training dataloader
        val_loader: Validation dataloader
        device: torch device
        epochs: Number of training epochs
        lr: Initial learning rate for classifier
        weight_decay: Weight decay for optimizer
        unfreeze_at: Epoch at which to unfreeze backbone (None = keep frozen)
        unfreeze_lr: Learning rate for backbone after unfreezing
        monitor: Optional dashboard monitor
        
    Returns:
        (best_model_state_dict, best_val_acc, history)
    """
    # Create classifier head
    classifier = nn.Linear(128, 2).to(device)
    criterion = nn.CrossEntropyLoss()

    # Phase 1: classifier only
    optimizer = optim.AdamW(classifier.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=5, factor=0.5
    )

    best_val_acc = 0.0
    best_state = None
    history = defaultdict(list)
    class_names = ["noise", "frog"]

    for epoch in range(epochs):
        # ── Unfreeze backbone at specified epoch ──
        if unfreeze_at is not None and epoch == unfreeze_at:
            print(f"\n  ★ Unfreezing backbone at epoch {epoch + 1} (lr={unfreeze_lr})")
            for param in model.backbone.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(
                [
                    {"params": model.backbone.parameters(), "lr": unfreeze_lr},
                    {"params": classifier.parameters(), "lr": unfreeze_lr * 10},
                ],
                weight_decay=weight_decay,
            )
            scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", patience=5, factor=0.5
            )

        # ── Training ──
        if epoch >= (unfreeze_at or epochs):
            model.train()
        else:
            model.backbone.eval()
            model.projection.train()  # projection doesn't matter, but classifier does
        classifier.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (specs, labels) in enumerate(train_loader):
            specs, labels = specs.to(device), labels.to(device)

            optimizer.zero_grad()
            features = model.get_features(specs)
            outputs = classifier(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            if monitor:
                step = epoch * len(train_loader) + batch_idx + 1
                monitor.on_batch_complete(
                    loss=train_loss / (batch_idx + 1), step=step, epoch=epoch
                )

        train_acc = 100.0 * train_correct / max(train_total, 1)

        # ── Validation ──
        model.eval()
        classifier.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for specs, labels in val_loader:
                specs, labels = specs.to(device), labels.to(device)
                features = model.get_features(specs)
                outputs = classifier(features)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                all_preds.extend(predicted.cpu().numpy().tolist())
                all_labels.extend(labels.cpu().numpy().tolist())

        val_acc = 100.0 * val_correct / max(val_total, 1)
        scheduler.step(val_loss)

        # ── Logging ──
        print(
            f"  Epoch {epoch + 1:3d}/{epochs} | "
            f"Train Loss: {train_loss / len(train_loader):.4f} | "
            f"Train Acc: {train_acc:.1f}% | "
            f"Val Loss: {val_loss / len(val_loader):.4f} | "
            f"Val Acc: {val_acc:.1f}%"
        )

        # History
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss / len(train_loader))
        history["val_loss"].append(val_loss / len(val_loader))
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Dashboard
        if monitor and all_labels:
            cm = confusion_matrix(all_labels, all_preds)
            report = classification_report(
                all_labels, all_preds, output_dict=True, zero_division=0
            )
            class_metrics = []
            for i, name in enumerate(class_names):
                if str(i) in report:
                    class_metrics.append({
                        "class_name": name,
                        "precision": float(report[str(i)]["precision"]),
                        "recall": float(report[str(i)]["recall"]),
                        "f1_score": float(report[str(i)]["f1-score"]),
                        "support": int(report[str(i)]["support"]),
                        "epoch": epoch,
                    })
            monitor.on_classification_epoch(
                epoch=epoch,
                confusion_matrix=cm.tolist(),
                class_names=class_names,
                class_metrics=class_metrics,
            )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {
                "backbone": model.backbone.state_dict(),
                "classifier": classifier.state_dict(),
            }

    # Restore best model
    classifier.load_state_dict(best_state["classifier"])
    print(f"\n  ✓ Best validation accuracy: {best_val_acc:.2f}%")
    return best_state, best_val_acc, dict(history)


# ── CLI ────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="TinyFrog v2 Fine-tuning for Frog Detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Directories
    parser.add_argument(
        "--frog_dir", type=str,
        default="data/Etiqueas_NOISE_depurado_v2/Batrachyla_leptopus_1798audios",
    )
    parser.add_argument(
        "--noise_dir", type=str,
        default="data/Etiqueas_NOISE_depurado_v2/NOISE_2248audios",
    )
    parser.add_argument(
        "--pretrained_path", type=str,
        default="tinyfrog_runs/v2_pretrain/checkpoints/best_model.pth",
    )
    parser.add_argument("--output_path", type=str, default="models/frog_detector_v2.pth")

    # Model
    parser.add_argument("--embedding_dim", type=int, default=64)
    parser.add_argument("--use_attention", action="store_true")
    parser.add_argument("--unfreeze_at", type=int, default=None,
                        help="Epoch to unfreeze backbone for full fine-tuning")
    parser.add_argument("--unfreeze_lr", type=float, default=1e-5)

    # Training
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--val_split", type=float, default=0.2)

    # Audio
    parser.add_argument("--chunk_duration", type=float, default=4.0)

    # System
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--dashboard", action="store_true")
    parser.add_argument("--ws_url", type=str, default="ws://localhost:8000/ws")

    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("TINYFROG v2 FINE-TUNING")
    print("=" * 60)
    print(f"  Device: {device}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")

    # Collect samples
    print("\nCollecting samples...")
    samples = collect_samples(args.frog_dir, args.noise_dir)
    n_frog = len([s for s in samples if s[1] == 1])
    n_noise = len([s for s in samples if s[1] == 0])
    print(f"  Frog: {n_frog} | Noise: {n_noise} | Total: {len(samples)}")

    # Split
    train_samples, val_samples = train_test_split(
        samples, test_size=args.val_split,
        stratify=[s[1] for s in samples], random_state=42,
    )
    print(f"  Train: {len(train_samples)} | Val: {len(val_samples)}")

    # Datasets
    train_ds = LabeledAudioDataset(train_samples, chunk_duration=args.chunk_duration)
    val_ds = LabeledAudioDataset(val_samples, chunk_duration=args.chunk_duration)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Load pretrained model
    print(f"\nLoading pretrained backbone: {args.pretrained_path}")
    model = load_pretrained_backbone(
        args.pretrained_path, args.embedding_dim, args.use_attention, freeze=True
    )
    model = model.to(device)
    print(f"  Backbone params: {count_parameters(model.backbone):,}")

    # Dashboard
    monitor = None
    if args.dashboard:
        try:
            from visualization.training_monitor import TrainingMonitor
            monitor = TrainingMonitor(ws_url=args.ws_url)
            monitor.connect()
            monitor.start_training({"epochs": args.epochs, "lr": args.lr})
            print(f"  ✓ Dashboard: {args.ws_url}")
        except Exception as e:
            print(f"  ⚠ Dashboard failed: {e}")

    # Train
    print("\n" + "=" * 60)
    print("TRAINING")
    print("=" * 60)

    best_state, best_acc, history = train_classifier(
        model, train_loader, val_loader, device,
        epochs=args.epochs, lr=args.lr,
        weight_decay=args.weight_decay,
        unfreeze_at=args.unfreeze_at,
        unfreeze_lr=args.unfreeze_lr,
        monitor=monitor,
    )

    if monitor:
        monitor.stop_training("completed")
        monitor.disconnect()

    # Save model
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(best_state, str(output_path))
    print(f"\n✓ Model saved: {output_path}")

    # Save history
    history_path = output_path.with_suffix(".json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"✓ History saved: {history_path}")

    print(f"\n{'=' * 60}")
    print(f"Fine-tuning complete! Best accuracy: {best_acc:.2f}%")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
