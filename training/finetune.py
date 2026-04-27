#!/usr/bin/env python3
"""Fine-tune TinyFrog for binary classification: frog vs noise."""
import os
import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.simclr_model import TinySimCLR, FinalEdgeModel, count_parameters
from training.dataset import LazyLabeledAudioDataset
import torchaudio


def load_pretrained_backbone(model_path, embedding_dim=64, use_attention=False):
    """Load pretrained TinySimCLR backbone."""
    model = TinySimCLR(embedding_dim=embedding_dim, use_attention=use_attention)
    
    if os.path.exists(model_path):
        print(f"Loading pretrained weights from {model_path}")
        state_dict = torch.load(model_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
        print("Pretrained weights loaded successfully!")
    else:
        print(f"Warning: No pretrained model found at {model_path}, training from scratch")
    
    # Freeze backbone parameters
    for param in model.backbone.parameters():
        param.requires_grad = False
    
    return model


def train_classifier(model, train_loader, val_loader, device, epochs=20, lr=1e-3, monitor=None):
    """Train the classifier head."""
    # Classifier head (use the projection head as feature extractor, add new classifier)
    classifier = nn.Linear(128, 2).to(device)
    
    # Use only backbone features (128-dim)
    params = list(classifier.parameters())
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(params, lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    
    best_val_acc = 0.0
    best_model_state = None
    class_names = ["noise", "frog"]
    
    for epoch in range(epochs):
        # Training
        model.backbone.eval()  # Backbone frozen
        classifier.train()
        
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (spectrograms, labels) in enumerate(train_loader):
            spectrograms = spectrograms.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # Extract features using backbone
            with torch.no_grad():
                features = model.get_features(spectrograms)
            
            # Classify
            outputs = classifier(features)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            # Dashboard updates
            if monitor:
                step = epoch * len(train_loader) + batch_idx + 1
                monitor.on_batch_complete(
                    loss=train_loss / (batch_idx + 1),
                    step=step,
                    epoch=epoch
                )
        
        train_acc = 100.0 * train_correct / train_total
        
        # Validation
        classifier.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for spectrograms, labels in val_loader:
                spectrograms = spectrograms.to(device)
                labels = labels.to(device)
                
                features = model.get_features(spectrograms)
                
                outputs = classifier(features)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        val_acc = 100.0 * val_correct / val_total
        
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss/len(train_loader):.4f}, "
              f"Train Acc: {train_acc:.2f}%, Val Loss: {val_loss/len(val_loader):.4f}, "
              f"Val Acc: {val_acc:.2f}%")
        
        # Dashboard updates
        if monitor:
            lr = scheduler.get_last_lr()[0] if hasattr(scheduler, 'get_last_lr') else lr
            monitor.on_epoch_complete(
                epoch=epoch,
                train_loss=train_loss / len(train_loader),
                val_loss=val_loss / len(val_loader),
                train_acc=train_acc / 100,
                val_acc=val_acc / 100,
                learning_rate=lr
            )
            
            # Compute confusion matrix
            from sklearn.metrics import confusion_matrix, classification_report
            import numpy as np
            
            cm = confusion_matrix(all_labels, all_preds)
            report = classification_report(all_labels, all_preds, output_dict=True)
            
            class_metrics = []
            for i, class_name in enumerate(class_names):
                if str(i) in report:
                    class_metrics.append({
                        "class_name": class_name,
                        "precision": float(report[str(i)]["precision"]),
                        "recall": float(report[str(i)]["recall"]),
                        "f1_score": float(report[str(i)]["f1-score"]),
                        "support": int(report[str(i)]["support"]),
                        "epoch": epoch
                    })
            
            monitor.on_classification_epoch(
                epoch=epoch,
                confusion_matrix=cm.tolist(),
                class_names=class_names,
                class_metrics=class_metrics
            )
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = classifier.state_dict().copy()
    
    # Load best model
    classifier.load_state_dict(best_model_state)
    print(f"Best validation accuracy: {best_val_acc:.2f}%")
    
    return classifier, best_val_acc


def main():
    parser = argparse.ArgumentParser(description='Fine-tune TinyFrog for frog detection')
    parser.add_argument('--frog_dir', type=str, 
                        default='tinyfrog/data/Etiqueas_NOISE_depurado/Batrachyla_leptopus_1798audios',
                        help='Directory containing frog call audio files')
    parser.add_argument('--noise_dir', type=str, 
                        default='tinyfrog/data/Etiqueas_NOISE_depurado/NOISE_2248audios',
                        help='Directory containing noise audio files')
    parser.add_argument('--pretrained_path', type=str, 
                        default='tinyfrog/models/simclr_best_backbone.pth',
                        help='Path to pretrained backbone model')
    parser.add_argument('--output_path', type=str, default='tinyfrog/models/fine_tuned_classifier.pth',
                        help='Path to save the fine-tuned model')
    parser.add_argument('--embedding_dim', type=int, default=64,
                        help='Embedding dimension of the pretrained model')
    parser.add_argument('--use_attention', action='store_true',
                        help='Use SE attention blocks (must match pretrained model)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='Learning rate')
    parser.add_argument('--chunk_duration', type=float, default=4.0,
                        help='Duration of audio chunks in seconds')
    parser.add_argument('--sample_rate', type=int, default=16000,
                        help='Target sample rate')
    parser.add_argument('--n_mels', type=int, default=64,
                        help='Number of mel filterbanks')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='Number of data loading workers')
    parser.add_argument('--val_split', type=float, default=0.2,
                         help='Validation split ratio')
    parser.add_argument('--dashboard', action='store_true',
                         help='Enable real-time dashboard')
    parser.add_argument('--ws_url', type=str, default='ws://localhost:8000/ws',
                         help='WebSocket URL for dashboard')
    
    args = parser.parse_args()
    
    print("="*50)
    print("TinyFrog Fine-Tuning for Frog Detection")
    print("="*50)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load pretrained model
    print("\nLoading pretrained backbone...")
    model = load_pretrained_backbone(args.pretrained_path, args.embedding_dim, args.use_attention)
    model = model.to(device)
    print(f"Backbone parameters (frozen): {count_parameters(model.backbone)}")
    
    # Collect all samples
    print("\nLoading dataset...")
    samples = []
    
    frog_dir = Path(args.frog_dir)
    if frog_dir.exists():
        for f in frog_dir.rglob("*.wav"):
            samples.append((str(f), 1))
    
    noise_dir = Path(args.noise_dir)
    if noise_dir.exists():
        for f in noise_dir.rglob("*.wav"):
            samples.append((str(f), 0))
    
    print(f"Total samples: {len(samples)}")
    print(f"  Frog calls: {len([s for s in samples if s[1] == 1])}")
    print(f"  Noise: {len([s for s in samples if s[1] == 0])}")
    
    # Split into train/val
    train_samples, val_samples = train_test_split(
        samples, test_size=args.val_split, stratify=[s[1] for s in samples], random_state=42
    )
    print(f"Train: {len(train_samples)}, Val: {len(val_samples)}")
    
    # Use efficient chunked dataset that loads files lazily
    train_dataset = LazyLabeledAudioDataset(
        train_samples, chunk_duration=args.chunk_duration, 
        sample_rate=args.sample_rate, n_mels=args.n_mels
    )
    val_dataset = LazyLabeledAudioDataset(
        val_samples, chunk_duration=args.chunk_duration,
        sample_rate=args.sample_rate, n_mels=args.n_mels
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )
    
    print(f"\nBatches per epoch: {len(train_loader)}")
    
    # Setup dashboard monitor
    monitor = None
    if args.dashboard:
        try:
            from visualization.training_monitor import TrainingMonitor
            monitor = TrainingMonitor(
                ws_url=args.ws_url,
                embedding_interval=5,
                gradient_interval=10,
                model=model
            )
            monitor.connect()
            monitor.start_training({"epochs": args.epochs, "lr": args.lr})
            print(f"[+] Dashboard enabled: {args.ws_url}")
        except Exception as e:
            print(f"[!] Dashboard connection failed: {e}")
    
    # Train classifier
    print("\n" + "="*50)
    print("Training Classifier")
    print("="*50)
    
    classifier, best_val_acc = train_classifier(
        model, train_loader, val_loader, device,
        epochs=args.epochs, lr=args.lr, monitor=monitor
    )
    
    # Cleanup dashboard
    if monitor:
        monitor.stop_training("completed")
        monitor.disconnect()
    
    # Save the fine-tuned model
    print(f"\nSaving model to {args.output_path}...")
    os.makedirs(Path(args.output_path).parent, exist_ok=True)
    
    # Save classifier weights
    torch.save(classifier.state_dict(), args.output_path)
    
    # Also save the full model (backbone + classifier) for convenience
    full_model_path = args.output_path.replace('.pth', '_full.pth')
    combined_model = nn.Sequential(
        model.backbone,
        nn.Flatten(),
        classifier
    )
    torch.save(combined_model.state_dict(), full_model_path)
    
    print(f"Fine-tuning complete! Best validation accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {args.output_path}")
    print(f"Full model saved to: {full_model_path}")


if __name__ == "__main__":
    main()