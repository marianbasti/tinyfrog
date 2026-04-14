#!/usr/bin/env python3
"""Fast fine-tuning with pre-processed chunks."""
import argparse
import sys
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
import torchaudio

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.simclr_model import TinySimCLR, count_parameters


class ChunkDataset(Dataset):
    """Dataset that loads pre-processed chunks."""
    
    def __init__(self, chunks_dir, label, sample_rate=16000, n_mels=64):
        self.chunks_dir = Path(chunks_dir)
        self.label = label
        self.n_mels = n_mels
        self.sample_rate = sample_rate
        
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=160,
            n_mels=n_mels
        )
        
        self.files = sorted(list(self.chunks_dir.glob("*.wav")))
        print(f"Loaded {len(self.files)} chunks from {chunks_dir} (label={label})")
    
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        try:
            waveform, sr = torchaudio.load(self.files[idx])
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
                waveform = resampler(waveform)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            expected_len = int(4.0 * self.sample_rate)
            if waveform.shape[1] < expected_len:
                waveform = torch.nn.functional.pad(waveform, (0, expected_len - waveform.shape[1]))
            
            mel = self.mel_spec(waveform)
            log_spec = torch.log2(mel + 1e-8)
            log_spec = torch.nn.functional.interpolate(log_spec.unsqueeze(0), size=(self.n_mels, 251), mode='bilinear', align_corners=False).squeeze(0)
            log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-8)
            
            return log_spec, torch.tensor(self.label, dtype=torch.long)
        except Exception as e:
            return torch.zeros(1, self.n_mels, 251), torch.tensor(self.label, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description='Fast fine-tune TinyFrog')
    parser.add_argument('--chunks_dir', type=str, default='tinyfrog/data/chunks',
                        help='Directory with pre-processed chunks')
    parser.add_argument('--pretrained_path', type=str, 
                        default='tinyfrog/models/simclr_best_backbone.pth')
    parser.add_argument('--output_path', type=str, default='tinyfrog/models/fine_tuned.pth')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    args = parser.parse_args()
    
    print("="*50)
    print("Fine-Tuning TinyFrog (Full Model)")
    print("="*50)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load pretrained backbone
    model = TinySimCLR(embedding_dim=64)
    if Path(args.pretrained_path).exists():
        state_dict = torch.load(args.pretrained_path, map_location='cpu')
        model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    print("Pretrained backbone loaded")
    
    # Create datasets
    frog_dir = Path(args.chunks_dir) / 'frog'
    noise_dir = Path(args.chunks_dir) / 'noise'
    
    frog_dataset = ChunkDataset(frog_dir, label=1)
    noise_dataset = ChunkDataset(noise_dir, label=0)
    
    # Combine and split
    all_data = []
    for i in range(len(frog_dataset)):
        all_data.append((frog_dataset[i][0], frog_dataset[i][1]))
    for i in range(len(noise_dataset)):
        all_data.append((noise_dataset[i][0], noise_dataset[i][1]))
    
    train_data, val_data = train_test_split(all_data, test_size=0.2, random_state=42)
    print(f"Train: {len(train_data)}, Val: {len(val_data)}")
    
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    
    # Classifier head
    classifier = nn.Linear(128, 2).to(device)
    
    # Combine backbone + classifier
    combined = nn.Sequential(model.backbone, nn.Flatten(), classifier).to(device)
    params = list(combined.parameters())
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(params, lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    best_val_acc = 0
    best_model_state = None
    
    for epoch in range(args.epochs):
        # Train
        combined.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for spectrograms, labels in train_loader:
            spectrograms, labels = spectrograms.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = combined(spectrograms)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        train_acc = 100.0 * train_correct / train_total
        scheduler.step()
        
        # Validate
        combined.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for spectrograms, labels in val_loader:
                spectrograms, labels = spectrograms.to(device), labels.to(device)
                outputs = combined(spectrograms)
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100.0 * val_correct / val_total
        print(f"Epoch {epoch+1}/{args.epochs} - Train: {train_acc:.1f}%, Val: {val_acc:.1f}%")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {
                'backbone': model.backbone.state_dict(),
                'classifier': classifier.state_dict()
            }
    
    print(f"Best Val Acc: {best_val_acc:.1f}%")
    
    # Save the model
    torch.save(best_model_state, args.output_path)
    print(f"Model saved to {args.output_path}")


if __name__ == "__main__":
    main()