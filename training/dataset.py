"""Dataset class for labeled frog vs noise classification."""
import torch
from torch.utils.data import Dataset, DataLoader
import torchaudio
from pathlib import Path
import os


class FrogNoiseDataset(Dataset):
    """Dataset for binary classification: frog calls vs noise."""
    
    def __init__(self, frog_dir, noise_dir, sample_rate=16000, 
                 n_mels=64, n_fft=1024, hop_length=160, transform=None):
        """
        Args:
            frog_dir: Directory containing frog call audio files
            noise_dir: Directory containing noise audio files
            sample_rate: Target sample rate
            n_mels: Number of mel filterbanks
            n_fft: FFT size
            hop_length: Hop length for STFT
            transform: Optional transform to apply to spectrogram
        """
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.transform = transform
        
        # Create MelSpectrogram transform
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        
        # Collect file paths and labels
        self.samples = []
        
        # Add frog samples (label = 1)
        frog_dir = Path(frog_dir)
        if frog_dir.exists():
            for f in frog_dir.rglob("*.wav"):
                self.samples.append((str(f), 1))
        
        # Add noise samples (label = 0)
        noise_dir = Path(noise_dir)
        if noise_dir.exists():
            for f in noise_dir.rglob("*.wav"):
                self.samples.append((str(f), 0))
        
        print(f"Dataset loaded: {len(self.samples)} samples ({len([s for s in self.samples if s[1]==1])} frog, {len([s for s in self.samples if s[1]==0])} noise)")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        
        try:
            waveform, sr = torchaudio.load(file_path)
            
            # Resample if needed
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
                waveform = resampler(waveform)
            
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # Compute Mel spectrogram
            mel = self.mel_spec(waveform)
            log_spec = torch.log2(mel + 1e-8)
            
            # Normalize
            log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-8)
            
            if self.transform:
                log_spec = self.transform(log_spec)
            
            return log_spec, torch.tensor(label, dtype=torch.long)
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return a dummy sample
            return torch.zeros(1, self.n_mels, 64), torch.tensor(0, dtype=torch.long)


class ChunkedFrogNoiseDataset(Dataset):
    """Dataset that chunks longer audio files into fixed-length segments."""
    
    def __init__(self, frog_dir, noise_dir, chunk_duration=4.0, sample_rate=16000, 
                 n_mels=64, n_fft=1024, hop_length=160, overlap=0.5):
        """
        Args:
            frog_dir: Directory containing frog call audio files
            noise_dir: Directory containing noise audio files
            chunk_duration: Duration of each chunk in seconds
            sample_rate: Target sample rate
            n_mels: Number of mel filterbanks
            n_fft: FFT size
            hop_length: Hop length for STFT
            overlap: Overlap ratio for chunking
        """
        self.chunk_duration = chunk_duration
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.overlap = overlap
        
        # Create MelSpectrogram transform
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )
        
        # Calculate chunk size in samples
        self.chunk_samples = int(chunk_duration * sample_rate)
        self.stride_samples = int(self.chunk_samples * (1 - overlap))
        
        # Collect file paths and labels
        self.samples = []
        
        # Add frog samples (label = 1)
        frog_dir = Path(frog_dir)
        if frog_dir.exists():
            for f in frog_dir.rglob("*.wav"):
                self.samples.append((str(f), 1))
        
        # Add noise samples (label = 0)
        noise_dir = Path(noise_dir)
        if noise_dir.exists():
            for f in noise_dir.rglob("*.wav"):
                self.samples.append((str(f), 0))
        
        print(f"Chunked dataset: {len(self.samples)} files ({len([s for s in self.samples if s[1]==1])} frog, {len([s for s in self.samples if s[1]==0])} noise)")
    
    def __len__(self):
        return len(self.samples) * 10  # Estimate ~10 chunks per file
    
    def __getitem__(self, idx):
        file_idx = idx // 10
        chunk_idx = idx % 10
        
        file_path, label = self.samples[file_idx]
        
        try:
            waveform, sr = torchaudio.load(file_path)
            
            # Resample if needed
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
                waveform = resampler(waveform)
            
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # Calculate start position for this chunk
            start = chunk_idx * self.stride_samples
            end = start + self.chunk_samples
            
            if end > waveform.shape[1]:
                # Pad if necessary
                padding = end - waveform.shape[1]
                waveform = torch.nn.functional.pad(waveform, (0, padding))
            
            chunk = waveform[:, start:end]
            
            # Compute Mel spectrogram
            mel = self.mel_spec(chunk)
            log_spec = torch.log2(mel + 1e-8)
            
            # Normalize
            log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-8)
            
            return log_spec, torch.tensor(label, dtype=torch.long)
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return torch.zeros(1, self.n_mels, 64), torch.tensor(0, dtype=torch.long)


def get_finetune_dataloader(frog_dir, noise_dir, batch_size=32, chunk_duration=4.0, 
                           sample_rate=16000, n_mels=64, num_workers=4, split_ratio=0.8):
    """
    Create train/val dataloaders for fine-tuning.
    
    Args:
        frog_dir: Directory containing frog call audio files
        noise_dir: Directory containing noise audio files
        batch_size: Batch size
        chunk_duration: Duration of audio chunks in seconds
        sample_rate: Target sample rate
        n_mels: Number of mel filterbanks
        num_workers: Number of data loading workers
        split_ratio: Train/val split ratio
    
    Returns:
        train_loader, val_loader
    """
    from sklearn.model_selection import train_test_split
    
    # Collect all samples with their labels
    samples = []
    
    frog_dir = Path(frog_dir)
    if frog_dir.exists():
        for f in frog_dir.rglob("*.wav"):
            samples.append((str(f), 1))
    
    noise_dir = Path(noise_dir)
    if noise_dir.exists():
        for f in noise_dir.rglob("*.wav"):
            samples.append((str(f), 0))
    
    # Split into train/val
    train_samples, val_samples = train_test_split(samples, test_size=1-split_ratio, 
                                                   stratify=[s[1] for s in samples],
                                                   random_state=42)
    
    print(f"Train: {len(train_samples)} samples, Val: {len(val_samples)} samples")
    
    # Create datasets
    train_dataset = LabeledAudioDataset(train_samples, sample_rate=sample_rate, 
                                         n_mels=n_mels, chunk_duration=chunk_duration)
    val_dataset = LabeledAudioDataset(val_samples, sample_rate=sample_rate, 
                                       n_mels=n_mels, chunk_duration=chunk_duration)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=num_workers, pin_memory=True)
    
    return train_loader, val_loader


class LabeledAudioDataset(Dataset):
    """Dataset for labeled audio files with chunking."""
    
    def __init__(self, samples, chunk_duration=4.0, sample_rate=16000, n_mels=64):
        self.samples = samples
        self.chunk_duration = chunk_duration
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=160,
            n_mels=n_mels
        )
        
        self.chunk_samples = int(chunk_duration * sample_rate)
        self.stride_samples = int(self.chunk_samples * 0.5)  # 50% overlap
    
    def __len__(self):
        # Estimate ~3 chunks per file
        return len(self.samples) * 3
    
    def __getitem__(self, idx):
        file_idx = idx // 3
        chunk_idx = idx % 3
        
        file_path, label = self.samples[file_idx]
        
        try:
            waveform, sr = torchaudio.load(file_path)
            
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
                waveform = resampler(waveform)
            
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # Handle short files
            if waveform.shape[1] < self.chunk_samples:
                padding = self.chunk_samples - waveform.shape[1]
                waveform = torch.nn.functional.pad(waveform, (0, padding))
                chunk = waveform
            else:
                start = chunk_idx * self.stride_samples
                end = start + self.chunk_samples
                if end > waveform.shape[1]:
                    end = waveform.shape[1]
                    start = max(0, end - self.chunk_samples)
                chunk = waveform[:, start:end]
                if chunk.shape[1] < self.chunk_samples:
                    padding = self.chunk_samples - chunk.shape[1]
                    chunk = torch.nn.functional.pad(chunk, (0, padding))
            
            mel = self.mel_spec(chunk)
            log_spec = torch.log2(mel + 1e-8)
            log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-8)
            
            return log_spec, torch.tensor(label, dtype=torch.long)
            
        except Exception as e:
            return torch.zeros(1, self.n_mels, int(self.chunk_duration * 16000 / 160)), torch.tensor(0, dtype=torch.long)


class LazyLabeledAudioDataset(Dataset):
    """Efficient dataset that loads audio on-demand with single chunk per file."""
    
    def __init__(self, samples, chunk_duration=4.0, sample_rate=16000, n_mels=64):
        self.samples = samples
        self.chunk_duration = chunk_duration
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=1024,
            hop_length=160,
            n_mels=n_mels
        )
        
        self.chunk_samples = int(chunk_duration * sample_rate)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        
        try:
            waveform, sr = torchaudio.load(file_path)
            
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=self.sample_rate)
                waveform = resampler(waveform)
            
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # Take a chunk from the middle of the file
            if waveform.shape[1] > self.chunk_samples:
                start = (waveform.shape[1] - self.chunk_samples) // 2
                chunk = waveform[:, start:start + self.chunk_samples]
            else:
                # Pad short files
                padding = self.chunk_samples - waveform.shape[1]
                chunk = torch.nn.functional.pad(waveform, (0, padding))
            
            mel = self.mel_spec(chunk)
            log_spec = torch.log2(mel + 1e-8)
            log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-8)
            
            return log_spec, torch.tensor(label, dtype=torch.long)
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return torch.zeros(1, self.n_mels, 251), torch.tensor(0, dtype=torch.long)