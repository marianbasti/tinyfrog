#!/usr/bin/env python3
"""Test the fine-tuned model on sample audio."""
import sys
from pathlib import Path
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.simclr_model import TinySimCLR


def load_audio(path, sample_rate=16000):
    """Load and preprocess audio."""
    waveform, sr = torchaudio.load(path)
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=sample_rate)
        waveform = resampler(waveform)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    expected_len = int(4.0 * sample_rate)
    if waveform.shape[1] < expected_len:
        waveform = torch.nn.functional.pad(waveform, (0, expected_len - waveform.shape[1]))
    
    mel_spec = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=1024,
        hop_length=160,
        n_mels=64
    )
    log_spec = torch.log2(mel_spec(waveform) + 1e-8)
    log_spec = torch.nn.functional.interpolate(log_spec.unsqueeze(0), size=(64, 251), mode='bilinear', align_corners=False)
    log_spec = (log_spec - log_spec.mean()) / (log_spec.std() + 1e-8)
    
    return log_spec


def main():
    model_path = 'tinyfrog/models/fine_tuned.pth'
    frog_dir = 'tinyfrog/data/chunks/frog'
    noise_dir = 'tinyfrog/data/chunks/noise'
    
    # Load model
    model = TinySimCLR(embedding_dim=64)
    checkpoint = torch.load(model_path, map_location='cpu')
    model.backbone.load_state_dict(checkpoint['backbone'])
    classifier = torch.nn.Linear(128, 2)
    classifier.load_state_dict(checkpoint['classifier'])
    
    model.eval()
    classifier.eval()
    
    print("Model loaded!")
    
    # Test on a few frog samples
    frog_files = list(Path(frog_dir).glob("*.wav"))[:5]
    noise_files = list(Path(noise_dir).glob("*.wav"))[:5]
    
    print("\nTesting on FROG samples:")
    for f in frog_files:
        spec = load_audio(f)
        with torch.no_grad():
            features = model.get_features(spec)
            outputs = classifier(features)
            probs = torch.softmax(outputs, dim=1)
        pred = "FROG" if probs[0, 1] > 0.5 else "NOISE"
        print(f"  {f.name}: {pred} ({probs[0, 1].item():.2f} frog prob)")
    
    print("\nTesting on NOISE samples:")
    for f in noise_files:
        spec = load_audio(f)
        with torch.no_grad():
            features = model.get_features(spec)
            outputs = classifier(features)
            probs = torch.softmax(outputs, dim=1)
        pred = "FROG" if probs[0, 1] > 0.5 else "NOISE"
        print(f"  {f.name}: {pred} ({probs[0, 1].item():.2f} frog prob)")


if __name__ == "__main__":
    main()