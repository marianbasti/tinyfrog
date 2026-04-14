#!/usr/bin/env python3
"""Simple dashboard to identify and listen to confusing audio samples."""
import streamlit as st
import torch
import torchaudio
import numpy as np
from pathlib import Path
import sys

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
    
    return log_spec, waveform


@st.cache_data
def load_model_and_predict(model_path, audio_dir):
    """Load model and run predictions on all audio files."""
    # Load model
    model = TinySimCLR(embedding_dim=64)
    checkpoint = torch.load(model_path, map_location='cpu')
    model.backbone.load_state_dict(checkpoint['backbone'])
    classifier = torch.nn.Linear(128, 2)
    classifier.load_state_dict(checkpoint['classifier'])
    
    model.eval()
    classifier.eval()
    
    # Get audio files
    frog_dir = Path(audio_dir) / 'frog'
    noise_dir = Path(audio_dir) / 'noise'
    
    results = []
    
    # Process frog samples
    for f in frog_dir.glob("*.wav"):
        try:
            spec, wave = load_audio(str(f))
            with torch.no_grad():
                features = model.get_features(spec)
                outputs = classifier(features)
                probs = torch.softmax(outputs, dim=1)
                frog_prob = probs[0, 1].item()
            
            results.append({
                'file': str(f),
                'filename': f.name,
                'true_label': 'FROG',
                'pred_prob': frog_prob,
                'pred_label': 'FROG' if frog_prob > 0.5 else 'NOISE',
                'correct': (frog_prob > 0.5)
            })
        except Exception as e:
            pass
    
    # Process noise samples
    for f in noise_dir.glob("*.wav"):
        try:
            spec, wave = load_audio(str(f))
            with torch.no_grad():
                features = model.get_features(spec)
                outputs = classifier(features)
                probs = torch.softmax(outputs, dim=1)
                frog_prob = probs[0, 1].item()
            
            results.append({
                'file': str(f),
                'filename': f.name,
                'true_label': 'NOISE',
                'pred_prob': frog_prob,
                'pred_label': 'FROG' if frog_prob > 0.5 else 'NOISE',
                'correct': (frog_prob <= 0.5)
            })
        except Exception as e:
            pass
    
    return results


def main():
    st.set_page_config(page_title="Confusing Audio Dashboard", page_icon="🐸", layout="wide")
    st.title("🐸 TinyFrog: Identify Confusing Audio Samples")
    
    model_path = st.text_input("Model Path", "tinyfrog/models/fine_tuned.pth")
    chunks_dir = st.text_input("Audio Chunks Directory", "tinyfrog/data/chunks")
    
    if st.button("Run Predictions"):
        with st.spinner("Running predictions..."):
            results = load_model_and_predict(model_path, chunks_dir)
            st.session_state['results'] = results
            st.session_state['analyzed'] = True
    
    if 'analyzed' in st.session_state and st.session_state['analyzed']:
        results = st.session_state['results']
        
        # Calculate metrics
        correct = sum(1 for r in results if r['correct'])
        total = len(results)
        accuracy = correct / total * 100
        
        # Get confusing samples
        false_positives = [r for r in results if r['true_label'] == 'NOISE' and r['pred_label'] == 'FROG']
        false_negatives = [r for r in results if r['true_label'] == 'FROG' and r['pred_label'] == 'NOISE']
        
        # Show metrics
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Samples", total)
        col2.metric("Accuracy", f"{accuracy:.1f}%")
        col3.metric("False Positives (Noise predicted as Frog)", len(false_positives))
        col4.metric("False Negatives (Frog predicted as Noise)", len(false_negatives))
        
        # Tab selection
        tab1, tab2, tab3 = st.tabs(["False Positives (Noise → Frog)", "False Negatives (Frog → Noise)", "All Predictions"])
        
        with tab1:
            st.subheader(f"Noise samples incorrectly predicted as Frog ({len(false_positives)})")
            
            # Sort by confidence (most confident false positives first)
            false_positives.sort(key=lambda x: x['pred_prob'], reverse=True)
            
            for i, r in enumerate(false_positives):
                with st.expander(f"{r['filename']} - Frog prob: {r['pred_prob']:.2f}"):
                    st.audio(r['file'])
                    st.write(f"True: {r['true_label']}, Predicted: {r['pred_label']}")
                    st.progress(r['pred_prob'])
        
        with tab2:
            st.subheader(f"Frog samples incorrectly predicted as Noise ({len(false_negatives)})")
            
            # Sort by confidence (most confident false negatives first)
            false_negatives.sort(key=lambda x: x['pred_prob'])
            
            for r in false_negatives:
                with st.expander(f"{r['filename']} - Frog prob: {r['pred_prob']:.2f}"):
                    st.audio(r['file'])
                    st.write(f"True: {r['true_label']}, Predicted: {r['pred_label']}")
                    st.progress(r['pred_prob'])
        
        with tab3:
            st.subheader(f"All Predictions ({total})")
            
            # Show as dataframe
            import pandas as pd
            df = pd.DataFrame(results)
            df['correct_icon'] = df['correct'].apply(lambda x: '✅' if x else '❌')
            st.dataframe(
                df[['filename', 'true_label', 'pred_label', 'pred_prob', 'correct_icon']],
                use_container_width=True
            )


if __name__ == "__main__":
    main()