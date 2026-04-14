"""Spectrogram visualization for TinyFrog audio samples."""
import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from pathlib import Path
import pandas as pd
from typing import Union, List, Tuple, Optional
from ..utils.preprocessing import AudioPreprocessor


class SpectrogramVisualizer:
    """Visualizer for spectrograms and audio samples in the TinyFrog pipeline."""

    def __init__(self):
        """Initialize the spectrogram visualizer."""
        self.preprocessor = AudioPreprocessor()

    def load_audio(self, audio_path: Union[str, Path]) -> Tuple[torch.Tensor, int]:
        """
        Load audio file and return waveform and sample rate.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            Tuple[torch.Tensor, int]: Waveform and sample rate
        """
        waveform, sr = torchaudio.load(str(audio_path))
        return waveform, sr

    def create_spectrogram(self, waveform: torch.Tensor, sr: int = 16000) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
        """
        Create a spectrogram from waveform.
        
        Args:
            waveform: Audio waveform tensor
            sr: Sample rate
            
        Returns:
            Tuple[torch.Tensor, np.ndarray, np.ndarray]: Spectrogram, time axis, frequency axis
        """
        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # Apply preprocessing (Mel spectrogram)
        spec = self.preprocessor(waveform)
        
        # Create time and frequency axes for visualization
        hop_length = 160  # From preprocessing parameters
        n_fft = 1024
        time_axis = np.linspace(0, waveform.shape[1] / sr, spec.shape[2])
        freq_axis = np.linspace(0, sr / 2, spec.shape[1])
        
        return spec, time_axis, freq_axis

    def plot_spectrogram_mpl(self, spectrogram: torch.Tensor, time_axis: np.ndarray = None, 
                             freq_axis: np.ndarray = None, title: str = "Spectrogram", 
                             figsize: Tuple[int, int] = (10, 4)) -> plt.Figure:
        """
        Plot spectrogram using matplotlib.
        
        Args:
            spectrogram: Spectrogram tensor from TinyFrog model
            time_axis: Time axis values (optional)
            freq_axis: Frequency axis values (optional)
            title: Title for the plot
            figsize: Figure size
            
        Returns:
            matplotlib.figure.Figure: Plot figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Convert spectrogram to numpy for plotting
        spec_np = spectrogram.squeeze().cpu().numpy()
        
        # If no axes provided, create default ones
        if time_axis is None:
            time_axis = np.arange(spec_np.shape[1])
        if freq_axis is None:
            freq_axis = np.arange(spec_np.shape[0])
        
        im = ax.imshow(spec_np, aspect='auto', origin='lower', 
                       extent=[time_axis[0], time_axis[-1], freq_axis[0], freq_axis[-1]],
                       cmap='viridis')
        
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Frequency bin')
        ax.set_title(title)
        
        plt.colorbar(im, ax=ax, label='Magnitude (log)')
        plt.tight_layout()
        
        return fig

    def plot_audio_waveform(self, waveform: torch.Tensor, sr: int = 16000, 
                           title: str = "Audio Waveform", figsize: Tuple[int, int] = (10, 3)) -> plt.Figure:
        """
        Plot audio waveform.
        
        Args:
            waveform: Audio waveform tensor
            sr: Sample rate
            title: Title for the plot
            figsize: Figure size
            
        Returns:
            matplotlib.figure.Figure: Plot figure
        """
        fig, ax = plt.subplots(figsize=figsize)
        
        # Convert to numpy and handle multi-channel
        if waveform.dim() > 1 and waveform.shape[0] > 1:
            waveform_np = waveform.mean(dim=0).cpu().numpy()
        else:
            waveform_np = waveform.squeeze().cpu().numpy()
        
        time_axis = np.linspace(0, len(waveform_np) / sr, len(waveform_np))
        
        ax.plot(time_axis, waveform_np)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

    def interactive_spectrogram_plotly(self, spectrogram: torch.Tensor, time_axis: np.ndarray = None,
                                      freq_axis: np.ndarray = None, title: str = "Interactive Spectrogram") -> go.Figure:
        """
        Create an interactive spectrogram plot using Plotly.
        
        Args:
            spectrogram: Spectrogram tensor from TinyFrog model
            time_axis: Time axis values (optional)
            freq_axis: Frequency axis values (optional)
            title: Title for the plot
            
        Returns:
            plotly.graph_objects.Figure: Interactive plot figure
        """
        # Convert spectrogram to numpy for plotting
        spec_np = spectrogram.squeeze().cpu().numpy()
        
        # If no axes provided, create default ones
        if time_axis is None:
            time_axis = np.arange(spec_np.shape[1])
        if freq_axis is None:
            freq_axis = np.arange(spec_np.shape[0])
        
        fig = go.Figure(data=go.Heatmap(
            z=spec_np,
            x=time_axis,
            y=freq_axis,
            colorscale='Viridis',
            transpose=False
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Time (s)',
            yaxis_title='Frequency bin',
            width=800,
            height=400
        )
        
        return fig

    def compare_augmentations(self, audio_path: Union[str, Path], 
                             title: str = "Original vs Augmented Spectrograms",
                             figsize: Tuple[int, int] = (15, 6)) -> plt.Figure:
        """
        Compare original and augmented versions of an audio sample.
        
        Args:
            audio_path: Path to audio file
            title: Title for the plot
            figsize: Figure size
            
        Returns:
            matplotlib.figure.Figure: Plot figure with original and augmented spectrograms
        """
        # Load audio
        waveform, sr = self.load_audio(audio_path)
        
        # Create original spectrogram
        spec_original, time_axis, freq_axis = self.create_spectrogram(waveform, sr)
        
        # Create augmented version (using the contrastive transform from dataset)
        from ..training.dataset import ContrastiveTransform
        contrastive_transform = ContrastiveTransform()
        
        # Apply augmentation to get a transformed version
        spec_augmented, _, _ = contrastive_transform(spec_original.clone())
        
        # Create plots
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Original spectrogram
        im1 = axes[0].imshow(spec_original.squeeze().cpu().numpy(), aspect='auto', origin='lower',
                            extent=[time_axis[0], time_axis[-1], freq_axis[0], freq_axis[-1]],
                            cmap='viridis')
        axes[0].set_xlabel('Time (s)')
        axes[0].set_ylabel('Frequency bin')
        axes[0].set_title('Original Spectrogram')
        plt.colorbar(im1, ax=axes[0], label='Magnitude (log)')
        
        # Augmented spectrogram
        im2 = axes[1].imshow(spec_augmented.squeeze().cpu().numpy(), aspect='auto', origin='lower',
                            extent=[time_axis[0], time_axis[-1], freq_axis[0], freq_axis[-1]],
                            cmap='viridis')
        axes[1].set_xlabel('Time (s)')
        axes[1].set_ylabel('Frequency bin')
        axes[1].set_title('Augmented Spectrogram')
        plt.colorbar(im2, ax=axes[1], label='Magnitude (log)')
        
        plt.suptitle(title)
        plt.tight_layout()
        
        return fig

    def batch_visualize_spectrograms(self, audio_paths: List[Union[str, Path]], 
                                    max_display: int = 6, figsize: Tuple[int, int] = (16, 10)) -> plt.Figure:
        """
        Visualize multiple spectrograms in a grid.
        
        Args:
            audio_paths: List of paths to audio files
            max_display: Maximum number of spectrograms to display
            figsize: Figure size
            
        Returns:
            matplotlib.figure.Figure: Plot figure with multiple spectrograms
        """
        n_display = min(len(audio_paths), max_display)
        n_cols = min(3, n_display)
        n_rows = (n_display + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        if n_display == 1:
            axes = [axes]
        elif n_rows == 1:
            axes = axes if n_cols > 1 else [axes]
        else:
            axes = axes.flatten()
        
        for i in range(n_display):
            audio_path = audio_paths[i]
            try:
                waveform, sr = self.load_audio(audio_path)
                spec, time_axis, freq_axis = self.create_spectrogram(waveform, sr)
                
                im = axes[i].imshow(spec.squeeze().cpu().numpy(), aspect='auto', origin='lower',
                                   extent=[time_axis[0], time_axis[-1], freq_axis[0], freq_axis[-1]],
                                   cmap='viridis')
                axes[i].set_title(f'File: {Path(audio_path).name}')
                axes[i].set_xlabel('Time (s)')
                axes[i].set_ylabel('Frequency bin')
                plt.colorbar(im, ax=axes[i], label='Magnitude (log)', shrink=0.8)
            except Exception as e:
                axes[i].text(0.5, 0.5, f'Error loading\n{Path(audio_path).name}\n{str(e)}', 
                            horizontalalignment='center', verticalalignment='center',
                            transform=axes[i].transAxes, fontsize=10)
                axes[i].set_title('Load Error')
        
        # Hide unused subplots
        for i in range(n_display, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        return fig

    def create_audio_analysis_dashboard(self, audio_path: Union[str, Path]) -> go.Figure:
        """
        Create an interactive dashboard showing audio analysis.
        
        Args:
            audio_path: Path to audio file
            
        Returns:
            plotly.graph_objects.Figure: Interactive dashboard with multiple views
        """
        # Load audio
        waveform, sr = self.load_audio(audio_path)
        
        # Create spectrogram
        spec, time_axis, freq_axis = self.create_spectrogram(waveform, sr)
        
        # Create the subplot layout
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Waveform', 'Spectrogram', 'Spectrogram (log scale)', 'Power Spectral Density'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Plot 1: Waveform
        waveform_np = waveform.squeeze().cpu().numpy()
        time_wave = np.linspace(0, len(waveform_np) / sr, len(waveform_np))
        fig.add_trace(
            go.Scatter(x=time_wave, y=waveform_np, mode='lines', name='Waveform'),
            row=1, col=1
        )
        
        # Plot 2: Spectrogram (magnitude)
        fig.add_trace(
            go.Heatmap(
                z=spec.squeeze().cpu().numpy(),
                x=time_axis,
                y=freq_axis,
                colorscale='Viridis',
                name='Spectrogram',
                showscale=False
            ),
            row=1, col=2
        )
        
        # Plot 3: Spectrogram (log magnitude)
        log_spec = torch.log10(torch.clamp(spec, min=1e-10)).squeeze().cpu().numpy()
        fig.add_trace(
            go.Heatmap(
                z=log_spec,
                x=time_axis,
                y=freq_axis,
                colorscale='Plasma',
                name='Log Spectrogram',
                showscale=False
            ),
            row=2, col=1
        )
        
        # Plot 4: Power spectral density (averaged across time)
        psd = torch.mean(spec, dim=2).squeeze().cpu().numpy()  # Average across time
        fig.add_trace(
            go.Scatter(x=freq_axis, y=psd, mode='lines', name='PSD'),
            row=2, col=2
        )
        
        fig.update_layout(height=700, showlegend=False, title_text=f"Audio Analysis: {Path(audio_path).name}")
        
        return fig

    def visualize_similarity_matrix(self, spectrograms: List[torch.Tensor], labels: List[str] = None,
                                   title: str = "Spectrogram Similarity Matrix") -> plt.Figure:
        """
        Visualize similarity matrix between spectrograms.
        
        Args:
            spectrograms: List of spectrograms to compare
            labels: Labels for each spectrogram
            title: Title for the plot
            
        Returns:
            matplotlib.figure.Figure: Plot figure with similarity matrix
        """
        n_specs = len(spectrograms)
        similarity_matrix = np.zeros((n_specs, n_specs))
        
        # Calculate similarity (cosine similarity) between spectrograms
        for i in range(n_specs):
            for j in range(n_specs):
                # Flatten spectrograms for comparison
                spec_i = spectrograms[i].flatten()
                spec_j = spectrograms[j].flatten()
                
                # Calculate cosine similarity
                dot_product = torch.dot(spec_i, spec_j)
                norms = torch.norm(spec_i) * torch.norm(spec_j)
                similarity = dot_product / (norms + 1e-8)  # Add small epsilon to avoid division by zero
                similarity_matrix[i][j] = similarity.item()
        
        # Create plot
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(similarity_matrix, cmap='coolwarm', vmin=0, vmax=1)
        
        # Add labels if provided
        if labels:
            ax.set_xticks(np.arange(len(labels)))
            ax.set_yticks(np.arange(len(labels)))
            ax.set_xticklabels(labels, rotation=45, ha="right")
            ax.set_yticklabels(labels)
        
        ax.set_title(title)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Cosine Similarity')
        
        # Add text annotations
        for i in range(n_specs):
            for j in range(n_specs):
                text = ax.text(j, i, f'{similarity_matrix[i, j]:.2f}',
                              ha="center", va="center", color="white" if similarity_matrix[i, j] < 0.5 else "black")
        
        plt.tight_layout()
        return fig


if __name__ == "__main__":
    import sys
    sys.path.append('../..')  # Add parent directory to path
    
    # Example usage
    visualizer = SpectrogramVisualizer()
    
    print("Spectrogram visualizer initialized.")
    print("To use the visualizer, load an audio file and create spectrograms from actual data.")