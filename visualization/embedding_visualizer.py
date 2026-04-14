"""Embedding visualization for TinyFrog model embeddings using UMAP and t-SNE."""
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, Tuple, List, Union


class EmbeddingVisualizer:
    """Visualizer for model embeddings with multiple dimensionality reduction techniques."""

    def __init__(self, model_path: str = None, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        """
        Initialize the embedding visualizer.
        
        Args:
            model_path (str): Path to the trained model
            device (str): Device to run computations on
        """
        self.model_path = model_path
        self.device = device
        self.model = None
        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path: str):
        """Load the trained model for embedding extraction."""
        from ..models.simclr_model import TinySimCLR
        self.model = TinySimCLR()
        
        # Load the trained model weights
        checkpoint = torch.load(model_path, map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'], strict=False)
        else:
            self.model.load_state_dict(checkpoint, strict=False)
        
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded from {model_path}")

    def extract_embeddings(self, dataloader, max_samples: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract embeddings from the model for visualization.
        
        Args:
            dataloader: DataLoader with audio data
            max_samples (int): Maximum number of samples to extract embeddings for
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: embeddings and labels (if available)
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        embeddings = []
        labels = []  # Could be cluster assignments or original class labels
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if len(embeddings) >= max_samples:
                    break
                
                # Handle different batch formats (with/without labels)
                if isinstance(batch, (list, tuple)):
                    if len(batch) == 2:  # (data, labels) or (view1, view2)
                        data, target = batch
                        if target is not None:
                            labels.extend(target.cpu().numpy())
                    else:  # (view1, view2) - no labels
                        data = batch[0] if len(batch[0].shape) == 4 else batch  # Handle contrastive pairs
                else:
                    data = batch
                
                # Ensure data is on correct device
                if isinstance(data, torch.Tensor):
                    data = data.to(self.device)
                elif isinstance(data, (list, tuple)):
                    data = data[0].to(self.device)  # Take first view for contrastive
                
                # Extract features using model backbone
                features, _ = self.model(data)
                embeddings.extend(features.cpu().numpy())
        
        # Limit to max_samples
        embeddings = np.array(embeddings[:max_samples])
        labels = np.array(labels[:max_samples]) if labels else np.zeros(len(embeddings))
        
        print(f"Extracted {len(embeddings)} embeddings")
        return embeddings, labels

    def apply_umap(self, embeddings: np.ndarray, n_neighbors: int = 15, min_dist: float = 0.1) -> np.ndarray:
        """
        Apply UMAP dimensionality reduction to embeddings.
        
        Args:
            embeddings: High-dimensional embeddings
            n_neighbors: Number of neighbors for UMAP
            min_dist: Minimum distance for UMAP
            
        Returns:
            np.ndarray: 2D UMAP embeddings
        """
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=2,
            random_state=42
        )
        umap_embeddings = reducer.fit_transform(embeddings)
        return umap_embeddings

    def apply_tsne(self, embeddings: np.ndarray, perplexity: float = 30.0) -> np.ndarray:
        """
        Apply t-SNE dimensionality reduction to embeddings.
        
        Args:
            embeddings: High-dimensional embeddings
            perplexity: Perplexity parameter for t-SNE
            
        Returns:
            np.ndarray: 2D t-SNE embeddings
        """
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            random_state=42,
            n_iter=1000
        )
        tsne_embeddings = tsne.fit_transform(embeddings)
        return tsne_embeddings

    def apply_pca(self, embeddings: np.ndarray, n_components: int = 2) -> np.ndarray:
        """
        Apply PCA dimensionality reduction to embeddings.
        
        Args:
            embeddings: High-dimensional embeddings
            n_components: Number of components for PCA
            
        Returns:
            np.ndarray: 2D PCA embeddings
        """
        pca = PCA(n_components=n_components, random_state=42)
        pca_embeddings = pca.fit_transform(embeddings)
        return pca_embeddings

    def visualize_embeddings_2d(self, embeddings: np.ndarray, labels: np.ndarray = None, 
                                method: str = 'umap', title: str = 'Embeddings Visualization',
                                figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
        """
        Create 2D visualization of embeddings using specified method.
        
        Args:
            embeddings: High-dimensional embeddings
            labels: Labels for coloring points (optional)
            method: Dimensionality reduction method ('umap', 'tsne', 'pca')
            title: Title for the plot
            figsize: Figure size
            
        Returns:
            matplotlib.figure.Figure: The plot figure
        """
        # Apply dimensionality reduction
        if method.lower() == 'umap':
            reduced_embeddings = self.apply_umap(embeddings)
        elif method.lower() == 'tsne':
            reduced_embeddings = self.apply_tsne(embeddings)
        elif method.lower() == 'pca':
            reduced_embeddings = self.apply_pca(embeddings)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'umap', 'tsne', or 'pca'")
        
        # Create the plot
        fig, ax = plt.subplots(figsize=figsize)
        
        if labels is not None and len(np.unique(labels)) > 1:
            # Color by labels
            scatter = ax.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], 
                               c=labels, cmap='tab10', alpha=0.7, s=20)
            plt.colorbar(scatter, ax=ax)
        else:
            # Single color
            ax.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], 
                      alpha=0.7, s=20, c='blue')
        
        ax.set_title(f'{title} - {method.upper()}')
        ax.set_xlabel(f'{method.upper()} Component 1')
        ax.set_ylabel(f'{method.upper()} Component 2')
        ax.grid(True, alpha=0.3)
        
        return fig

    def interactive_embedding_plot(self, embeddings: np.ndarray, labels: np.ndarray = None,
                                   method: str = 'umap', title: str = 'Interactive Embeddings',
                                   color_by_cluster: bool = True) -> go.Figure:
        """
        Create an interactive 3D embedding visualization using Plotly.
        
        Args:
            embeddings: High-dimensional embeddings
            labels: Labels for coloring points (optional)
            method: Dimensionality reduction method ('umap', 'tsne', 'pca')
            title: Title for the plot
            color_by_cluster: Whether to color by cluster labels if available
            
        Returns:
            plotly.graph_objects.Figure: Interactive plot figure
        """
        # Apply 3D dimensionality reduction
        if method.lower() == 'umap':
            reducer = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=42)
            reduced_embeddings = reducer.fit_transform(embeddings)
        elif method.lower() == 'tsne':
            tsne = TSNE(n_components=3, perplexity=30.0, random_state=42, n_iter=1000)
            reduced_embeddings = tsne.fit_transform(embeddings)
        elif method.lower() == 'pca':
            pca = PCA(n_components=3, random_state=42)
            reduced_embeddings = pca.fit_transform(embeddings)
        else:
            raise ValueError(f"Unknown method: {method}. Use 'umap', 'tsne', or 'pca'")
        
        # Prepare data for plotting
        df = pd.DataFrame({
            'x': reduced_embeddings[:, 0],
            'y': reduced_embeddings[:, 1], 
            'z': reduced_embeddings[:, 2],
            'label': labels if labels is not None else np.zeros(len(embeddings))
        })
        
        # Create color mapping based on labels
        if labels is not None and len(np.unique(labels)) > 1 and color_by_cluster:
            fig = px.scatter_3d(df, x='x', y='y', z='z', 
                               color='label',
                               title=f'{title} - {method.upper()}',
                               labels={'label': 'Cluster'})
        else:
            df['cluster'] = ['Cluster 0' if l == 0 else f'Cluster {l}' for l in df['label']]
            fig = px.scatter_3d(df, x='x', y='y', z='z', 
                               color='cluster',
                               title=f'{title} - {method.upper()}')
        
        fig.update_traces(marker=dict(size=4))
        fig.update_layout(height=700)
        
        return fig

    def compare_reduction_methods(self, embeddings: np.ndarray, labels: np.ndarray = None,
                                  figsize: Tuple[int, int] = (18, 6)) -> plt.Figure:
        """
        Compare different dimensionality reduction methods side by side.
        
        Args:
            embeddings: High-dimensional embeddings
            labels: Labels for coloring points (optional)
            figsize: Figure size for the subplots
            
        Returns:
            matplotlib.figure.Figure: The plot figure
        """
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        methods = ['UMAP', 't-SNE', 'PCA']
        
        for idx, method in enumerate(methods):
            ax = axes[idx]
            
            if method == 'UMAP':
                reduced_embeddings = self.apply_umap(embeddings)
            elif method == 't-SNE':
                reduced_embeddings = self.apply_tsne(embeddings)
            else:  # PCA
                reduced_embeddings = self.apply_pca(embeddings)
            
            if labels is not None and len(np.unique(labels)) > 1:
                scatter = ax.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], 
                                   c=labels, cmap='tab10', alpha=0.7, s=20)
            else:
                ax.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], 
                          alpha=0.7, s=20, c='blue')
            
            ax.set_title(f'{method} Visualization')
            ax.set_xlabel(f'{method} Component 1')
            ax.set_ylabel(f'{method} Component 2')
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

    def get_embedding_statistics(self, embeddings: np.ndarray) -> dict:
        """
        Calculate statistics about the embeddings.
        
        Args:
            embeddings: High-dimensional embeddings
            
        Returns:
            dict: Statistics about the embeddings
        """
        stats = {
            'shape': embeddings.shape,
            'mean': np.mean(embeddings),
            'std': np.std(embeddings),
            'min': np.min(embeddings),
            'max': np.max(embeddings),
            'sparsity': np.mean(embeddings == 0),  # Fraction of zero values
            'dimensionality': embeddings.shape[1]
        }
        
        # Calculate the intrinsic dimensionality estimate using PCA
        pca = PCA()
        pca.fit(embeddings)
        
        # Find number of components needed to explain 95% of variance
        cumsum_var = np.cumsum(pca.explained_variance_ratio_)
        effective_dims_95 = np.argmax(cumsum_var >= 0.95) + 1
        effective_dims_90 = np.argmax(cumsum_var >= 0.90) + 1
        
        stats['effective_dims_95'] = effective_dims_95
        stats['effective_dims_90'] = effective_dims_90
        stats['pca_explained_variance_ratio'] = pca.explained_variance_ratio_[:10]  # First 10 components
        
        return stats


if __name__ == "__main__":
    # Example usage
    import sys
    sys.path.append('../..')  # Add parent directory to path

    print("EmbeddingVisualizer initialized.")
    print("To use this visualizer, load a trained model and provide actual embeddings extracted from data.")