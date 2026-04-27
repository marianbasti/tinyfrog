"""Clustering visualization for TinyFrog species detection."""
import torch
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple, Dict, Optional, Union
from pathlib import Path
import umap
from collections import Counter
import json


class ClusteringVisualizer:
    """Visualizer for clustering results in TinyFrog species detection."""

    def __init__(self):
        """Initialize the clustering visualizer."""
        self.cluster_labels = None
        self.cluster_centers = None
        self.embedding_data = None
        self.audio_paths = None

    def perform_clustering(self, embeddings: np.ndarray, method: str = 'kmeans', 
                          n_clusters: int = 8, **kwargs) -> np.ndarray:
        """
        Perform clustering on embeddings.
        
        Args:
            embeddings: High-dimensional embeddings
            method: Clustering method ('kmeans', 'dbscan', 'hierarchical')
            n_clusters: Number of clusters (for methods that require it)
            **kwargs: Additional arguments for clustering algorithms
            
        Returns:
            np.ndarray: Cluster labels for each embedding
        """
        if method.lower() == 'kmeans':
            clustering = KMeans(n_clusters=n_clusters, random_state=42, **kwargs)
        elif method.lower() == 'dbscan':
            clustering = DBSCAN(**kwargs)
        elif method.lower() == 'hierarchical':
            clustering = AgglomerativeClustering(n_clusters=n_clusters, **kwargs)
        else:
            raise ValueError(f"Unknown clustering method: {method}")
        
        cluster_labels = clustering.fit_predict(embeddings)
        self.cluster_labels = cluster_labels
        
        # Store cluster centers if available
        if hasattr(clustering, 'cluster_centers_'):
            self.cluster_centers = clustering.cluster_centers_
        
        return cluster_labels

    def evaluate_clustering(self, embeddings: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
        """
        Evaluate clustering quality.
        
        Args:
            embeddings: High-dimensional embeddings
            labels: Cluster labels
            
        Returns:
            Dict with clustering quality metrics
        """
        if len(np.unique(labels)) < 2:
            return {'silhouette_score': 0.0, 'n_clusters': int(len(np.unique(labels))), 'n_noise': 0, 'cluster_sizes': {}}
        
        try:
            # Silhouette score
            silhouette = silhouette_score(embeddings, labels)
        except:
            silhouette = 0.0  # Handle case with single cluster
        
        # Number of clusters
        n_clusters = len(np.unique(labels[labels != -1]))  # Don't count noise points in DBSCAN
        n_noise = np.sum(labels == -1) if -1 in labels else 0
        
        return {
            'silhouette_score': float(silhouette),
            'n_clusters': int(n_clusters),
            'n_noise': int(n_noise),
            'cluster_sizes': dict(Counter(labels))
        }

    def visualize_clusters_2d(self, embeddings: np.ndarray, labels: np.ndarray = None,
                             method: str = 'umap', title: str = 'Cluster Visualization',
                             figsize: Tuple[int, int] = (10, 8)) -> plt.Figure:
        """
        Visualize clusters in 2D using dimensionality reduction.
        
        Args:
            embeddings: High-dimensional embeddings
            labels: Cluster labels (if None, use self.cluster_labels)
            method: Dimensionality reduction method ('umap', 'tsne', 'pca')
            title: Title for the plot
            figsize: Figure size
            
        Returns:
            matplotlib.figure.Figure: Plot figure
        """
        if labels is None:
            labels = self.cluster_labels
        
        # Apply dimensionality reduction
        if method.lower() == 'umap':
            reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
            reduced_embeddings = reducer.fit_transform(embeddings)
        elif method.lower() == 'tsne':
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=2, random_state=42, perplexity=30)
            reduced_embeddings = tsne.fit_transform(embeddings)
        elif method.lower() == 'pca':
            pca = PCA(n_components=2, random_state=42)
            reduced_embeddings = pca.fit_transform(embeddings)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        scatter = ax.scatter(reduced_embeddings[:, 0], reduced_embeddings[:, 1], 
                           c=labels, cmap='tab20', alpha=0.7, s=20)
        
        ax.set_title(f'{title} - {method.upper()}')
        ax.set_xlabel(f'{method.upper()} Component 1')
        ax.set_ylabel(f'{method.upper()} Component 2')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Cluster ID')
        
        ax.grid(True, alpha=0.3)
        
        return fig

    def interactive_cluster_plot(self, embeddings: np.ndarray, labels: np.ndarray = None,
                                method: str = 'umap', title: str = 'Interactive Cluster Visualization') -> go.Figure:
        """
        Create an interactive 3D cluster visualization.
        
        Args:
            embeddings: High-dimensional embeddings
            labels: Cluster labels (if None, use self.cluster_labels)
            method: Dimensionality reduction method ('umap', 'tsne', 'pca')
            title: Title for the plot
            
        Returns:
            plotly.graph_objects.Figure: Interactive plot figure
        """
        if labels is None:
            labels = self.cluster_labels
        
        # Apply 3D dimensionality reduction
        if method.lower() == 'umap':
            reducer = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=42)
            reduced_embeddings = reducer.fit_transform(embeddings)
        elif method.lower() == 'tsne':
            from sklearn.manifold import TSNE
            tsne = TSNE(n_components=3, random_state=42, perplexity=30)
            reduced_embeddings = tsne.fit_transform(embeddings)
        elif method.lower() == 'pca':
            pca = PCA(n_components=3, random_state=42)
            reduced_embeddings = pca.fit_transform(embeddings)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Create DataFrame for plotting
        df = pd.DataFrame({
            'x': reduced_embeddings[:, 0],
            'y': reduced_embeddings[:, 1],
            'z': reduced_embeddings[:, 2],
            'cluster': labels.astype(str)
        })
        
        # Create interactive 3D plot
        fig = px.scatter_3d(df, x='x', y='y', z='z', 
                           color='cluster',
                           title=f'{title} - {method.upper()}',
                           color_discrete_sequence=px.colors.qualitative.Set1)
        
        fig.update_traces(marker=dict(size=4))
        fig.update_layout(height=700)
        
        return fig

    def plot_cluster_statistics(self, labels: np.ndarray = None,
                               title: str = 'Cluster Statistics') -> plt.Figure:
        """
        Plot statistics about clusters (size, distribution).
        
        Args:
            labels: Cluster labels (if None, use self.cluster_labels)
            title: Title for the plot
            
        Returns:
            matplotlib.figure.Figure: Plot figure
        """
        if labels is None:
            labels = self.cluster_labels
        
        if labels is None:
            raise ValueError("No cluster labels provided or stored")
        
        # Count cluster sizes
        unique, counts = np.unique(labels, return_counts=True)
        cluster_counts = dict(zip(unique, counts))
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot cluster size distribution
        ax1.bar(cluster_counts.keys(), cluster_counts.values())
        ax1.set_xlabel('Cluster ID')
        ax1.set_ylabel('Number of Samples')
        ax1.set_title('Cluster Size Distribution')
        ax1.grid(True, alpha=0.3)
        
        # Plot pie chart of cluster distribution
        ax2.pie(counts, labels=[f'Cluster {k}' for k in unique], autopct='%1.1f%%')
        ax2.set_title('Cluster Proportion')
        
        plt.suptitle(title)
        plt.tight_layout()
        
        return fig

    def find_optimal_clusters(self, embeddings: np.ndarray, 
                             cluster_range: Tuple[int, int] = (2, 20)) -> Tuple[int, Dict]:
        """
        Find optimal number of clusters using elbow method and silhouette analysis.
        
        Args:
            embeddings: High-dimensional embeddings
            cluster_range: Range of cluster numbers to test
            
        Returns:
            Tuple[int, Dict]: Optimal cluster count and analysis results
        """
        start, end = cluster_range
        results = {
            'n_clusters': [],
            'inertias': [],
            'silhouette_scores': []
        }
        
        # Standardize the embeddings
        scaler = StandardScaler()
        scaled_embeddings = scaler.fit_transform(embeddings)
        
        for n_clusters in range(start, end + 1):
            kmeans = KMeans(n_clusters=n_clusters, random_state=42)
            cluster_labels = kmeans.fit_predict(scaled_embeddings)
            
            # Calculate inertia (within-cluster sum of squares)
            inertia = kmeans.inertia_
            
            # Calculate silhouette score
            if n_clusters > 1:
                try:
                    silhouette = silhouette_score(scaled_embeddings, cluster_labels)
                except:
                    silhouette = 0.0
            else:
                silhouette = 0.0
            
            results['n_clusters'].append(n_clusters)
            results['inertias'].append(inertia)
            results['silhouette_scores'].append(silhouette)
        
        # Find optimal cluster number (highest silhouette score)
        optimal_idx = np.argmax(results['silhouette_scores'])
        optimal_clusters = results['n_clusters'][optimal_idx]
        
        return optimal_clusters, results

    def plot_optimal_cluster_analysis(self, embeddings: np.ndarray,
                                     cluster_range: Tuple[int, int] = (2, 20)) -> plt.Figure:
        """
        Plot optimal cluster analysis results.
        
        Args:
            embeddings: High-dimensional embeddings
            cluster_range: Range of cluster numbers to test
            
        Returns:
            matplotlib.figure.Figure: Plot figure
        """
        optimal_clusters, results = self.find_optimal_clusters(embeddings, cluster_range)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot elbow curve (inertia)
        ax1.plot(results['n_clusters'], results['inertias'], marker='o')
        ax1.set_xlabel('Number of Clusters')
        ax1.set_ylabel('Inertia')
        ax1.set_title('Elbow Method for Optimal Clusters')
        ax1.grid(True, alpha=0.3)
        
        # Plot silhouette scores
        ax2.plot(results['n_clusters'], results['silhouette_scores'], marker='o', color='orange')
        ax2.set_xlabel('Number of Clusters')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title(f'Silhouette Analysis\nOptimal Clusters: {optimal_clusters}')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig

    def get_cluster_representatives(self, embeddings: np.ndarray, labels: np.ndarray = None,
                                   n_representatives: int = 3) -> Dict[int, List[int]]:
        """
        Find representative samples for each cluster (closest to cluster center).
        
        Args:
            embeddings: High-dimensional embeddings
            labels: Cluster labels (if None, use self.cluster_labels)
            n_representatives: Number of representatives per cluster
            
        Returns:
            Dict mapping cluster IDs to list of representative sample indices
        """
        if labels is None:
            labels = self.cluster_labels
        
        if labels is None:
            raise ValueError("No cluster labels provided or stored")
        
        representatives = {}
        unique_labels = np.unique(labels)
        
        for cluster_id in unique_labels:
            if cluster_id == -1:  # Skip noise points from DBSCAN
                continue
                
            # Get indices for this cluster
            cluster_indices = np.where(labels == cluster_id)[0]
            cluster_embeddings = embeddings[cluster_indices]
            
            # Calculate centroid
            centroid = np.mean(cluster_embeddings, axis=0)
            
            # Calculate distances to centroid
            distances = np.linalg.norm(cluster_embeddings - centroid, axis=1)
            
            # Get indices of n closest points to centroid
            closest_indices = cluster_indices[np.argsort(distances)[:n_representatives]]
            representatives[cluster_id] = closest_indices.tolist()
        
        return representatives

    def visualize_cluster_audio_files(self, audio_paths: List[str], cluster_labels: np.ndarray,
                                     cluster_id: int, n_samples: int = 5) -> List[str]:
        """
        Get audio file paths for a specific cluster.
        
        Args:
            audio_paths: List of audio file paths corresponding to embeddings
            cluster_labels: Cluster labels for each audio file
            cluster_id: ID of cluster to visualize
            n_samples: Number of samples to return
            
        Returns:
            List of audio file paths for the cluster
        """
        cluster_indices = np.where(cluster_labels == cluster_id)[0]
        selected_indices = np.random.choice(cluster_indices, 
                                          size=min(n_samples, len(cluster_indices)), 
                                          replace=False)
        
        return [audio_paths[i] for i in selected_indices]

    def create_cluster_summary(self, embeddings: np.ndarray, labels: np.ndarray = None,
                              audio_paths: List[str] = None) -> Dict:
        """
        Create a comprehensive cluster summary.
        
        Args:
            embeddings: High-dimensional embeddings
            labels: Cluster labels (if None, use self.cluster_labels)
            audio_paths: List of audio file paths (optional)
            
        Returns:
            Dict with comprehensive cluster summary
        """
        if labels is None:
            labels = self.cluster_labels
        
        if labels is None:
            raise ValueError("No cluster labels provided or stored")
        
        summary = {}
        
        # General clustering metrics
        metrics = self.evaluate_clustering(embeddings, labels)
        summary['general_metrics'] = metrics
        
        # Per-cluster statistics
        summary['cluster_stats'] = {}
        unique_labels = np.unique(labels)
        
        for cluster_id in unique_labels:
            cluster_mask = labels == cluster_id
            cluster_embeddings = embeddings[cluster_mask]
            
            centroid = np.mean(cluster_embeddings, axis=0)
            std_dev = np.std(cluster_embeddings, axis=0)
            cluster_info = {
                'size': int(np.sum(cluster_mask)),
                'centroid': centroid.tolist(),
                'std_dev': std_dev.tolist(),
            }
            
            # If audio paths provided, add example paths
            if audio_paths is not None:
                cluster_audio_paths = [audio_paths[i] for i in np.where(cluster_mask)[0][:5]]
                cluster_info['example_audio_paths'] = cluster_audio_paths
            
            summary['cluster_stats'][int(cluster_id)] = cluster_info
        
        return summary

    def save_cluster_results(self, output_path: str, embeddings: np.ndarray, 
                            labels: np.ndarray = None, audio_paths: List[str] = None):
        """
        Save cluster results to a JSON file.
        
        Args:
            output_path: Path to save the results
            embeddings: High-dimensional embeddings
            labels: Cluster labels (if None, use self.cluster_labels)
            audio_paths: List of audio file paths (optional)
        """
        if labels is None:
            labels = self.cluster_labels
        
        if labels is None:
            raise ValueError("No cluster labels provided or stored")
        
        summary = self.create_cluster_summary(embeddings, labels, audio_paths)
        
        # Add embeddings info (convert numpy types to native Python for JSON)
        summary['embedding_shape'] = list(embeddings.shape)
        summary['cluster_labels'] = labels.tolist()
        
        # Convert any remaining numpy types in summary for JSON serialization
        def convert_numpy_types(obj):
            if isinstance(obj, dict):
                return {convert_numpy_types(k): convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [convert_numpy_types(item) for item in obj]
            elif hasattr(obj, 'item'):  # numpy scalar
                return obj.item()
            return obj
        
        summary = convert_numpy_types(summary)
        
        # Save to JSON
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"Cluster results saved to {output_path}")


def plot_species_detection_dashboard(embeddings: np.ndarray, labels: np.ndarray, 
                                   audio_paths: List[str] = None) -> go.Figure:
    """
    Create an interactive dashboard for species detection visualization.
    
    Args:
        embeddings: High-dimensional embeddings
        labels: Cluster labels
        audio_paths: List of audio file paths (optional)
        
    Returns:
        plotly.graph_objects.Figure: Interactive dashboard
    """
    # Apply UMAP for visualization
    reducer = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.1, random_state=42)
    umap_embeddings = reducer.fit_transform(embeddings)
    
    # Create DataFrame
    df = pd.DataFrame({
        'x': umap_embeddings[:, 0],
        'y': umap_embeddings[:, 1],
        'z': umap_embeddings[:, 2],
        'cluster': labels.astype(int),  # Use int for numeric color mapping
        'cluster_size': [int(np.sum(labels == i)) for i in labels],
        'audio_path': [audio_paths[i] if audio_paths else f"Sample_{i}" for i in range(len(labels))]
    })
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('3D Cluster Visualization', 'Cluster Distribution', 
                       'Cluster Sizes', 'Feature Distribution'),
        specs=[[{"type": "scatter3d"}, {"type": "bar"}],
               [{"type": "scatter"}, {"type": "violin"}]]
    )
    
    # 3D scatter plot
    fig.add_trace(
        go.Scatter3d(
            x=df['x'], y=df['y'], z=df['z'],
            mode='markers',
            marker=dict(
                size=4,
                color=df['cluster'],
                colorscale='Viridis',
                showscale=True
            ),
            text=df['audio_path'],
            name='Embeddings'
        ),
        row=1, col=1
    )
    
    # Cluster distribution bar chart
    cluster_counts = df['cluster'].value_counts()
    fig.add_trace(
        go.Bar(x=cluster_counts.index, y=cluster_counts.values, name='Cluster Sizes'),
        row=1, col=2
    )
    
    # Scatter plot of first two UMAP dimensions
    fig.add_trace(
        go.Scatter(
            x=df['x'], y=df['y'],
            mode='markers',
            marker=dict(color=df['cluster'], colorscale='Viridis'),
            name='2D View'
        ),
        row=2, col=1
    )
    
    # Violin plot of cluster sizes
    fig.add_trace(
        go.Violin(y=df['cluster_size'], name='Cluster Size Distribution'),
        row=2, col=2
    )
    
    fig.update_layout(height=800, showlegend=False, title_text="Species Detection Dashboard")
    
    return fig


if __name__ == "__main__":
    # Example usage
    print("Clustering Visualizer initialized.")
    print("To use this visualizer, provide actual embeddings extracted from your model to perform clustering analysis.")