"""Tests for visualization/clustering_visualizer.py - Clustering analysis and visualization."""
import pytest
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from visualization.clustering_visualizer import (
    ClusteringVisualizer,
    plot_species_detection_dashboard,
)


# ─── ClusteringVisualizer Tests ────────────────────────────────────────────

class TestClusteringVisualizer:
    """Tests for clustering and visualization."""

    def test_init(self):
        viz = ClusteringVisualizer()
        assert viz.cluster_labels is None
        assert viz.cluster_centers is None
        assert viz.embedding_data is None
        assert viz.audio_paths is None

    # --- perform_clustering ---

    def test_perform_clustering_kmeans(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=5)
        assert len(labels) == len(dummy_embeddings)
        assert set(np.unique(labels)).issubset(set(range(5)))

    def test_perform_clustering_dbscan(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(
            dummy_embeddings, method='dbscan', eps=0.5, min_samples=5
        )
        assert len(labels) == len(dummy_embeddings)

    def test_perform_clustering_hierarchical(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(
            dummy_embeddings, method='hierarchical', n_clusters=3
        )
        assert len(labels) == len(dummy_embeddings)

    def test_perform_clustering_unknown_method_raises(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        with pytest.raises(ValueError, match="Unknown clustering method"):
            viz.perform_clustering(dummy_embeddings, method='unknown')

    def test_perform_clustering_stores_labels(self, dummy_embeddings):
        """Should store cluster_labels as instance attribute."""
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        assert np.array_equal(viz.cluster_labels, labels)

    def test_perform_clustering_stores_centers_kmeans(self, dummy_embeddings):
        """KMeans should store cluster centers."""
        viz = ClusteringVisualizer()
        viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=5)
        assert viz.cluster_centers is not None
        assert viz.cluster_centers.shape == (5, 128)

    def test_perform_clustering_no_centers_dbscan(self, dummy_embeddings):
        """DBSCAN may or may not have cluster_centers_."""
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(
            dummy_embeddings, method='dbscan', eps=0.5, min_samples=5
        )
        assert len(labels) == len(dummy_embeddings)

    # --- evaluate_clustering ---

    def test_evaluate_clustering_basic(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        metrics = viz.evaluate_clustering(dummy_embeddings, labels)

        assert 'silhouette_score' in metrics
        assert 'n_clusters' in metrics
        assert 'n_noise' in metrics
        assert isinstance(metrics['silhouette_score'], float)

    def test_evaluate_clustering_single_cluster(self):
        """Single cluster should return 0 silhouette."""
        viz = ClusteringVisualizer()
        labels = np.zeros(100)
        metrics = viz.evaluate_clustering(np.random.randn(100, 10), labels)
        assert metrics['silhouette_score'] == 0.0
        assert metrics['n_clusters'] == 1

    def test_evaluate_clustering_with_dbscan_noise(self):
        """DBSCAN noise points (-1) should be handled."""
        viz = ClusteringVisualizer()
        labels = np.array([0, 0, 0, 1, 1, -1, -1, 2, 2, 2])
        embeddings = np.random.randn(10, 5)
        metrics = viz.evaluate_clustering(embeddings, labels)
        assert metrics['n_noise'] == 2

    def test_evaluate_clustering_cluster_sizes(self, dummy_embeddings):
        """Should include cluster size distribution."""
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        metrics = viz.evaluate_clustering(dummy_embeddings, labels)
        # cluster_sizes is a Counter
        total = sum(metrics['cluster_sizes'].values())
        assert total == len(dummy_embeddings)

    # --- visualize_clusters_2d ---

    def test_visualize_clusters_2d_umap(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        fig = viz.visualize_clusters_2d(dummy_embeddings, labels, method='umap')
        assert fig is not None

    def test_visualize_clusters_2d_pca(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        fig = viz.visualize_clusters_2d(dummy_embeddings, labels, method='pca')
        assert fig is not None

    def test_visualize_clusters_2d_default_labels(self, dummy_embeddings):
        """Should use stored cluster_labels when labels=None."""
        viz = ClusteringVisualizer()
        viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        # Don't pass labels explicitly
        fig = viz.visualize_clusters_2d(dummy_embeddings, method='pca')
        assert fig is not None

    def test_visualize_clusters_2d_unknown_method_raises(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        with pytest.raises(ValueError, match="Unknown method"):
            viz.visualize_clusters_2d(
                dummy_embeddings,
                labels=np.zeros(len(dummy_embeddings)),
                method='unknown'
            )

    # --- interactive_cluster_plot ---

    def test_interactive_cluster_plot(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        fig = viz.interactive_cluster_plot(dummy_embeddings, labels, method='pca')
        assert fig is not None

    def test_interactive_cluster_plot_umap(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        fig = viz.interactive_cluster_plot(dummy_embeddings, labels, method='umap')
        assert fig is not None

    # --- plot_cluster_statistics ---

    def test_plot_cluster_statistics(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        fig = viz.plot_cluster_statistics(labels)
        assert fig is not None

    def test_plot_cluster_statistics_no_labels_raises(self):
        viz = ClusteringVisualizer()
        with pytest.raises(ValueError, match="No cluster labels"):
            viz.plot_cluster_statistics()

    def test_plot_cluster_statistics_default_labels(self, dummy_embeddings):
        """Should use stored labels when none provided."""
        viz = ClusteringVisualizer()
        viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        fig = viz.plot_cluster_statistics()  # No labels arg
        assert fig is not None

    # --- find_optimal_clusters ---

    def test_find_optimal_clusters(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        optimal, results = viz.find_optimal_clusters(
            dummy_embeddings, cluster_range=(2, 5)
        )
        assert isinstance(optimal, int)
        assert 2 <= optimal <= 5

    def test_find_optimal_clusters_results_structure(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        optimal, results = viz.find_optimal_clusters(
            dummy_embeddings, cluster_range=(2, 4)
        )
        assert 'n_clusters' in results
        assert 'inertias' in results
        assert 'silhouette_scores' in results
        assert len(results['n_clusters']) == 3  # 2, 3, 4

    def test_find_optimal_clusters_inertias_decreasing(self, dummy_embeddings):
        """Inertia should generally decrease with more clusters."""
        viz = ClusteringVisualizer()
        _, results = viz.find_optimal_clusters(
            dummy_embeddings, cluster_range=(2, 6)
        )
        inertias = results['inertias']
        # Inertia should be non-increasing (each additional cluster can only help or stay same)
        for i in range(len(inertias) - 1):
            assert inertias[i] >= inertias[i + 1], \
                f"Inertia increased from {inertias[i]} to {inertias[i+1]}"

    # --- plot_optimal_cluster_analysis ---

    def test_plot_optimal_cluster_analysis(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        fig = viz.plot_optimal_cluster_analysis(
            dummy_embeddings, cluster_range=(2, 5)
        )
        assert fig is not None

    # --- get_cluster_representatives ---

    def test_get_cluster_representatives(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        reps = viz.get_cluster_representatives(dummy_embeddings, labels, n_representatives=2)

        assert isinstance(reps, dict)
        # Should have one entry per cluster (excluding noise)
        for cluster_id in reps:
            assert cluster_id != -1  # No noise
            assert len(reps[cluster_id]) == 2
            # Representatives should be valid indices
            for idx in reps[cluster_id]:
                assert 0 <= idx < len(dummy_embeddings)

    def test_get_cluster_representatives_default_labels(self, dummy_embeddings):
        """Should use stored labels."""
        viz = ClusteringVisualizer()
        viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        reps = viz.get_cluster_representatives(dummy_embeddings, n_representatives=1)
        assert len(reps) > 0

    def test_get_cluster_representatives_no_labels_raises(self):
        viz = ClusteringVisualizer()
        with pytest.raises(ValueError, match="No cluster labels"):
            viz.get_cluster_representatives(np.random.randn(10, 5))

    def test_get_cluster_representatives_skips_noise(self, dummy_embeddings):
        """DBSCAN noise points should be skipped."""
        viz = ClusteringVisualizer()
        # Create labels with noise (-1)
        labels = np.array([0, 0, 1, 1, -1, -1, 2, 2, 2])
        embeddings = np.random.randn(9, 5)
        reps = viz.get_cluster_representatives(embeddings, labels, n_representatives=1)
        assert -1 not in reps

    # --- visualize_cluster_audio_files ---

    def test_visualize_cluster_audio_files(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = np.array([0, 0, 1, 1, 2, 2, 2])
        audio_paths = [f"/path/to/audio_{i}.wav" for i in range(7)]

        paths = viz.visualize_cluster_audio_files(audio_paths, labels, cluster_id=1, n_samples=2)
        assert len(paths) == 2
        # Should return files from cluster 1
        for p in paths:
            assert p in audio_paths

    def test_visualize_cluster_audio_files_more_than_available(self):
        """Should not crash when n_samples > available."""
        viz = ClusteringVisualizer()
        labels = np.array([0, 0, 1])
        audio_paths = [f"/path/to/{i}.wav" for i in range(3)]

        # Request 5 samples from cluster 1 which has only 1
        paths = viz.visualize_cluster_audio_files(audio_paths, labels, cluster_id=1, n_samples=5)
        assert len(paths) == 1

    # --- create_cluster_summary ---

    def test_create_cluster_summary(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        summary = viz.create_cluster_summary(dummy_embeddings, labels)

        assert 'general_metrics' in summary
        assert 'cluster_stats' in summary

    def test_create_cluster_summary_with_audio_paths(self, dummy_embeddings):
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        audio_paths = [f"/path/{i}.wav" for i in range(len(dummy_embeddings))]
        summary = viz.create_cluster_summary(dummy_embeddings, labels, audio_paths)

        # Check that example_audio_paths is present in cluster stats
        for cluster_id, stats in summary['cluster_stats'].items():
            assert 'size' in stats
            assert 'centroid' in stats
            assert 'example_audio_paths' in stats

    def test_create_cluster_summary_no_labels_raises(self):
        viz = ClusteringVisualizer()
        with pytest.raises(ValueError, match="No cluster labels"):
            viz.create_cluster_summary(np.random.randn(10, 5))

    # --- save_cluster_results ---

    def test_save_cluster_results(self, dummy_embeddings, tmp_path):
        import json
        viz = ClusteringVisualizer()
        labels = viz.perform_clustering(dummy_embeddings, method='kmeans', n_clusters=3)
        output_path = str(tmp_path / "cluster_results.json")

        viz.save_cluster_results(output_path, dummy_embeddings, labels)

        assert Path(output_path).exists()
        with open(output_path) as f:
            data = json.load(f)
        assert 'embedding_shape' in data
        assert 'cluster_labels' in data

    # --- plot_species_detection_dashboard ---

    def test_plot_species_detection_dashboard(self, dummy_embeddings):
        labels = np.random.randint(0, 3, size=len(dummy_embeddings))
        fig = plot_species_detection_dashboard(dummy_embeddings, labels)
        assert fig is not None

    def test_plot_species_detection_dashboard_with_paths(self, dummy_embeddings):
        labels = np.random.randint(0, 3, size=len(dummy_embeddings))
        audio_paths = [f"/path/{i}.wav" for i in range(len(dummy_embeddings))]
        fig = plot_species_detection_dashboard(dummy_embeddings, labels, audio_paths)
        assert fig is not None


# ─── Edge Cases ────────────────────────────────────────────────────────────

class TestClusteringVisualizerEdgeCases:
    """Edge cases for clustering visualization."""

    def test_perform_clustering_single_cluster(self):
        """Should handle n_clusters=1 gracefully."""
        viz = ClusteringVisualizer()
        embeddings = np.random.randn(20, 10)
        labels = viz.perform_clustering(embeddings, method='kmeans', n_clusters=1)
        assert len(labels) == 20
        assert len(np.unique(labels)) == 1

    def test_evaluate_single_cluster_returns_zero(self):
        """Single cluster should give silhouette=0."""
        viz = ClusteringVisualizer()
        embeddings = np.random.randn(50, 10)
        labels = np.zeros(50)
        metrics = viz.evaluate_clustering(embeddings, labels)
        assert metrics['silhouette_score'] == 0.0

    def test_small_dataset(self):
        """Should handle very small datasets."""
        viz = ClusteringVisualizer()
        embeddings = np.random.randn(5, 3)
        labels = viz.perform_clustering(embeddings, method='kmeans', n_clusters=2)
        assert len(labels) == 5

    def test_high_dimensional_embeddings(self):
        """Should handle high-dimensional embeddings."""
        viz = ClusteringVisualizer()
        embeddings = np.random.randn(50, 512)
        labels = viz.perform_clustering(embeddings, method='kmeans', n_clusters=3)
        assert len(labels) == 50

    def test_case_insensitive_methods(self):
        """Methods should be case-insensitive."""
        viz = ClusteringVisualizer()
        embeddings = np.random.randn(20, 10)

        for method in ['KMeans', 'KMEANS', 'kmeans']:
            labels = viz.perform_clustering(embeddings, method=method, n_clusters=3)
            assert len(labels) == 20
