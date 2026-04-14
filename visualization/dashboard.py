"""Interactive dashboard for TinyFrog training visualization using Streamlit."""
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import torch
import sys
import os
import traceback
import asyncio

# Add the parent directory to the path to import TinyFrog modules
sys.path.append(str(Path(__file__).parent.parent.parent))

from .tensorboard_parser import TensorBoardParser
from .embedding_visualizer import EmbeddingVisualizer
from .spectrogram_visualizer import SpectrogramVisualizer
from .model_analyzer import ModelAnalyzer, add_model_analysis_to_dashboard
from .clustering_visualizer import ClusteringVisualizer, plot_species_detection_dashboard
from ..models.simclr_model import TinySimCLR


def fix_asyncio_policy():
    """
    Fix the asyncio policy issue that occurs with Streamlit and torch.
    On some systems, especially Windows or when using certain PyTorch versions,
    there can be issues with the asyncio event loop policy.
    """
    try:
        # Try to get the current event loop
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # If there's no running loop, we're good to proceed
        pass

    # On Windows and some other systems, we might need to set the event loop policy
    if sys.platform.startswith("win") and hasattr(asyncio, 'WindowsProactorEventLoopPolicy'):
        if not isinstance(asyncio.get_event_loop_policy(), asyncio.WindowsProactorEventLoopPolicy):
            asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    elif sys.platform.startswith("linux"):
        # Fix for Linux systems if needed
        try:
            import uvloop
            uvloop.install()
        except ImportError:
            pass


def main():
    # Fix asyncio policy before any Streamlit operations
    fix_asyncio_policy()

    # Initialize session state variables if they don't exist
    if 'embeddings' not in st.session_state:
        st.session_state.embeddings = None
    if 'embedding_labels' not in st.session_state:
        st.session_state.embedding_labels = None
    if 'embedding_stats' not in st.session_state:
        st.session_state.embedding_stats = None
    if 'cluster_labels' not in st.session_state:
        st.session_state.cluster_labels = None
    if 'clustering_metrics' not in st.session_state:
        st.session_state.clustering_metrics = None
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
    if 'parser' not in st.session_state:
        st.session_state.parser = None
    if 'visualizer' not in st.session_state:
        st.session_state.visualizer = None
    if 'clustering_embeddings' not in st.session_state:
        st.session_state.clustering_embeddings = None
    if 'clustering_labels' not in st.session_state:
        st.session_state.clustering_labels = None

    st.set_page_config(
        page_title="TinyFrog Training Dashboard",
        page_icon="🐸",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("🐸 TinyFrog: Amphibian Detection Training Dashboard")
    st.markdown(
        """
        Visualize training metrics, embeddings, and audio spectrograms for TinyFrog model.
        This dashboard provides insights into the self-supervised learning process.
        """
    )

    # Sidebar configuration
    st.sidebar.header("Configuration")

    # TensorBoard log directory selection
    log_dir = st.sidebar.text_input("TensorBoard Log Directory", "tinyfrog_runs")

    # Model path selection
    model_path = st.sidebar.text_input("Model Path", "tinyfrog/models/simclr_backbone.pth")

    # Data directory for audio samples
    data_dir = st.sidebar.text_input("Audio Data Directory", "tinyfrog/data/chunks_train")

    # Main tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Training Metrics", "🎯 Embeddings", "🎵 Audio Analysis", "🔬 Model Analysis", "🧬 Species Clustering"])

    with tab1:
        st.header("Training Metrics")

        # Initialize metrics loading state
        if 'metrics_loading_in_progress' not in st.session_state:
            st.session_state.metrics_loading_in_progress = False

        # Check if metrics have been loaded
        metrics_loaded = st.session_state.parser is not None

        if metrics_loaded:
            # Show metrics results and controls
            parser = st.session_state.parser

            st.success("Training metrics loaded and available")

            # Display training summary
            try:
                summary = parser.get_training_summary()
                st.subheader("Training Summary")

                col1, col2, col3, col4 = st.columns(4)
                for i, (metric, stats) in enumerate(summary.items()):
                    if i % 4 == 0:
                        cols = st.columns(4)

                    with cols[i % 4]:
                        st.metric(
                            label=metric,
                            value=f"{stats['final_value']:.4f}",
                            delta=f"{stats['convergence_trend']}"
                        )

                # Plot metrics
                fig = parser.plot_training_metrics()
                if fig:
                    st.pyplot(fig)
                    plt.close()  # Close to prevent memory issues

                # Plot loss curves specifically
                loss_fig = parser.plot_loss_curve()
                if loss_fig:
                    st.pyplot(loss_fig)
                    plt.close()

                # Show raw data table
                st.subheader("Raw Metrics Data")
                all_scalars = parser.get_all_scalars()
                metric_names = list(all_scalars.keys())
                selected_metric = st.selectbox("Select Metric to View Raw Data", metric_names)

                if selected_metric in all_scalars:
                    df = all_scalars[selected_metric]
                    st.dataframe(df)

            except Exception as e:
                st.error(f"Error displaying training metrics: {str(e)}")

            # Option to reload metrics
            if st.button("Reload Training Metrics"):
                st.session_state.parser = None
                st.rerun()

        elif st.session_state.metrics_loading_in_progress:
            # Show progress if metrics loading is in progress
            st.info("Loading training metrics... Please wait.")
        else:
            # Option to start loading metrics
            if st.button("Load Training Metrics"):
                st.session_state.metrics_loading_in_progress = True
                st.rerun()

        # Handle the actual metrics loading separately
        if st.session_state.metrics_loading_in_progress and not metrics_loaded:
            try:
                parser = TensorBoardParser(log_dir)
                parser.parse_logs()

                # Store parser in session state
                st.session_state.parser = parser

                # Reset loading flag
                st.session_state.metrics_loading_in_progress = False

                # Show completion message and force rerun to update UI
                st.success("Training metrics loaded successfully!")

                # Rerun to update the UI to show results
                st.rerun()

            except Exception as e:
                st.session_state.metrics_loading_in_progress = False
                st.error(f"Error loading training metrics: {str(e)}")

        # Show status if parser is loaded in session state
        if st.session_state.parser is not None:
            st.success("Training metrics parser loaded and data available")

    with tab2:
        st.header("Embedding Visualization")

        # Initialize state for embedding extraction tracking
        if 'embedding_extraction_in_progress' not in st.session_state:
            st.session_state.embedding_extraction_in_progress = False

        # Check if embeddings have been extracted
        embeddings_extracted = st.session_state.embeddings is not None

        if embeddings_extracted:
            # Show embedding results and controls
            embeddings = st.session_state.embeddings
            labels = st.session_state.embedding_labels
            # Ensure visualizer is initialized if it's None
            if st.session_state.visualizer is None:
                st.session_state.visualizer = EmbeddingVisualizer()
            visualizer = st.session_state.visualizer

            st.success(f"Embeddings loaded: {len(embeddings)} items in memory")

            # Add embedding visualization controls
            st.subheader("Embedding Visualization Controls")
            reduction_method = st.selectbox(
                "Select dimensionality reduction method",
                ["umap", "tsne", "pca"],
                index=0
            )

            # Create visualizations
            if st.button("Generate 2D Visualization"):
                st.subheader(f"2D Embedding Visualization - {reduction_method.upper()}")
                if visualizer is not None:
                    fig_2d = visualizer.visualize_embeddings_2d(
                        embeddings,
                        labels if len(np.unique(labels)) > 1 else None,
                        method=reduction_method
                    )
                    st.pyplot(fig_2d)
                    plt.close()
                else:
                    st.error("Visualizer not initialized. Cannot generate 2D visualization.")

            if st.button("Generate Interactive 3D Visualization"):
                st.subheader(f"3D Embedding Visualization - {reduction_method.upper()}")
                if visualizer is not None:
                    fig_3d = visualizer.interactive_embedding_plot(
                        embeddings,
                        labels if len(np.unique(labels)) > 1 else None,
                        method=reduction_method
                    )
                    st.plotly_chart(fig_3d, use_container_width=True)
                else:
                    st.error("Visualizer not initialized. Please reload the application or ensure dependencies are installed.")

            if st.button("Compare All Methods"):
                st.subheader("Comparison of Dimensionality Reduction Methods")
                if visualizer is not None:
                    fig_compare = visualizer.compare_reduction_methods(
                        embeddings,
                        labels if len(np.unique(labels)) > 1 else None
                    )
                    st.pyplot(fig_compare)
                    plt.close()
                else:
                    st.error("Visualizer not initialized. Cannot generate comparison plot.")

            # Show embedding statistics
            st.subheader("Embedding Statistics")
            if st.session_state.embedding_stats is None and visualizer is not None:
                stats = visualizer.get_embedding_statistics(embeddings)
                st.session_state.embedding_stats = stats
            elif st.session_state.embedding_stats is None and visualizer is None:
                # Create a basic visualizer to get stats even if model wasn't loaded
                temp_visualizer = EmbeddingVisualizer()
                stats = temp_visualizer.get_embedding_statistics(embeddings)
                st.session_state.embedding_stats = stats
            if st.session_state.embedding_stats:
                # Convert numpy types to native Python types for DataFrame compatibility
                converted_stats = {}
                for key, value in st.session_state.embedding_stats.items():
                    if hasattr(value, 'item'):  # Check if it's a numpy scalar
                        try:
                            converted_stats[key] = value.item()
                        except ValueError:
                            # If it's an array with more than 1 element, convert to list
                            converted_stats[key] = value.tolist()
                    elif isinstance(value, np.ndarray):  # Handle numpy arrays
                        if value.size == 1:
                            converted_stats[key] = value.item()
                        else:
                            converted_stats[key] = value.tolist()
                    elif isinstance(value, (list, tuple)):  # Handle lists/tuples that may contain numpy types
                        converted_stats[key] = [v.item() if hasattr(v, 'item') else v for v in value]
                    else:
                        converted_stats[key] = value

                # Create DataFrame ensuring all values are properly formatted
                index = list(converted_stats.keys())
                values = []
                for value in converted_stats.values():
                    # Convert any remaining numpy types and complex objects to strings
                    if np.isscalar(value):
                        values.append(value)
                    elif isinstance(value, (list, tuple, np.ndarray)):
                        # Convert arrays to string representation to display them
                        values.append(str(value))
                    else:
                        values.append(str(value))

                stats_df = pd.DataFrame({'Value': values}, index=index)

                # Round only numeric values
                numeric_cols = stats_df.select_dtypes(include=[np.number]).columns
                stats_df[numeric_cols] = stats_df[numeric_cols].round(4)
                st.dataframe(stats_df)

            # Option to clear embeddings
            if st.button("Clear Embeddings from Memory", key="clear_embeddings_main"):
                st.session_state.embeddings = None
                st.session_state.embedding_labels = None
                st.session_state.embedding_stats = None
                # Don't clear the visualizer since it's needed for plotting
                st.session_state.model_loaded = False
                st.success("Embeddings cleared from memory")
                st.rerun()

        elif st.session_state.embedding_extraction_in_progress:
            # Show progress if extraction is in progress
            st.info("Embedding extraction in progress... Please wait.")
        else:
            # Option to start embedding extraction
            if st.button("Load Embeddings"):
                st.session_state.embedding_extraction_in_progress = True
                st.rerun()

        # Handle the actual embedding extraction separately
        if st.session_state.embedding_extraction_in_progress and not embeddings_extracted:
            try:
                from .embedding_extractor import EmbeddingExtractor

                visualizer = EmbeddingVisualizer()

                # Load model if path exists, but ensure visualizer is always available for plotting methods
                st.session_state.visualizer = visualizer
                if Path(model_path).exists():
                    visualizer.load_model(model_path)
                    st.session_state.model_loaded = True
                    st.success(f"Model loaded from {model_path}")

                    # Check if data directory exists
                    if Path(data_dir).exists():
                        st.info(f"Using data from {data_dir} for embedding extraction")

                        # Create embedding extractor and extract embeddings
                        extractor = EmbeddingExtractor(model_path)

                        # Use columns for progress indicators
                        col1, col2 = st.columns(2)
                        with col1:
                            progress_bar = st.progress(0)
                        with col2:
                            status_text = st.empty()

                        status_text.text("Extracting embeddings...")

                        # Define progress callback function
                        def update_progress(current, total):
                            progress = min(current / total, 1.0)
                            progress_bar.progress(progress)
                            status_text.text(f"Processing batch {current}/{total}...")

                        # Extract embeddings with progress tracking
                        embeddings, labels = extractor.extract_embeddings_from_directory(
                            data_dir,
                            max_samples=500,  # Limit for dashboard performance
                            batch_size=16,
                            progress_callback=update_progress,
                            use_on_the_fly=True,  # Use on-the-fly chunking for long audio files
                            chunk_len=4.0,  # 4-second chunks for processing
                            overlap=0.0  # No overlap for visualization
                        )

                        if len(embeddings) > 0:
                            st.success(f"Successfully extracted {len(embeddings)} embeddings")

                            # Store embeddings in session state
                            st.session_state.embeddings = embeddings
                            st.session_state.embedding_labels = labels

                            # Reset extraction flag
                            st.session_state.embedding_extraction_in_progress = False

                            # Show completion message and force rerun to update UI
                            st.success("Embedding extraction completed!")

                            # Rerun to update the UI to show results
                            st.rerun()

                        else:
                            st.session_state.embedding_extraction_in_progress = False
                            st.error("No embeddings were extracted. Please check your data directory and file formats.")

                    else:
                        st.session_state.embedding_extraction_in_progress = False
                        st.error(f"Data directory {data_dir} not found. Please provide a valid data directory to extract embeddings.")
                else:
                    st.session_state.embedding_extraction_in_progress = False
                    st.error(f"Model not found at {model_path}. Please provide a valid model path to continue.")

            except Exception as e:
                st.session_state.embedding_extraction_in_progress = False
                st.error(f"Error in embedding visualization: {str(e)}")
                import traceback
                st.error(f"Traceback: {traceback.format_exc()}")

        # Show status if embeddings already exist in session state
        if st.session_state.embeddings is not None:
            st.success(f"Embeddings loaded: {len(st.session_state.embeddings)} items in memory")
            if st.button("Clear Embeddings from Memory", key="clear_embeddings_status"):
                st.session_state.embeddings = None
                st.session_state.embedding_labels = None
                st.session_state.embedding_stats = None
                st.success("Embeddings cleared from memory")

    with tab3:
        st.header("Audio Spectrogram Analysis")

        try:
            spectrogram_vis = SpectrogramVisualizer()

            # Get audio files from directory
            audio_files = []
            if Path(data_dir).exists():
                audio_extensions = ['.wav', '.mp3', '.flac', '.m4a', '.aac', '.ogg', '.wma']
                for ext in audio_extensions:
                    audio_files.extend(Path(data_dir).glob(f"*{ext}"))
                    audio_files.extend(Path(data_dir).glob(f"*{ext.upper()}"))

            if audio_files:
                st.subheader("Select Audio File for Analysis")
                selected_file = st.selectbox("Audio Files", [str(f) for f in audio_files[:20]])  # Limit to 20 files

                if selected_file:
                    waveform, sr = spectrogram_vis.load_audio(selected_file)

                    st.write(f"**Audio Info:** Duration: {waveform.shape[1]/sr:.2f}s, Sample Rate: {sr}Hz")

                    # Show waveform
                    waveform_fig = spectrogram_vis.plot_audio_waveform(waveform, sr)
                    st.pyplot(waveform_fig)
                    plt.close()

                    # Show spectrogram
                    spec, time_ax, freq_ax = spectrogram_vis.create_spectrogram(waveform, sr)
                    spec_fig = spectrogram_vis.plot_spectrogram_mpl(spec, time_ax, freq_ax)
                    st.pyplot(spec_fig)
                    plt.close()

                    # Show interactive plot
                    if st.button("Generate Interactive Spectrogram"):
                        plotly_fig = spectrogram_vis.interactive_spectrogram_plotly(spec, time_ax, freq_ax)
                        st.plotly_chart(plotly_fig, use_container_width=True)

                    # Show audio analysis dashboard
                    if st.button("Generate Audio Analysis Dashboard"):
                        dashboard_fig = spectrogram_vis.create_audio_analysis_dashboard(selected_file)
                        st.plotly_chart(dashboard_fig, use_container_width=True)

            else:
                st.error(f"No audio files found in the specified directory {data_dir}. Please provide a valid directory with audio files (.wav, .mp3, .flac, etc.). The spectrogram analysis requires actual audio data to proceed.")

        except Exception as e:
            st.error(f"Error in audio analysis: {str(e)}")

    with tab4:
        st.header("Model Analysis")

        # Integrate the enhanced model analysis
        add_model_analysis_to_dashboard()

    with tab5:
        st.header("Species Clustering Analysis")

        # Initialize clustering visualizer in session state if not already done
        if 'clustering_visualizer' not in st.session_state:
            st.session_state.clustering_visualizer = ClusteringVisualizer()

        # Initialize clustering state to track if we're in the middle of clustering
        if 'performing_clustering' not in st.session_state:
            st.session_state.performing_clustering = False

        # Check if clustering has been performed
        clustering_performed = st.session_state.cluster_labels is not None

        if clustering_performed:
            # Show clustering results and options to re-run
            st.success(f"Clustering completed with {len(np.unique(st.session_state.cluster_labels))} clusters")

            # Show clustering controls and results
            embeddings = st.session_state.embeddings
            cluster_labels = st.session_state.cluster_labels
            cv = st.session_state.clustering_visualizer

            # Clustering Quality Metrics
            if st.session_state.clustering_metrics is not None:
                st.subheader("Clustering Quality Metrics")
                clustering_metrics = st.session_state.clustering_metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Silhouette Score", f"{clustering_metrics['silhouette_score']:.3f}")
                with col2:
                    st.metric("Number of Clusters", clustering_metrics['n_clusters'])
                with col3:
                    st.metric("Noise Points", clustering_metrics['n_noise'])

            # Controls for visualization
            st.subheader("Cluster Visualization Controls")
            reduction_method = st.selectbox(
                "Select dimensionality reduction for visualization",
                ["umap", "tsne", "pca"],
                index=0,
                key="clustering_reduction"
            )

            col1, col2 = st.columns(2)
            with col1:
                if st.button("Generate Cluster Visualization", key="cluster_viz"):
                    if embeddings is not None and cluster_labels is not None:
                        cluster_fig = cv.visualize_clusters_2d(
                            embeddings,
                            cluster_labels,
                            method=reduction_method
                        )
                        st.pyplot(cluster_fig)
                        plt.close()
            with col2:
                if st.button("Generate Interactive Cluster Plot", key="interactive_cluster"):
                    if embeddings is not None and cluster_labels is not None:
                        interactive_fig = cv.interactive_cluster_plot(
                            embeddings,
                            cluster_labels,
                            method=reduction_method
                        )
                        st.plotly_chart(interactive_fig, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                if st.button("Show Cluster Statistics", key="show_cluster_stats"):
                    if cluster_labels is not None:
                        stats_fig = cv.plot_cluster_statistics(cluster_labels)
                        st.pyplot(stats_fig)
                        plt.close()
            with col2:
                if st.button("Analyze Optimal Number of Clusters", key="analyze_optimal"):
                    if embeddings is not None:
                        with st.spinner("Analyzing optimal clusters..."):
                            optimal_fig = cv.plot_optimal_cluster_analysis(embeddings)
                            st.pyplot(optimal_fig)
                            plt.close()

            if st.button("Generate Clustering Summary", key="generate_clustering_summary"):
                if embeddings is not None and cluster_labels is not None:
                    summary = cv.create_cluster_summary(embeddings, cluster_labels)
                    st.subheader("Clustering Summary")
                    st.json(summary)

            # Option to reset clustering and start over
            if st.button("Reset Clustering Results", key="reset_clustering"):
                st.session_state.cluster_labels = None
                st.session_state.clustering_metrics = None
                st.rerun()

        elif st.session_state.performing_clustering:
            # Show progress if clustering is in progress
            st.info("Clustering in progress... Please wait.")
            # We'll update the state elsewhere in the code when complete
        else:
            # Option to perform clustering analysis
            if st.button("Perform Clustering Analysis"):
                st.session_state.performing_clustering = True
                st.rerun()

        # Handle the actual clustering process separately
        if st.session_state.performing_clustering and not clustering_performed:
            try:
                from .embedding_extractor import EmbeddingExtractor

                # Check if embeddings have already been extracted for this clustering session
                if 'clustering_embeddings' in st.session_state and st.session_state.clustering_embeddings is not None:
                    # Use previously extracted embeddings for clustering
                    embeddings = st.session_state.clustering_embeddings
                    labels = st.session_state.clustering_labels if 'clustering_labels' in st.session_state else None
                    st.info(f"Using {len(embeddings)} pre-extracted embeddings for clustering analysis")
                else:
                    # Check if embeddings exist in session state (from previous embedding extraction)
                    if st.session_state.embeddings is not None and len(st.session_state.embeddings) > 0:
                        # Use embeddings from session state
                        embeddings = st.session_state.embeddings
                        labels = st.session_state.embedding_labels
                        st.info(f"Using {len(embeddings)} pre-extracted embeddings from session state for clustering analysis")
                    else:
                        # Extract embeddings from model and data
                        if not Path(model_path).exists():
                            st.error(f"Model not found at {model_path}. Please provide a valid model path.")
                            st.session_state.performing_clustering = False
                            st.stop()

                        if not Path(data_dir).exists():
                            st.error(f"Data directory {data_dir} not found. Please provide a valid data directory.")
                            st.session_state.performing_clustering = False
                            st.stop()

                        st.info(f"Extracting embeddings from {data_dir} for clustering analysis")
                        extractor = EmbeddingExtractor(model_path)

                        # Extract embeddings for clustering (limit for performance)
                        embeddings, labels = extractor.extract_embeddings_from_directory(
                            data_dir,
                            max_samples=1000,  # Limit for clustering performance
                            batch_size=16,
                            use_on_the_fly=True,  # Use on-the-fly chunking for long audio files
                            chunk_len=4.0,  # 4-second chunks for processing
                            overlap=0.0  # No overlap for visualization
                        )

                        if len(embeddings) == 0:
                            st.error("No embeddings could be extracted. Please check your model and data directory.")
                            st.session_state.performing_clustering = False
                            st.stop()

                    # Cache the embeddings for this clustering session to prevent re-extraction
                    st.session_state.clustering_embeddings = embeddings
                    st.session_state.clustering_labels = labels

                # Add controls for clustering parameters
                st.subheader("Clustering Parameters")
                col1, col2 = st.columns(2)
                with col1:
                    clustering_method = st.selectbox(
                        "Clustering Method",
                        ["kmeans", "dbscan", "hierarchical"],
                        index=0,
                        key="clustering_method_select"
                    )
                with col2:
                    if clustering_method == "kmeans":
                        n_clusters = st.slider("Number of Clusters", 2, 20, 8, key="n_clusters_slider")
                        clustering_kwargs = {"n_clusters": n_clusters}
                    elif clustering_method == "hierarchical":
                        n_clusters = st.slider("Number of Clusters", 2, 20, 8, key="hier_n_clusters_slider")
                        clustering_kwargs = {"n_clusters": n_clusters}
                    else:  # dbscan
                        eps = st.slider("Epsilon (eps)", 0.1, 5.0, 0.5, key="eps_slider")
                        min_samples = st.slider("Minimum Samples", 2, 20, 5, key="min_samples_slider")
                        clustering_kwargs = {"eps": eps, "min_samples": min_samples}

                # Perform clustering
                if st.button("Run Clustering", key="run_clustering"):
                    with st.spinner(f"Performing {clustering_method} clustering..."):
                        cv = st.session_state.clustering_visualizer
                        cluster_labels = cv.perform_clustering(
                            embeddings,
                            method=clustering_method,
                            **clustering_kwargs
                        )

                    # Store cluster labels in session state
                    st.session_state.embeddings = embeddings  # Ensure embeddings are stored
                    st.session_state.cluster_labels = cluster_labels

                    # Evaluate clustering
                    clustering_metrics = cv.evaluate_clustering(embeddings, cluster_labels)
                    # Store clustering metrics in session state
                    st.session_state.clustering_metrics = clustering_metrics

                    # Clear the cached clustering embeddings to free up memory after clustering is done
                    if 'clustering_embeddings' in st.session_state:
                        del st.session_state.clustering_embeddings
                    if 'clustering_labels' in st.session_state:
                        del st.session_state.clustering_labels

                    # Reset the performing_clustering flag
                    st.session_state.performing_clustering = False

                    # Show completion message and force rerun to update UI
                    st.success(f"Clustering completed with {len(np.unique(cluster_labels))} clusters")

                    # Rerun to update the UI to show results
                    st.rerun()

            except Exception as e:
                # Clear the cached clustering embeddings in case of error
                if 'clustering_embeddings' in st.session_state:
                    del st.session_state.clustering_embeddings
                if 'clustering_labels' in st.session_state:
                    del st.session_state.clustering_labels

                st.session_state.performing_clustering = False
                st.error(f"Error in clustering analysis: {str(e)}")
                import traceback
                st.error(f"Traceback: {traceback.format_exc()}")

        # Show status if clustering results exist in session state
        if st.session_state.cluster_labels is not None:
            unique_clusters = len(np.unique(st.session_state.cluster_labels))
            st.success(f"Clustering results available: {unique_clusters} clusters in memory")
        if st.session_state.clustering_metrics is not None:
            st.info(f"Silhouette Score: {st.session_state.clustering_metrics['silhouette_score']:.3f}")

    # Footer
    st.sidebar.markdown("---")
    st.sidebar.info("🐸 TinyFrog: TinyML Amphibian Detection Dashboard")
    st.sidebar.info("Visualizing self-supervised learning for bioacoustic analysis")


if __name__ == "__main__":
    main()