# TinyFrog Visualization Tools

This directory contains visualization tools for the TinyFrog bioacoustic analysis system. The tools provide insights into training metrics, embeddings, audio spectrograms, and clustering results for amphibian detection.

## Components

### 1. TensorBoard Parser
- Extracts training metrics from TensorBoard logs
- Provides visualization of loss curves, training time, and other metrics
- Supports both training and validation metrics

### 2. Embedding Visualizer
- Visualizes high-dimensional embeddings using UMAP, t-SNE, and PCA
- Provides interactive 3D visualization of embedding spaces
- Calculates embedding statistics and effective dimensionality

### 3. Spectrogram Visualizer
- Creates visualizations of audio spectrograms
- Supports waveform and spectrogram plotting
- Compares original and augmented audio samples
- Provides interactive audio analysis dashboards

### 4. Model Analyzer
- Analyzes model architecture and parameters
- Detects gradient flow issues (vanishing/exploding gradients)
- Provides parameter distribution analysis
- Calculates model complexity metrics

### 5. Clustering Visualizer
- Performs clustering on embeddings to identify potential species
- Supports K-Means, DBSCAN, and hierarchical clustering
- Provides cluster evaluation metrics (silhouette score)
- Visualizes cluster statistics and representatives

## Interactive Dashboard

The main visualization tool is an interactive Streamlit dashboard accessible through the main dashboard file. The dashboard has 5 main tabs:

1. **📈 Training Metrics**: Visualizes TensorBoard training logs
2. **🎯 Embeddings**: Shows embedding space visualization
3. **🎵 Audio Analysis**: Spectrogram and waveform analysis
4. **🔬 Model Analysis**: Model architecture and parameter analysis
5. **🧬 Species Clustering**: Clustering analysis for species detection

## Usage

### Running the Dashboard
```bash
cd /path/to/BirdNET-Analyzer
streamlit run tinyfrog/visualization/dashboard.py
```

### Using Individual Components
```python
from tinyfrog.visualization.tensorboard_parser import TensorBoardParser

# Parse training logs
parser = TensorBoardParser('path/to/tensorboard/logs')
parser.parse_logs()

# Get training metrics
summary = parser.get_training_summary()
print(summary)
```

## Dependencies

Install required dependencies with:
```bash
pip install -r tinyfrog/visualization/requirements.txt
```

## Features

- **Minimalist UI**: Clean, intuitive interface focused on essential metrics
- **Comprehensive Analysis**: Covers all aspects from training to clustering
- **Interactive Elements**: Plotly-based interactive visualizations
- **Real-time Insights**: Provides actionable insights for model improvement
- **Modular Design**: Each component can be used independently