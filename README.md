# TinyFrog: TinyML Amphibian Detection

> Part of the WILDLABS Awards project: *Open-Source Solutions for Amphibian Monitoring: Adapting Autonomous Recording Devices (ARDs) and AI-Based Detection in Patagonia*

A self-supervised bioacoustic detection model for amphibian vocalizations designed for microcontroller deployment using contrastive learning.

## About the project

This AI component is part of a larger WILDLABS Awards initiative combining:
- **Hardware**: Upgraded AudioMoth devices with environmental sensors (humidity, temperature, pressure, light)
- **AI**: Deep learning models for automated detection of amphibian vocalizations
- **Field deployment**: Testing in Patagonia's national parks (Lanín, Nahuel Huapi, Puelo)

The model targets detection of **Rhinoderma darwinii** (Darwin's Frog), an IUCN "Endangered" species endemic to the Patagonian rainforest fragments of Argentina and Chile.

**Team**: Developed by [INIBIOMA-CONICET](https://inibioma.conicet.gob.ar/) in collaboration with the Argentine National Parks Administration (APN) and National University of Río Negro (UNRN).

**Related**: This work supports the [Binational Conservation Strategy for Darwin's Frogs](https://estrategiarhinoderma.org/).

## Overview

TinyFrog implements a SimCLR-based approach for learning robust representations of amphibian vocalizations from raw audio. The model is specifically designed to be deployable on microcontrollers with severe memory and computational constraints (target: <70k parameters).

### Key Features
- Self-supervised contrastive learning for robust feature extraction
- Tiny DS-CNN backbone optimized for edge deployment
- Audio-specific data augmentation (SpecAugment with time/frequency masking)
- Clustering-based pseudo-labeling for semi-supervised fine-tuning
- TFLite conversion for microcontroller deployment
- Real-time training dashboard with WebSocket support
- Comprehensive test suite for core components

## Architecture

The model follows a 5-stage pipeline:

1. **Data Preprocessing**: Raw audio is recursively discovered from data directory and subdirectories, then chunked into 4-second segments with 50% overlap
2. **Self-Supervised Training**: SimCLR-style contrastive learning to learn invariant features
3. **Clustering**: K-means clustering on learned embeddings to identify acoustic classes
4. **Manual Labeling**: Human inspection of cluster exemplars to assign semantic labels
5. **Fine-tuning & Deployment**: Classifier head training and TFLite conversion

## Model Architecture

The backbone uses Depthwise Separable Convolutions for efficiency:

```
Input [1, 64, ~400] -> 
Stem Conv [32, 32, ~200] -> 
DS-Block [64, 16, ~100] -> 
DS-Block [64, 16, ~100] -> 
DS-Block [128, 8, ~50] -> 
Global Avg Pool [128, 1, 1]
```

### Optional SE Attention

Add `--use_attention` flag to add Squeeze-and-Excitation (SE) blocks for channel-wise attention, increasing capacity with minimal parameter overhead:

## Installation

```bash
git clone https://github.com/marianbasti/tinyfrog
cd tinyfrog
uv pip install -r requirements.txt
```

## Usage

### Pre-training
```bash
./run_pretraining.sh                      # Full training
./run_pretraining.sh --test              # Test mode (limited data)
```

Or run directly:
```bash
python pretrain_optimized.py --data_dir /path/to/audio --epochs 100
```

### Fine-tuning
```bash
python training/finetune.py --model_path models/simclr_best_backbone.pth --data_dir data/chunks
```

## Pretraining Options

- `--data_dir`: Directory containing raw audio files
- `--chunk_len`: Length of audio chunks in seconds (default: 4.0)
- `--overlap`: Overlap ratio for chunking (default: 0.5)
- `--batch_size`: Batch size for training (default: 128)
- `--epochs`: Number of training epochs (default: 100)
- `--embedding_dim`: Embedding dimension for SimCLR (default: 64)
- `--use_attention`: Use SE (Squeeze-and-Excitation) attention blocks in the model
- `--patience`: Early stopping patience (default: 10)
- `--num_workers`: DataLoader workers (default: 32)

## Training Process

During SimCLR training, each audio sample is augmented twice to create two different "views" that should have similar embeddings:

1. **Augmentations**: Time masking, frequency masking, and Gaussian noise
2. **Backbone**: Extracts feature representations
3. **Projection Head**: Maps features to contrastive space
4. **NT-Xent Loss**: Maximizes similarity between views of same audio, minimizes with others

## Dashboard

TinyFrog includes a real-time training dashboard with WebSocket support for monitoring training progress:

### Launch Dashboard Server
```bash
./run_dashboard.sh
```

### Launch Training with Dashboard
```bash
./run_training_with_dashboard.sh
```

The dashboard provides:
- Real-time loss curves and metrics visualization
- Embedding clustering visualization (2D/3D)
- Model architecture analysis and gradient flow
- Training configuration management
- Classification metrics and confusion matrix

Access the dashboard at `http://localhost:3000` after starting the server.

## Post-Training Workflow

After self-supervised training:

1. Extract embeddings from the frozen backbone
2. Apply K-means clustering to group similar audio segments
3. Manually inspect 1 example per cluster to assign labels (e.g., "frog call", "rain", "wind", "insect")
4. Fine-tune a classifier head with these pseudo-labels
5. Convert the final model to quantized TFLite for deployment

## Deployment

The final model is converted to INT8 TFLite format suitable for:
- Arduino Nano 33 BLE Sense
- ESP32 with sufficient RAM
- Other microcontrollers with TensorFlow Lite support

## Project Structure

```
tinyfrog/
├── .gitignore
├── README.md
├── pretrain_optimized.py   # Self-supervised pretraining
├── production_pipeline.py # End-to-end pipeline
├── run_pretraining.sh     # Training launch script
├── run_dashboard.sh       # Dashboard server launch script
├── run_training_with_dashboard.sh  # Training with dashboard
├── requirements.txt
├── data/                  # Audio data (gitignored)
├── models/
│   ├── __init__.py
│   ├── simclr_model.py   # SimCLR architecture
│   └── *.pth             # Saved model weights
├── training/
│   ├── dataset.py
│   ├── finetune.py
│   ├── finetune_fast.py
│   ├── preprocess_chunks.py
│   ├── process_noise.py
│   └── test_model.py
├── utils/
│   └── preprocessing.py
├── visualization/
│   ├── clustering_visualizer.py
│   ├── embedding_extractor.py
│   ├── model_analyzer.py
│   └── training_monitor.py
├── dashboard/
│   ├── client/           # React + Vite + TypeScript frontend
│   └── server/           # Flask + WebSocket backend
├── tests/
│   ├── test_clustering_visualizer.py
│   ├── test_dataset.py
│   ├── test_embedding_extractor.py
│   ├── test_model_analyzer.py
│   ├── test_preprocessing.py
│   ├── test_simclr_model.py
│   └── test_training_monitor.py
├── deployment/
│   ├── deploy.py
│   ├── backbone_50ep.pth
│   └── frog_detector_50ep.pt
└── __init__.py
```

## Testing

Run the test suite:
```bash
pytest tests/
```

Run specific test file:
```bash
pytest tests/test_preprocessing.py
```

## Contributing

This project is part of a bioacoustic monitoring research initiative. Contributions are welcome, especially in:
- Audio augmentation techniques
- Model architecture improvements
- Deployment optimizations
- Dataset creation tools
