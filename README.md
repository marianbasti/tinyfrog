# TinyFrog: TinyML Amphibian Detection

A self-supervised bioacoustic detection model for amphibian vocalizations designed for microcontroller deployment using contrastive learning.

## Overview

TinyFrog implements a SimCLR-based approach for learning robust representations of amphibian vocalizations from raw audio. The model is specifically designed to be deployable on microcontrollers with severe memory and computational constraints (target: <70k parameters).

### Key Features
- Self-supervised contrastive learning for robust feature extraction
- Tiny DS-CNN backbone optimized for edge deployment
- Audio-specific data augmentation (SpecAugment with time/frequency masking)
- Clustering-based pseudo-labeling for semi-supervised fine-tuning
- TFLite conversion for microcontroller deployment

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
# We reccomend uv for virtual environment manaegment (https://docs.astral.sh/uv/getting-started/installation/)
uv pip install -r requirements.txt
```

## Configuration

Edit `config.py` to customize:
- `source_dir`: Input audio directory
- `output_dir`: Embeddings output directory
- `segment_duration_seconds`: Audio segment length (default: 10s)
- `overlap_duration_seconds`: Segment overlap (default: 5s)
- `batch_size`: Processing batch size
- `device`: cuda or cpu

## Usage

The pipeline can be run in different modes:

### 1. Preprocessing Only
```bash
# Run as module (from parent of tinyfrog/)
python -m tinyfrog.main --mode preprocess --data_dir /path/to/audio/files
```

The preprocessing step recursively explores all subdirectories in the data directory to find audio files.

### 2. Training Only
```bash
python -m tinyfrog.main --mode train --output_dir /path/to/chunks
```

With SE attention:
```bash
python -m tinyfrog.main --mode train --output_dir /path/to/chunks --use_attention
```

### 3. Clustering
```bash
python -m tinyfrog.main --mode cluster --model_path /path/to/trained/backbone.pth
```

### 4. Fine-tuning
```bash
python -m tinyfrog.main --mode finetune --model_path /path/to/backbone.pth
```

### 5. Full Pipeline
```bash
python -m tinyfrog.main --mode full --data_dir /path/to/audio/files
```

### 6. Deployment
```bash
python -m tinyfrog.main --mode deploy --model_path /path/to/final/model.pth
```

## Configuration Options

- `--data_dir`: Directory containing raw audio files (default: data/raw_audio)
- `--output_dir`: Directory for processed data (default: tinyfrog/data)
- `--chunk_len`: Length of audio chunks in seconds (default: 4.0)
- `--overlap`: Overlap ratio for chunking (default: 0.5)
- `--batch_size`: Batch size for training (default: 32)
- `--epochs`: Number of training epochs (default: 100)
- `--embedding_dim`: Embedding dimension for SimCLR (default: 64)
- `--use_attention`: Use SE (Squeeze-and-Excitation) attention blocks in the model
- `--save_every`: Save checkpoint every n epochs (0 to disable)

## Training Process

During SimCLR training, each audio sample is augmented twice to create two different "views" that should have similar embeddings:

1. **Augmentations**: Time masking, frequency masking, and Gaussian noise
2. **Backbone**: Extracts feature representations
3. **Projection Head**: Maps features to contrastive space
4. **NT-Xent Loss**: Maximizes similarity between views of same audio, minimizes with others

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
├── .gitignore            # Git ignore rules for data/logs/checkpoints
├── README.md            # This file
├── SOLUTION_REPORT.md   # Analysis and results report
├── config.py            # Configuration settings
├── main.py             # Main pipeline script
├── pretrain_optimized.py # Optimized self-supervised training
├── pretrain_tinyfrog.py # Original pretraining script
├── production_pipeline.py # End-to-end production pipeline
├── run_pretraining.sh   # Training launch script
├── requirements.txt     # Python dependencies
├── data/                # Audio data (gitignored)
├── models/              # Model definitions
│   ├── __init__.py
│   ├── simclr_model.py # SimCLR architecture
│   └── checkpoints/    # Saved model weights
├── training/            # Training scripts
│   ├── dataset.py      # Contrastive dataset
│   ├── finetune.py     # Classifier fine-tuning
│   ├── finetune_fast.py # Fast fine-tuning variant
│   ├── preprocess_chunks.py # Audio chunking
│   └── test_model.py  # Testing utilities
├── utils/               # Utilities
│   └── preprocessing.py # Audio transforms
├── visualization/      # Dashboards and analysis
│   ├── dashboard.py
│   ├── confusion_dashboard.py
│   └── embedding_visualizer.py
└── deployment/          # TFLite conversion
    └── deploy.py      # Model deployment utilities
├── __init__.py        # Package init
└── pyproject.toml     # (optional) packaging config
```

## Contributing

This project is part of a bioacoustic monitoring research initiative. Contributions are welcome, especially in:
- Audio augmentation techniques
- Model architecture improvements
- Deployment optimizations
- Dataset creation tools
