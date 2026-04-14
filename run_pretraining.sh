#!/bin/bash
# Pretrain TinyFrog on all available audio data
# Usage: ./run_pretraining.sh [--test]

TEST_MODE="${1:-false}"

echo "=============================================="
echo "TinyFrog Pretraining Runner"
echo "=============================================="
echo ""
echo "Configuration:"
echo "  - Data directory: /mnt/inibioma"
echo "  - On-the-fly chunking: Enabled"
echo "  - Batch size: 128"
echo "  - Embedding dimension: 64"
echo "  - SE Attention: Enabled"
echo "  - Early stopping: 10 epochs"
echo ""
echo "=============================================="

# Count audio files
echo "[1/3] Counting audio files..."
AUDIO_COUNT=$(find /mnt/inibioma -type f \( -name "*.wav" -o -name "*.mp3" -o -name "*.flac" -o -name "*.m4a" \) | wc -l)
echo "  Found ${AUDIO_COUNT} audio files"
echo ""

# Check disk space
echo "[2/3] Checking disk space..."
FREE_SPACE=$(df -h /mnt/inibioma | awk 'NR==2 {print $4}')
echo "  Available space: ${FREE_SPACE}"
echo ""

# Run pretraining
if [[ "$TEST_MODE" == "true" ]]; then
    echo "[3/3] Running TEST MODE (limited to first 100 chunks)..."
    echo ""
    
    # Create a small test subset
    mkdir -p /tmp/tinyfrog_test
    find /mnt/inibioma -type f \( -name "*.wav" -o -name "*.mp3" \) | head -10 | while read f; do
        cp "$f" /tmp/tinyfrog_test/ 2>/dev/null
    done
    
    python pretrain_optimized.py \
        --data_dir /tmp/tinyfrog_test \
        --batch_size 64 \
        --epochs 3 \
        --num_workers 4 \
        --print_structure

else
    echo "[3/3] Starting FULL training..."
    echo ""
    echo "WARNING: This will train until convergence (early stopping)."
    echo "Use Ctrl+C to stop at any time."
    echo ""
    read -p "Press Enter to start training (or Ctrl+C to cancel)..."
    
    cd /mnt/data/BirdNET-Analyzer/tinyfrog
    python pretrain_optimized.py \
        --data_dir /mnt/inibioma \
        --batch_size 128 \
        --learning_rate 1e-3 \
        --embedding_dim 64 \
        --use_attention \
        --epochs 100 \
        --patience 10 \
        --num_workers 32 \
        --print_structure
fi

echo ""
echo "=============================================="
echo "Training complete! Checkpoints saved to:"
echo "  - tinyfrog/checkpoints/"
echo "  - tinyfrog_runs/"
echo "=============================================="
