#!/bin/bash
# TinyFrog v2 Pretraining Runner
# Usage: ./run_v2_pretrain.sh [options]
#
# Examples:
#   ./run_v2_pretrain.sh                              # Full training with defaults
#   ./run_v2_pretrain.sh --attention --epochs 150      # With SE attention, more epochs
#   ./run_v2_pretrain.sh --test                        # Quick test with small subset

set -e

cd "$(dirname "$0")"

DATA_DIR="${TINYFROG_DATA_DIR:-/mnt/inibioma}"
RUN_NAME="${TINYFROG_RUN_NAME:-v2_pretrain}"
USE_ATTENTION="${TINYFROG_ATTENTION:-false}"
EPOCHS="${TINYFROG_EPOCHS:-100}"
BATCH_SIZE="${TINYFROG_BATCH_SIZE:-128}"
PATIENCE="${TINYFROG_PATIENCE:-10}"
NUM_WORKERS="${TINYFROG_WORKERS:-32}"
TEST_MODE="${1:-}"

echo "=============================================="
echo "TinyFrog v2 Pretraining"
echo "=============================================="
echo ""
echo "Configuration:"
echo "  Data directory:    $DATA_DIR"
echo "  Run name:          $RUN_NAME"
echo "  SE Attention:      $USE_ATTENTION"
echo "  Epochs:            $EPOCHS"
echo "  Batch size:        $BATCH_SIZE"
echo "  Patience:          $PATIENCE"
echo "  Workers:           $NUM_WORKERS"
echo ""

# Count audio files
echo "[1/3] Counting audio files..."
AUDIO_COUNT=$(find "$DATA_DIR" -type f \( -name "*.wav" -o -name "*.mp3" -o -name "*.flac" \) 2>/dev/null | wc -l)
echo "  Found ${AUDIO_COUNT} audio files"
echo ""

# Check GPU
echo "[2/3] Checking GPU..."
if command -v nvidia-smil &> /dev/null; then
    nvidia-smil --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits
elif python -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null; then
    :
else
    echo "  No GPU detected — will train on CPU (slow)"
fi
echo ""

# Build attention flag
ATT_FLAG=""
if [ "$USE_ATTENTION" = "true" ]; then
    ATT_FLAG="--use_attention"
fi

# Run
if [[ "$TEST_MODE" == "--test" ]]; then
    echo "[3/3] TEST MODE..."
    mkdir -p /tmp/tinyfrog_test
    find "$DATA_DIR" -type f \( -name "*.wav" -o -name "*.mp3" \) 2>/dev/null | head -10 | while read f; do
        cp "$f" /tmp/tinyfrog_test/ 2>/dev/null || true
    done

    python pretrain_optimized.py \
        --data_dir /tmp/tinyfrog_test \
        --run_name "${RUN_NAME}_test" \
        --batch_size 64 \
        --epochs 3 \
        --patience 5 \
        --num_workers 4 \
        --print_structure \
        $ATT_FLAG
else
    echo "[3/3] Starting FULL training..."
    echo ""
    echo "WARNING: This may take several hours."
    echo "Press Enter to start (Ctrl+C to cancel)..."
    read

    python pretrain_optimized.py \
        --data_dir "$DATA_DIR" \
        --run_name "$RUN_NAME" \
        --batch_size "$BATCH_SIZE" \
        --learning_rate 1e-3 \
        --embedding_dim 64 \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --num_workers "$NUM_WORKERS" \
        --print_structure \
        $ATT_FLAG
fi

echo ""
echo "=============================================="
echo "Pretraining complete!"
echo "Checkpoints: tinyfrog_runs/${RUN_NAME}/checkpoints/"
echo "TensorBoard: tinyfrog_runs/${RUN_NAME}/tb/"
echo "=============================================="
