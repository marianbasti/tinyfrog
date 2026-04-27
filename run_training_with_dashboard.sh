#!/bin/bash
# Run training with dashboard integration

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "🦗 TinyFrog Training with Dashboard"
echo "===================================="

# Parse arguments
DATA_DIR=""
EPOCHS=100
MODEL_PATH=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --data_dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --model_path)
            MODEL_PATH="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--data_dir DIR] [--epochs N] [--model_path PATH]"
            exit 1
            ;;
    esac
done

# Set environment variables
export DATA_DIR="${DATA_DIR:-/mnt/inibioma}"
export DASHBOARD_PORT=8000
export WS_PORT=8001

echo "Data directory: $DATA_DIR"
echo "Epochs: $EPOCHS"
echo ""

# Start the dashboard server in background
echo "Starting dashboard server..."
cd dashboard/server
python3 -m uvicorn app:app --host 0.0.0.0 --port 8000 &
DASHBOARD_PID=$!

# Wait for server to start
sleep 3

echo "Dashboard server started (PID: $DASHBOARD_PID)"
echo ""

# Run training with dashboard integration
echo "Starting training..."
cd "$SCRIPT_DIR"

# Export the dashboard server path for training scripts
export DASHBOARD_WS_URL="ws://localhost:8000/ws"

if [ -n "$MODEL_PATH" ]; then
    python3 training/finetune.py \
        --data_dir "$DATA_DIR" \
        --epochs "$EPOCHS" \
        --model_path "$MODEL_PATH" \
        --dashboard
else
    python3 pretrain_optimized.py \
        --data_dir "$DATA_DIR" \
        --epochs "$EPOCHS" \
        --dashboard
fi

TRAINING_EXIT=$?

# Cleanup
echo ""
echo "Training completed with exit code: $TRAINING_EXIT"
echo "Stopping dashboard server..."
kill $DASHBOARD_PID 2>/dev/null || true

exit $TRAINING_EXIT
