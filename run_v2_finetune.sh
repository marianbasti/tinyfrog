#!/bin/bash
# TinyFrog v2 Fine-tuning Runner
#
# This script runs the full v2 pipeline:
# 1. Data cleanup (identify false negatives using current model)
# 2. Fine-tune on cleaned data
#
# Usage:
#   ./run_v2_finetune.sh                          # Full pipeline
#   ./run_v2_finetune.sh --cleanup-only            # Only run data cleanup
#   ./run_v2_finetune.sh --finetune-only           # Skip cleanup, finetune on existing v2 data
#   ./run_v2_finetune.sh --dry-run                 # Show what would change, don't apply
#
# Environment variables:
#   TINYFROG_CLEANUP_DATA   Source data dir (default: data/Etiqueas_NOISE_depurado)
#   TINYFROG_CLEANUP_OUTPUT Cleaned data dir (default: data/Etiqueas_NOISE_depurado_v2)
#   TINYFROG_PRETRAINED     Pretrained backbone path
#   TINYFROG_CONFIDENCE     False-negative threshold (default: 0.95)

set -e

cd "$(dirname "$0")"

CLEANUP_DATA="${TINYFROG_CLEANUP_DATA:-data/Etiqueas_NOISE_depurado}"
CLEANUP_OUTPUT="${TINYFROG_CLEANUP_OUTPUT:-data/Etiqueas_NOISE_depurado_v2}"
PRETRAINED="${TINYFROG_PRETRAINED:-tinyfrog_runs/v2_pretrain/checkpoints/best_model.pth}"
CURRENT_MODEL="${TINYFROG_CURRENT_MODEL:-models/fine_tuned.pth}"
OUTPUT_MODEL="${TINYFROG_OUTPUT_MODEL:-models/frog_detector_v2.pth}"
CONFIDENCE="${TINYFROG_CONFIDENCE:-0.95}"
EPOCHS="${TINYFROG_FINETUNE_EPOCHS:-30}"
BATCH_SIZE="${TINYFROG_BATCH_SIZE:-32}"

MODE="${1:-}"
DRY_RUN=""

# Parse args
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cleanup-only)   MODE="cleanup"; shift ;;
        --finetune-only)  MODE="finetune"; shift ;;
        --dry-run)        DRY_RUN="--dry_run"; shift ;;
        --unfreeze)       UNFREEZE="true"; shift ;;
        *)                echo "Unknown option: $1"; exit 1 ;;
    esac
done

echo "=============================================="
echo "TinyFrog v2 Fine-tuning Pipeline"
echo "=============================================="
echo ""
echo "Configuration:"
echo "  Source data:       $CLEANUP_DATA"
echo "  Cleaned data:      $CLEANUP_OUTPUT"
echo "  Current model:     $CURRENT_MODEL"
echo "  Pretrained:        $PRETRAINED"
echo "  Output model:      $OUTPUT_MODEL"
echo "  Confidence:        $CONFIDENCE"
echo "  Fine-tune epochs:  $EPOCHS"
echo ""

# ── Phase 1: Data Cleanup ─────────────────────────────────────────────────
if [[ "$MODE" != "finetune" ]]; then
    echo "=============================================="
    echo "Phase 1: Data Cleanup"
    echo "=============================================="
    echo ""

    FROG_DIR="$CLEANUP_DATA/Batrachyla_leptopus_1798audios"
    NOISE_DIR="$CLEANUP_DATA/NOISE_2248audios"

    echo "Running inference with current model..."
    python training/data_cleanup.py \
        --frog_dir "$FROG_DIR" \
        --noise_dir "$NOISE_DIR" \
        --model_path "$CURRENT_MODEL" \
        --confidence "$CONFIDENCE" \
        --output_dir "$CLEANUP_OUTPUT" \
        --report_path "cleanup_report_v2.json" \
        $DRY_RUN

    echo ""

    if [[ "$MODE" == "cleanup" ]]; then
        echo "=============================================="
        echo "Cleanup complete! (finetune skipped)"
        echo "Cleaned data: $CLEANUP_OUTPUT"
        echo "=============================================="
        exit 0
    fi
fi

# ── Phase 2: Fine-tuning ──────────────────────────────────────────────────
echo "=============================================="
echo "Phase 2: Fine-tuning"
echo "=============================================="
echo ""

# Check if cleaned data exists
FROG_V2="$CLEANUP_OUTPUT/Batrachyla_leptopus_1798audios"
NOISE_V2="$CLEANUP_OUTPUT/NOISE_2248audios"

if [[ ! -d "$FROG_V2" ]] || [[ ! -d "$NOISE_V2" ]]; then
    echo "⚠ Cleaned data not found at $CLEANUP_OUTPUT"
    echo "  Falling back to original data..."
    FROG_V2="$CLEANUP_DATA/Batrachyla_leptopus_1798audios"
    NOISE_V2="$CLEANUP_DATA/NOISE_2248audios"
fi

echo "Training data: $FROG_V2 / $NOISE_V2"
echo "Pretrained backbone: $PRETRAINED"
echo ""

# Build unfreeze flag
UNFREEZE_FLAG=""
if [[ "$UNFREEZE" == "true" ]]; then
    UNFREEZE_FLAG="--unfreeze_at 15"
fi

python training/finetune.py \
    --frog_dir "$FROG_V2" \
    --noise_dir "$NOISE_V2" \
    --pretrained_path "$PRETRAINED" \
    --output_path "$OUTPUT_MODEL" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr 1e-3 \
    $UNFREEZE_FLAG

echo ""
echo "=============================================="
echo "Pipeline complete!"
echo "Model: $OUTPUT_MODEL"
echo "=============================================="
