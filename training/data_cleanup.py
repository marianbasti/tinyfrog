#!/usr/bin/env python3
"""
Data cleanup pipeline for TinyFrog v2.

Uses the current fine-tuned model to identify high-confidence false negatives
in the labeled dataset and reassign them to true positives.

Workflow:
1. Load the current fine-tuned detection model
2. Run inference on all "noise" samples
3. Flag samples with P(frog) > confidence_threshold as false negatives
4. Move these from noise → frog directories
5. Also optionally run on "frog" samples to find false positives (P(frog) < 1-threshold)

Usage:
    python training/data_cleanup.py \\
        --frog_dir data/Etiqueas_NOISE_depurado/Batrachyla_leptopus_1798audios \\
        --noise_dir data/Etiqueas_NOISE_depurado/NOISE_2248audios \\
        --model_path models/fine_tuned.pth \\
        --confidence 0.95 \\
        --output_dir data/Etiqueas_NOISE_depurado_v2
"""

import argparse
import json
import shutil
import sys
from pathlib import Path
from collections import defaultdict
from typing import List, Tuple

import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import classification_report, confusion_matrix

sys.path.insert(0, str(Path(__file__).parent.parent))
from models.simclr_model import TinySimCLR, FrogDetector, freeze_backbone
from utils.preprocessing import MelFeatureExtractor, load_audio, SAMPLE_RATE, N_MELS


class CleanupDataset(Dataset):
    """Dataset that yields (spectrogram, file_path, original_label) for inference."""

    def __init__(self, samples: List[Tuple[str, int]], chunk_duration: float = 4.0):
        """
        Args:
            samples: List of (file_path, label) tuples
            chunk_duration: Duration of audio chunks (seconds)
        """
        self.samples = samples
        self.chunk_samples = int(chunk_duration * SAMPLE_RATE)
        self.mel_extractor = MelFeatureExtractor()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        file_path, label = self.samples[idx]
        try:
            waveform, sr = load_audio(file_path, SAMPLE_RATE)

            # Take centered chunk
            if waveform.shape[1] > self.chunk_samples:
                start = (waveform.shape[1] - self.chunk_samples) // 2
                chunk = waveform[:, start : start + self.chunk_samples]
            else:
                padding = self.chunk_samples - waveform.shape[1]
                chunk = torch.nn.functional.pad(waveform, (0, padding))

            spec = self.mel_extractor(chunk)
            return spec, file_path, label
        except Exception as e:
            print(f"  ⚠ Error loading {file_path}: {e}")
            spec = torch.zeros(1, N_MELS, int(SAMPLE_RATE * 4.0 / 160))
            return spec, file_path, label


def load_detection_model(model_path: str, use_attention: bool = False) -> nn.Module:
    """Load the fine-tuned detection model.
    
    Supports loading from:
    - Full model checkpoint (state_dict with 'backbone.*' and 'classifier.*' keys)
    - Combined sequential model
    - Backbone + separate classifier
    """
    model_path = Path(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Try to detect what kind of checkpoint it is
    state_dict = torch.load(model_path, map_location=device, weights_only=False)

    # Determine model architecture from state dict keys
    has_classifier = any("classifier" in k for k in state_dict)
    has_projection = any("projection" in k for k in state_dict)

    if has_classifier:
        # Full FrogDetector or TinySimCLR with classifier
        model = TinySimCLR(embedding_dim=64, use_attention=use_attention)
        model.load_state_dict(state_dict, strict=False)
        freeze_backbone(model)
        return model, device
    else:
        # Just backbone weights
        model = TinySimCLR(embedding_dim=64, use_attention=use_attention)
        model.load_state_dict(state_dict, strict=False)
        freeze_backbone(model)
        return model, device


def run_inference(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    confidence_threshold: float = 0.95,
) -> dict:
    """Run model inference and collect predictions with confidence scores.
    
    Returns:
        Dict with:
        - false_negatives: samples labeled noise but predicted frog with high confidence
        - false_positives: samples labeled frog but predicted noise with high confidence
        - true_positives: correctly predicted frogs
        - true_negatives: correctly predicted noise
        - all_results: list of all individual predictions
    """
    model.eval()
    
    false_negatives = []   # labeled=0 (noise), predicted=1 (frog) with high confidence
    false_positives = []   # labeled=1 (frog), predicted=0 (noise) with high confidence
    true_positives = []
    true_negatives = []
    all_results = []

    all_labels = []
    all_preds = []
    all_confidences = []

    with torch.no_grad():
        for batch_spec, batch_paths, batch_labels in data_loader:
            batch_spec = batch_spec.to(device)

            # Get features from backbone
            features = model.get_features(batch_spec)

            # If model has classifier, use it; otherwise use features directly
            if hasattr(model, 'classifier'):
                logits = model.classifier(features)
            else:
                # No classifier head — use simple projection for demo
                # This shouldn't happen with a proper fine-tuned model
                print("[!] Model has no classifier head, using raw features")
                logits = features  # Placeholder

            probs = torch.softmax(logits, dim=1)
            pred = torch.argmax(probs, dim=1)
            confidence = torch.max(probs, dim=1).values

            for i in range(len(batch_paths)):
                path = batch_paths[i]
                label = batch_labels[i].item()
                pred_i = pred[i].item()
                conf_i = confidence[i].item()

                result = {
                    "file": path,
                    "true_label": label,
                    "predicted_label": pred_i,
                    "confidence": conf_i,
                    "prob_frog": probs[i, 1].item(),
                }
                all_results.append(result)
                all_labels.append(label)
                all_preds.append(pred_i)
                all_confidences.append(conf_i)

                if label == 0 and pred_i == 1 and conf_i >= confidence_threshold:
                    false_negatives.append(result)
                elif label == 1 and pred_i == 0 and conf_i >= confidence_threshold:
                    false_positives.append(result)
                elif label == 1 and pred_i == 1:
                    true_positives.append(result)
                else:
                    true_negatives.append(result)

    # Print summary
    print("\n" + "=" * 60)
    print("INFERENCE RESULTS")
    print("=" * 60)
    print(f"  Total samples: {len(all_results)}")
    print(f"  True positives (frog→frog):    {len(true_positives)}")
    print(f"  True negatives (noise→noise):  {len(true_negatives)}")
    print(f"  False negatives (noise→frog):  {len(false_negatives)}  ← these are mislabeled noise")
    print(f"  False positives (frog→noise):  {len(false_positives)}  ← these are mislabeled frog")
    
    if all_labels:
        cm = confusion_matrix(all_labels, all_preds)
        print(f"\n  Confusion matrix:\n  {cm}")

    return {
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "true_positives": true_positives,
        "true_negatives": true_negatives,
        "all_results": all_results,
    }


def apply_cleanup(
    results: dict,
    frog_dir: Path,
    noise_dir: Path,
    output_dir: Path,
    confidence_threshold: float = 0.95,
    dry_run: bool = True,
) -> dict:
    """Apply data cleanup: move mislabeled files to correct directories.
    
    Args:
        results: Output from run_inference()
        frog_dir: Source frog directory
        noise_dir: Source noise directory  
        output_dir: Output directory for cleaned data
        confidence_threshold: Min confidence to reclassify
        dry_run: If True, only report what would change (don't copy files)
        
    Returns:
        Summary dict of changes made
    """
    output_frog = output_dir / "Batrachyla_leptopus_1798audios"
    output_noise = output_dir / "NOISE_2248audios"

    moved_to_frog = []   # noise files → frog
    moved_to_noise = []  # frog files → noise
    kept_frog = []       # frog files kept as frog
    kept_noise = []      # noise files kept as noise

    # First, copy all files to their original output locations
    if not dry_run:
        output_frog.mkdir(parents=True, exist_ok=True)
        output_noise.mkdir(parents=True, exist_ok=True)

    # Process false negatives: noise files that are actually frog
    for result in results["false_negatives"]:
        src = Path(result["file"])
        dst = output_frog / src.name
        moved_to_frog.append({
            "file": src.name,
            "confidence": result["confidence"],
            "prob_frog": result["prob_frog"],
        })
        if not dry_run:
            shutil.copy2(str(src), str(dst))

    # Process false positives: frog files that are actually noise
    for result in results["false_positives"]:
        src = Path(result["file"])
        dst = output_noise / src.name
        moved_to_noise.append({
            "file": src.name,
            "confidence": result["confidence"],
            "prob_noise": 1 - result["prob_frog"],
        })
        if not dry_run:
            shutil.copy2(str(src), str(dst))

    # Process true positives: keep as frog
    for result in results["true_positives"]:
        src = Path(result["file"])
        dst = output_frog / src.name
        kept_frog.append(result["file"])
        if not dry_run:
            shutil.copy2(str(src), str(dst))

    # Process true negatives: keep as noise
    for result in results["true_negatives"]:
        src = Path(result["file"])
        dst = output_noise / src.name
        kept_noise.append(result["file"])
        if not dry_run:
            shutil.copy2(str(src), str(dst))

    summary = {
        "moved_to_frog": moved_to_frog,
        "moved_to_noise": moved_to_noise,
        "kept_frog_count": len(kept_frog),
        "kept_noise_count": len(kept_noise),
        "total_changes": len(moved_to_frog) + len(moved_to_noise),
    }

    print("\n" + "=" * 60)
    print(f"CLEANUP SUMMARY ({'DRY RUN' if dry_run else 'APPLIED'})")
    print("=" * 60)
    print(f"  Noise → Frog (false negatives): {len(moved_to_frog)}")
    print(f"  Frog → Noise (false positives): {len(moved_to_noise)}")
    print(f"  Frog kept as frog:              {len(kept_frog)}")
    print(f"  Noise kept as noise:            {len(kept_noise)}")
    print(f"  Total changes:                  {summary['total_changes']}")

    if moved_to_frog:
        print(f"\n  Top false negatives (noise→frog):")
        for item in sorted(moved_to_frog, key=lambda x: x["confidence"], reverse=True)[:10]:
            print(f"    {item['file']}  (conf: {item['confidence']:.3f})")

    if moved_to_noise:
        print(f"\n  Top false positives (frog→noise):")
        for item in sorted(moved_to_noise, key=lambda x: x["confidence"], reverse=True)[:10]:
            print(f"    {item['file']}  (conf: {item['confidence']:.3f})")

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="TinyFrog v2 Data Cleanup: identify and fix mislabeled samples",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Directories
    parser.add_argument("--frog_dir", type=str,
                        default="data/Etiqueas_NOISE_depurado/Batrachyla_leptopus_1798audios")
    parser.add_argument("--noise_dir", type=str,
                        default="data/Etiqueas_NOISE_depurado/NOISE_2248audios")
    parser.add_argument("--output_dir", type=str,
                        default="data/Etiqueas_NOISE_depurado_v2",
                        help="Directory to write cleaned data")

    # Model
    parser.add_argument("--model_path", type=str,
                        default="models/fine_tuned.pth",
                        help="Path to fine-tuned model checkpoint")
    parser.add_argument("--use_attention", action="store_true",
                        help="Model uses SE attention blocks")

    # Thresholds
    parser.add_argument("--confidence", type=float, default=0.95,
                        help="Min confidence to reclassify (0.0-1.0)")
    parser.add_argument("--fp_confidence", type=float, default=0.95,
                        help="Min confidence to flag false positives (frog→noise)")

    # Options
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--chunk_duration", type=float, default=4.0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--dry_run", action="store_true",
                        help="Only report changes, don't copy files")
    parser.add_argument("--report_only", action="store_true",
                        help="Skip file copying entirely, just generate report")
    parser.add_argument("--report_path", type=str, default=None,
                        help="Save JSON report to this path")

    args = parser.parse_args()

    print("=" * 60)
    print("TINYFROG v2 DATA CLEANUP")
    print("=" * 60)

    # Collect samples
    print("\nCollecting samples...")
    samples = []

    frog_dir = Path(args.frog_dir)
    if frog_dir.exists():
        for f in sorted(frog_dir.rglob("*.wav")):
            samples.append((str(f), 1))
    else:
        print(f"[!] Frog directory not found: {frog_dir}")

    noise_dir = Path(args.noise_dir)
    if noise_dir.exists():
        for f in sorted(noise_dir.rglob("*.wav")):
            samples.append((str(f), 0))
    else:
        print(f"[!] Noise directory not found: {noise_dir}")

    print(f"  Frog: {len([s for s in samples if s[1] == 1])}")
    print(f"  Noise: {len([s for s in samples if s[1] == 0])}")
    print(f"  Total: {len(samples)}")

    if not samples:
        print("[✗] No samples found. Exiting.")
        return

    # Load model
    print(f"\nLoading model: {args.model_path}")
    model, device = load_detection_model(args.model_path, args.use_attention)
    model = model.to(device)
    print(f"  Device: {device}")

    # Create dataset and dataloader
    dataset = CleanupDataset(samples, chunk_duration=args.chunk_duration)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Run inference
    print(f"\nRunning inference (threshold={args.confidence})...")
    results = run_inference(model, loader, device, confidence_threshold=args.confidence)

    # Apply cleanup
    if not args.report_only:
        print(f"\nApplying cleanup to: {args.output_dir}")
        summary = apply_cleanup(
            results,
            frog_dir, noise_dir,
            Path(args.output_dir),
            confidence_threshold=args.confidence,
            dry_run=args.dry_run,
        )
    else:
        summary = results

    # Save report
    report_path = args.report_path or (
        Path(args.output_dir) / "cleanup_report.json"
        if not args.report_only else "cleanup_report.json"
    )

    # Make report JSON-serializable
    report = {
        "config": {
            "frog_dir": args.frog_dir,
            "noise_dir": args.noise_dir,
            "model_path": args.model_path,
            "confidence_threshold": args.confidence,
            "fp_confidence": args.fp_confidence,
        },
        "summary": {
            "total_samples": len(samples),
            "false_negatives": len(results["false_negatives"]),
            "false_positives": len(results["false_positives"]),
            "true_positives": len(results["true_positives"]),
            "true_negatives": len(results["true_negatives"]),
        },
        "false_negatives": [
            {"file": r["file"], "confidence": r["confidence"], "prob_frog": r["prob_frog"]}
            for r in sorted(results["false_negatives"], key=lambda x: x["confidence"], reverse=True)
        ],
        "false_positives": [
            {"file": r["file"], "confidence": r["confidence"], "prob_frog": r["prob_frog"]}
            for r in sorted(results["false_positives"], key=lambda x: x["confidence"], reverse=True)
        ],
    }

    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport saved to: {report_path}")

    print(f"\n{'=' * 60}")
    print("Cleanup complete!")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
