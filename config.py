#!/usr/bin/env python3
"""
Configuration file for TinyFrog Embedding Generation

This file provides predefined configurations for different use cases.
"""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class BaseConfiguration:
    """Base configuration for embedding generation"""

    source_dir: str = "/mnt/inibioma"
    output_dir: str = "/mnt/inibioma/embeddings_output"
    audio_extensions: List[str] = None
    target_sample_rate: int = 16000
    device: str = "cuda" if __import__("torch").cuda.is_available() else "cpu"

    segment_duration_seconds: int = 10
    overlap_duration_seconds: int = 5
    aggregate_embeddings: bool = True
    aggregation_method: str = "mean"

    batch_size: int = 32 if __import__("torch").cuda.is_available() else 8
    num_workers: int = 4 if __import__("torch").cuda.is_available() else 2
    max_concurrent_files: int = 8

    verbose: bool = True


def get_default_config() -> BaseConfiguration:
    """Get default configuration"""
    return BaseConfiguration()


def get_large_scale_config() -> BaseConfiguration:
    """
    Configuration optimized for processing large volumes of data (~250k files)
    with focus on efficiency and memory management.
    """
    import torch

    return BaseConfiguration(
        source_dir="/mnt/inibioma",
        output_dir="/mnt/inibioma/embeddings_output_large_scale",
        batch_size=64 if torch.cuda.is_available() else 16,
        num_workers=8 if torch.cuda.is_available() else 4,
        max_concurrent_files=12 if torch.cuda.is_available() else 6,
        verbose=True,
    )


def get_segment_only_config() -> BaseConfiguration:
    """
    Configuration to generate embeddings for each segment separately
    (not aggregated). Useful for detailed analysis.
    """
    import torch

    return BaseConfiguration(
        source_dir="/mnt/inibioma",
        output_dir="/mnt/inibioma/embeddings_output_segment_only",
        aggregate_embeddings=False,
        aggregation_method="none",
        batch_size=8,
        num_workers=2,
        max_concurrent_files=4,
        verbose=True,
    )


def get_fast_processing_config() -> BaseConfiguration:
    """
    Fast processing configuration with minimal overlap
    """
    import torch

    return BaseConfiguration(
        source_dir="/mnt/inibioma",
        output_dir="/mnt/inibioma/embeddings_output_fast",
        segment_duration_seconds=10,
        overlap_duration_seconds=2,
        aggregate_embeddings=True,
        aggregation_method="mean",
        batch_size=100 if torch.cuda.is_available() else 32,
        num_workers=2,
        max_concurrent_files=16,
        verbose=False,
    )


def get_detailed_processing_config() -> BaseConfiguration:
    """
    Extended processing configuration with more overlap
    """
    import torch

    return BaseConfiguration(
        source_dir="/mnt/inibioma",
        output_dir="/mnt/inibioma/embeddings_output_detailed",
        segment_duration_seconds=10,
        overlap_duration_seconds=7,
        aggregate_embeddings=True,
        aggregation_method="mean",
        batch_size=16,
        num_workers=4,
        max_concurrent_files=6,
        verbose=True,
        audio_extensions=["*.wav", "*.mp3", "*.flac"],
    )


def get_custom_config(
    source_dir: str,
    output_dir: str,
    segment_duration: int = 10,
    overlap_duration: int = 5,
    aggregate: bool = True,
    aggregation_method: str = "mean",
    device: Optional[str] = None,
) -> BaseConfiguration:
    """
    Create a custom configuration

    Args:
        source_dir: Directory containing audio files
        output_dir: Output directory for embeddings
        segment_duration: Segment duration in seconds (default: 10)
        overlap_duration: Overlap between segments in seconds (default: 5)
        aggregate: Whether to aggregate embeddings (default: True)
        aggregation_method: Mean, max, or min (default: "mean")
        device: Device to use (None for auto-detect)

    Returns:
        Custom Configuration object
    """
    import torch

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    return BaseConfiguration(
        source_dir=source_dir,
        output_dir=output_dir,
        segment_duration_seconds=segment_duration,
        overlap_duration_seconds=overlap_duration,
        aggregate_embeddings=aggregate,
        aggregation_method=aggregation_method,
        device=device,
        batch_size=32 if device == "cuda" else 8,
        num_workers=4 if device == "cuda" else 2,
        max_concurrent_files=8 if device == "cuda" else 4,
        verbose=True,
    )


def print_config(config: BaseConfiguration, title: str = "Configuration"):
    """Print configuration details"""
    print(f"\n{'=' * 60}")
    print(f"{title}")
    print("=" * 60)
    print(f"📁 Source: {config.source_dir}")
    print(f"💾 Output: {config.output_dir}")
    print(f"🎯 Device: {config.device}")
    print(f"📏 Segment duration: {config.segment_duration_seconds}s")
    print(f"ㅤ  Overlap: {config.overlap_duration_seconds}s")
    print(f"📊 Aggregate: {config.aggregate_embeddings}")
    print(f"ㅤ  Method: {config.aggregation_method}")
    print(f"🎯 Batch size: {config.batch_size}")
    print(f"🎯 Workers: {config.num_workers}")
    print(f"🎯 Concurrent files: {config.max_concurrent_files}")
    print(f"📈 Verbose: {config.verbose}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    print("Configuration available:")
    print("1. Default configuration")
    print("2. Large scale (~250k files)")
    print("3. Segment only (no aggregation)")
    print("4. Fast processing (minimal overlap)")
    print("5. Detailed processing (extended overlap)")
    print("6. Custom configuration")

    config = get_default_config()
    print_config(config, "Default Configuration")
