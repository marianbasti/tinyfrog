#!/usr/bin/env python3
"""Process noise folder only."""
import sys
from pathlib import Path
import torch
import torchaudio

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.preprocessing import process_audio_file
import multiprocessing
from functools import partial

noise_dir = 'tinyfrog/data/Etiqueas_NOISE_depurado/NOISE_2248audios'
output_dir = Path('tinyfrog/data/chunks/noise')
output_dir.mkdir(parents=True, exist_ok=True)

print(f"Processing noise from {noise_dir}...")
audio_files = list(Path(noise_dir).rglob("*.wav"))
print(f"Found {len(audio_files)} files")

# Process in parallel
with multiprocessing.Pool(processes=8) as pool:
    func = partial(process_audio_file, data_dir=Path(noise_dir), output_dir=output_dir, 
                   chunk_len=4.0, overlap=0.0)
    pool.map(func, audio_files)

print(f"Done! Check {output_dir}")