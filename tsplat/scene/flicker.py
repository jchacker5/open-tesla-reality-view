"""Temporal stability (frame-flicker) check on a rendered PNG sequence.

Reports mean / p95 absolute frame-to-frame difference and a unitless flicker index.
No third-party renderer: this is a clean-room metric over whatever frames you pass it
(`otrv render` output, or any RGB sequence).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_frames(folder: Path, pattern: str = "*.png") -> list[np.ndarray]:
    paths = sorted(folder.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no frames matching {pattern} in {folder}")
    return [np.asarray(Image.open(p).convert("RGB"), np.float32) for p in paths]


def score(frames: list[np.ndarray]) -> dict:
    if len(frames) < 2:
        raise ValueError("flicker check needs at least two frames")
    diffs = []
    for a, b in zip(frames, frames[1:], strict=False):
        if a.shape != b.shape:
            raise ValueError("all frames must share a shape")
        diffs.append(float(np.mean(np.abs(a - b))))
    arr = np.array(diffs)
    mean = float(arr.mean())
    return {
        "n": len(frames),
        "pairs": len(diffs),
        "mae": [round(x, 4) for x in diffs],
        "mean": round(mean, 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(arr.max()), 4),
        "flicker": round(mean / 255.0, 6),
    }


def run(folder: Path, pattern: str = "*.png") -> dict:
    frames = load_frames(folder, pattern)
    result = score(frames)
    result["folder"] = str(folder)
    print(
        f"flicker: {result['pairs']} pairs  mean {result['mean']:.2f}  "
        f"p95 {result['p95']:.2f}  index {result['flicker']:.4f}  ({folder})"
    )
    return result
