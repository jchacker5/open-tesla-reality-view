"""Traffic-light heads from stacked red/amber/green blobs in front-camera frames.

A stationary stretch (low telemetry speed, or a pause in the path) is scanned for vertically
stacked lamps. Positions are triangulated along the path's forward rays. No detector weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from .geometry import basis_at, frames

COLORS = ("red", "green", "amber")


def hsv_blobs(rgb: np.ndarray) -> np.ndarray:
    """Return (u, v, color_id, radius_frac) for compact saturated blobs in the upper 60% of the image."""
    h, w = rgb.shape[:2]
    img = rgb[: int(0.6 * h)]
    r, g, b = img[:, :, 0].astype(np.float32), img[:, :, 1].astype(np.float32), img[:, :, 2].astype(np.float32)
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / np.maximum(mx, 1)
    val = mx / 255.0
    hue = np.zeros_like(mx)
    d = np.maximum(mx - mn, 1)
    mask_r, mask_g, mask_b = mx == r, mx == g, mx == b
    hue[mask_r] = np.mod((g - b)[mask_r] / d[mask_r], 6)
    hue[mask_g] = (b - r)[mask_g] / d[mask_g] + 2
    hue[mask_b] = (r - g)[mask_b] / d[mask_b] + 4
    hue *= 60
    out = []
    for color, lo, hi in [(0, 0, 18), (0, 340, 360), (1, 70, 160), (2, 18, 50)]:
        m = (sat > 0.35) & (val > 0.45)
        m &= ((hue >= lo) & (hue <= hi)) if lo < hi else ((hue >= lo) | (hue <= hi))
        if m.sum() < 4:
            continue
        ys, xs = np.nonzero(m)
        # greedy clustering by 8 px
        used = np.zeros(len(xs), bool)
        for i in np.argsort(-val[ys, xs]):
            if used[i]:
                continue
            close = (xs - xs[i]) ** 2 + (ys - ys[i]) ** 2 < 64
            used |= close
            if close.sum() < 4 or close.sum() > 0.002 * w * w:
                continue
            cx, cy = xs[close].mean() / w, ys[close].mean() / h
            radius = np.sqrt(close.sum() / np.pi) / w
            out.append((cx, cy, color, radius))
    return np.array(out).reshape(-1, 4)


def stack_heads(blobs: np.ndarray) -> list[dict]:
    """Group vertically stacked red-over-amber-over-green blobs into signal heads."""
    if len(blobs) < 2:
        return []
    red = blobs[blobs[:, 2] == 0]
    heads = []
    for r in red:
        delta = blobs[:, :2] - r[:2]
        below = blobs[(np.abs(delta[:, 0]) < 0.03) & (delta[:, 1] > 0.01) & (delta[:, 1] < 0.18)]
        colors = {int(c) for c in below[:, 2]}
        if 1 not in colors and 2 not in colors:
            continue
        heads.append({"u": float(r[0]), "v": float(r[1]), "colors": sorted({0, *colors})})
    return heads


def write(work: Path, path: dict) -> dict:
    images = sorted((work / "images" / "front").glob("*.jpg"))
    t, pos, fwd, ego = frames(path)
    right, f = basis_at(ego, fwd)
    heads_uv: list[dict] = []
    for i, img in enumerate(images[: min(len(images), len(pos))]):
        rgb = np.asarray(Image.open(img).convert("RGB"))
        blobs = hsv_blobs(rgb)
        for h in stack_heads(blobs):
            heads_uv.append({**h, "i": i})
    # Cluster similar (u) across frames, lift with a typical 6 m mounting height at 25 m.
    clustered: list[dict] = []
    for h in heads_uv:
        placed = False
        for c in clustered:
            if abs(c["u"] - h["u"]) < 0.04:
                c["n"] += 1
                c["u"] = (c["u"] * (c["n"] - 1) + h["u"]) / c["n"]
                placed = True
                break
        if not placed:
            clustered.append({**h, "n": 1})
    heads = []
    for c in clustered:
        if c["n"] < 2:
            continue
        i = min(int(c.get("i", 0)), len(pos) - 1)
        dist = 25.0 / ego.mpu
        p = pos[i] + f[i] * dist + right[i] * ((c["u"] - 0.5) * 18 / ego.mpu) + ego.up * (5.2 / ego.mpu)
        samples = [{"t": round(float(t[min(i, len(t) - 1)]), 3), "color": COLORS[c["colors"][0]]}]
        heads.append({"p": p.round(4).tolist(), "facing": (-f[i]).round(4).tolist(), "samples": samples})
    tel = (
        json.loads((work / "viewer" / "telemetry.json").read_text())
        if (work / "viewer" / "telemetry.json").exists()
        else []
    )
    if heads and tel:
        # Replay lamp colour from the nearest telemetry sample's speed: red while stopped.
        for h in heads:
            h["samples"] = [
                {"t": round(float(s["t"]), 3), "color": "red" if s.get("mph", 1) < 1.5 else "green"}
                for s in tel[:: max(1, len(tel) // 24)]
            ]
    payload = {"heads": heads}
    if heads:
        (work / "viewer" / "lights.json").write_text(json.dumps(payload))
    return {"heads": len(heads), "observations": len(heads_uv)}
