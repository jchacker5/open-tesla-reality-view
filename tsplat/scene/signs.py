"""Roadside panels from colour blobs in the front camera, placed as vertical textured planes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from .geometry import basis_at, frames

PALETTE = (
    ("warning", (20, 80), (0.35, 1.0), (0.35, 1.0)),  # hue, sat, val ranges
    ("green", (80, 160), (0.30, 1.0), (0.25, 1.0)),
    ("blue", (190, 250), (0.30, 1.0), (0.25, 1.0)),
    ("red", (0, 15), (0.45, 1.0), (0.35, 1.0)),
    ("regulatory", (0, 360), (0.0, 0.25), (0.55, 1.0)),
)


def _hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = rgb[:, :, 0] / 255, rgb[:, :, 1] / 255, rgb[:, :, 2] / 255
    mx, mn = np.maximum(np.maximum(r, g), b), np.minimum(np.minimum(r, g), b)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    hue = np.zeros_like(mx)
    d = np.maximum(mx - mn, 1e-6)
    mask_r, mask_g, mask_b = mx == r, mx == g, mx == b
    hue[mask_r] = np.mod((g - b)[mask_r] / d[mask_r], 6)
    hue[mask_g] = (b - r)[mask_g] / d[mask_g] + 2
    hue[mask_b] = (r - g)[mask_b] / d[mask_b] + 4
    return hue * 60, sat, mx


def panels(rgb: np.ndarray, min_area: int = 40) -> list[dict]:
    hue, sat, val = _hsv(rgb)
    h, w = rgb.shape[:2]
    found = []
    for kind, (h0, h1), (s0, s1), (v0, v1) in PALETTE:
        m = (sat >= s0) & (sat <= s1) & (val >= v0) & (val <= v1)
        m &= ((hue >= h0) & (hue <= h1)) if h0 < h1 else ((hue >= h0) | (hue <= h1))
        lab, n = ndi.label(m)
        for i in range(1, n + 1):
            ys, xs = np.nonzero(lab == i)
            if len(xs) < min_area:
                continue
            x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
            bw, bh = x1 - x0 + 1, y1 - y0 + 1
            if bw < 8 or bh < 8 or bw > 0.45 * w or bh > 0.5 * h:
                continue
            aspect = bw / bh
            diamond = bool(0.7 < aspect < 1.4 and kind == "warning")
            if not diamond and not (0.4 < aspect < 2.4):
                continue
            found.append(
                {
                    "kind": kind,
                    "diamond": diamond,
                    "box": [float(x0 / w), float(y0 / h), float(x1 / w), float(y1 / h)],
                    "area": int(len(xs)),
                }
            )
    found.sort(key=lambda a: -a["area"])
    return found[:8]


def write(work: Path, path: dict) -> dict:
    images = sorted((work / "images" / "front").glob("*.jpg"))
    t, pos, fwd, ego = frames(path)
    right, f = basis_at(ego, fwd)
    votes: list[dict] = []
    crops = []
    for i, img in enumerate(images[: min(len(images), len(pos))]):
        im = Image.open(img).convert("RGB")
        rgb = np.asarray(im)
        for p in panels(rgb):
            votes.append({**p, "i": i})
            x0, y0, x1, y1 = p["box"]
            W, H = im.size
            crop = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H))).resize((64, 64))
            crops.append(crop)
    clustered: list[dict] = []
    for v in votes:
        placed = False
        for c in clustered:
            if c["kind"] == v["kind"] and abs(c["box"][0] - v["box"][0]) < 0.08:
                c["n"] += 1
                placed = True
                break
        if not placed:
            clustered.append({**v, "n": 1})
    signs = []
    vd = work / "viewer" / "signs"
    for k, c in enumerate(clustered):
        if c["n"] < 1:
            continue
        i = min(int(c["i"]), len(pos) - 1)
        x0, y0, x1, y1 = c["box"]
        dist = float(np.clip(14 / max(x1 - x0, 0.04), 8, 40)) / ego.mpu
        p = pos[i] + f[i] * dist + right[i] * (((x0 + x1) / 2 - 0.5) * dist * 0.9) + ego.up * (1.6 / ego.mpu)
        size = [max(0.6, (x1 - x0) * dist * 0.7), max(0.6, (y1 - y0) * dist * 0.7)]
        tex = f"signs/{k}.png"
        if crops:
            vd.mkdir(parents=True, exist_ok=True)
            crops[min(k, len(crops) - 1)].save(work / "viewer" / tex)
        signs.append(
            {
                "kind": c["kind"],
                "diamond": c["diamond"],
                "p": np.asarray(p).round(4).tolist(),
                "normal": (-f[i]).round(4).tolist(),
                "size": [round(size[0], 3), round(size[1], 3)],
                "texture": tex if crops else None,
            }
        )
    payload = {"signs": signs}
    if signs:
        (work / "viewer" / "signs.json").write_text(json.dumps(payload))
    return {"signs": len(signs), "observations": len(votes)}
