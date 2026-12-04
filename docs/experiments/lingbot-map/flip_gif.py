"""GIF: each held-out view flips Real -> run A -> run B, labelled, with its LPIPS and PSNR.

Usage: flip_gif.py <ab_views_out_dir> <out.gif> <view>... ; labels via FLIP_A / FLIP_B (default: the LingBot-Map A/B).
"""

import json
import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

d, out = Path(sys.argv[1]), sys.argv[2]
views = sys.argv[3:]
with open(d / "ab.json") as fp:
    ab = {r["view"]: r for r in json.load(fp)}
font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
frames, durs = [], []
for v in views:
    s = Image.open(d / f"{v}.jpg").convert("RGB")
    W = s.width // 3
    H = s.height
    r = ab[v]
    labels = [
        ("Real photo (held out)", ""),
        (os.environ.get("FLIP_A", "COLMAP poses (current)"), f"LPIPS {r['lpips_A']:.3f}  PSNR {r['psnr_A']:.1f} dB"),
        (os.environ.get("FLIP_B", "LingBot-Map poses"), f"LPIPS {r['lpips_B']:.3f}  PSNR {r['psnr_B']:.1f} dB"),
    ]
    for k, (t, m) in enumerate(labels):
        c = s.crop((k * W, 0, (k + 1) * W, H))
        c = c.resize((800, round(H * 800 / W)), Image.LANCZOS)
        f = Image.new("RGB", (800, 560))
        f.paste(c, (0, (560 - c.height) // 2))
        dr = ImageDraw.Draw(f, "RGBA")
        dr.rectangle((0, 0, f.width, 58 if m else 34), fill=(0, 0, 0, 170))
        dr.text((10, 6), f"{t}  ·  {v}", font=font, fill="white")
        if m:
            dr.text((10, 34), m, font=small, fill=(255, 220, 120))
        frames.append(f)
        durs.append(1100)
frames[0].save(out, save_all=True, append_images=frames[1:], duration=durs, loop=0, optimize=False, disposal=1)
print(out, frames[0].size, len(frames))
