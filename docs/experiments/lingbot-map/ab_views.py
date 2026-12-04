"""Per-view held-out PSNR/LPIPS for two otrv runs on the views both held out (same GT, same masks).
Run from the otrv checkout: uv run python ab_views.py work/ar work/lb out_dir"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tsplat import bench

a, b, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
lp = bench.lpips_model()


def renders(w):
    steps = json.loads((w / "recon_args.json").read_text())["steps"]
    return {p.stem: p for p in (w / "splat" / f"eval_{steps}").glob("*.png")}


ra, rb = renders(a), renders(b)
common = sorted(set(ra) & set(rb))
rows = []
for v in common:
    cam = v.rsplit("_", 1)[0]
    r = {"view": v}
    for tag, w, rr in (("A", a, ra), ("B", b, rb)):
        dense = bench.gt_root(w)
        pred_img = Image.open(rr[v]).convert("RGB")
        gt = (
            np.asarray(
                Image.open(bench._gt_image(dense, cam, v)).convert("RGB").resize(pred_img.size, Image.LANCZOS),
                np.float32,
            )
            / 255
        )
        pred = np.asarray(pred_img, np.float32) / 255
        keep, _ = bench._keep(dense, v, pred_img.size)
        r[f"psnr_{tag}"] = bench._psnr(pred, gt, keep)
        r[f"lpips_{tag}"] = float(lp(pred, gt)[keep].mean())
        if tag == "A":
            gt_img = Image.fromarray((gt * 255).astype(np.uint8))
        r[f"img_{tag}"] = pred_img
    W, H = r["img_A"].size
    strip = Image.new("RGB", (W * 3, H))
    for k, im in enumerate((gt_img, r.pop("img_A"), r.pop("img_B"))):
        strip.paste(im, (k * W, 0))
    strip.save(out / f"{v}.jpg", quality=90)
    rows.append(r)
for k in ("psnr_A", "psnr_B", "lpips_A", "lpips_B"):
    print(k, round(float(np.mean([r[k] for r in rows])), 3))
print("views", len(rows), "| B better LPIPS on", sum(r["lpips_B"] < r["lpips_A"] for r in rows))
for r in rows:
    print(
        f"{r['view']:22s} PSNR {r['psnr_A']:.2f} -> {r['psnr_B']:.2f}   LPIPS {r['lpips_A']:.3f} -> {r['lpips_B']:.3f}"
    )
with open(out / "ab.json", "w") as fp:
    json.dump(rows, fp, indent=1)
