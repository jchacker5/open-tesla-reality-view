"""Fill gaps by distilling Difix-cleaned novel views back into training (the Difix3D+ idea, one round).

Usage (from an otrv checkout with `--extra enhance --extra native`):
  uv run python difix_distill.py <trained_work> <new_work> [--shift-m 1.0] [--every 3] [--check]

1. Read the trained splat (splat/splat_<steps>.ply, COLMAP frame) and the pristine poses (dense_base/).
2. For every `every`-th training frame (never a held-out or guard frame), move every camera of the rig
   sideways or up by `shift-m` metres (scale from viewer/path.json), and render the splat there.
3. Clean each render with NVIDIA Difix (non-commercial research licence; must be accepted).
4. Copy the work dir to <new_work> and add the cleaned views to dense_base/ as extra training images
   (<cam>/<cam>nv_<frame>.jpg, the ego mask of the real frame, plus "nothing rendered here" masked out).
Then `otrv recon <new_work> --skip-sfm --eval ...` trains on real + cleaned views and scores on the same
held-out real views.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tsplat import enhance, holdout

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("dst", type=Path)
ap.add_argument("--shift-m", type=float, default=1.0)
ap.add_argument("--every", type=int, default=3)
ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--check", action="store_true", help="only render a few real training views and report PSNR")
a = ap.parse_args()

import otrv_native  # noqa: E402

src, dst = a.src, a.dst
base = src / "dense_base"
meta = json.loads((src / "meta.json").read_text())
path = json.loads((src / "viewer" / "path.json").read_text())
units_per_m = 1.0 / path["metresPerUnit"]

cams = {}
for line in (base / "sparse" / "cameras.txt").read_text().splitlines():
    if line and not line.startswith("#"):
        cid, model, w, h, *p = line.split()
        assert model == "PINHOLE", model
        cams[int(cid)] = (int(w), int(h), *map(float, p))

poses = {}  # name -> (qvec, tvec, camera id)
body = [ln for ln in (base / "sparse" / "images.txt").read_text().splitlines() if not ln.startswith("#")]
for pose in body[0::2]:
    t = pose.split()
    if len(t) >= 10:
        poses[t[9]] = (list(map(float, t[1:5])), np.array(list(map(float, t[5:8]))), int(t[8]))

split = holdout.plan(list(poses), meta["fps"], meta["dur"])


def R_of(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


ply = src / "splat" / f"splat_{a.steps}.ply"
splats = otrv_native.load_splats(str(ply))
print(f"{len(splats):,} splats from {ply}")


def render(q, t, cid):
    w, h, fx, fy, cx, cy = cams[cid]
    cam = otrv_native.Camera.from_colmap(q, tuple(t), w, h, fx, fy, cx, cy)
    rgb, alpha, _ = otrv_native.render(splats, cam)
    return (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), alpha


if a.check:
    for name in sorted(poses)[::40][:6]:
        q, t, cid = poses[name]
        rgb, _ = render(q, t, cid)
        gt = np.asarray(Image.open(base / "images" / name).convert("RGB"), np.float32)
        mse = np.mean((rgb.astype(np.float32) - gt) ** 2)
        print(f"{name}: PSNR {10 * np.log10(255**2 / mse):.2f} dB (training view, should be high)")
    sys.exit()

# lateral and up axes from the front camera at each frame (shared by the whole rig at that moment)
front = {holdout.frame_index(n): n for n in poses if n.startswith("front/")}
held = split.held
todo = []
for name, (q, t, cid) in sorted(poses.items()):
    stem, idx = Path(name).stem, holdout.frame_index(name)
    if stem in held or idx % a.every or idx not in front:
        continue
    Rf = R_of(poses[front[idx]][0])
    right, up = Rf[0], -Rf[1]  # camera x = right, camera y = down (COLMAP), as world vectors
    k = (idx // a.every) % 3
    offset = (right if k == 0 else -right if k == 1 else up) * a.shift_m * units_per_m
    R = R_of(q)
    centre = -R.T @ t + offset
    todo.append((name, q, -R @ centre, cid))
print(f"{len(todo)} novel views ({a.shift_m} m shifts, every {a.every}th training frame)")

if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("splat", "eval.json", "metrics.json"))
raw_dir, clean_dir = dst / "_nv_raw", dst / "_nv_clean"
raw_dir.mkdir()
alphas = {}
for name, q, t, cid in todo:
    rgb, alpha = render(q, t, cid)
    stem = Path(name).stem
    Image.fromarray(rgb).save(raw_dir / f"{stem}.png")
    alphas[stem] = alpha

enhance.require_license(False)
model = enhance.Difix("difix")
enhance.enhance_frames(sorted(raw_dir.glob("*.png")), clean_dir, model)

lines = (dst / "dense_base" / "sparse" / "images.txt").read_text().rstrip("\n").split("\n")
next_id = max(int(p.split()[0]) for p in body[0::2] if len(p.split()) >= 10) + 1
masks = dst / "dense_base" / "images" / "masks"
for name, q, t, cid in todo:
    cam, stem = name.split("/")[0], Path(name).stem
    nv = f"{cam}nv_{holdout.frame_index(name):05d}"
    Image.open(clean_dir / f"{stem}.png").convert("RGB").save(
        dst / "dense_base" / "images" / cam / f"{nv}.jpg", quality=95
    )
    keep = alphas[stem] > 0.6
    m = masks / f"{stem}.png"
    if m.exists():
        keep &= np.asarray(Image.open(m).convert("L").resize(keep.shape[::-1], Image.NEAREST)) > 127
    Image.fromarray((keep * 255).astype(np.uint8)).save(masks / f"{nv}.png")
    lines += [" ".join([str(next_id), *map(repr, q), *map(repr, t.tolist()), str(cid), f"{cam}/{nv}.jpg"]), ""]
    next_id += 1
(dst / "dense_base" / "sparse" / "images.txt").write_text("\n".join(lines) + "\n")
shutil.rmtree(raw_dir)
print(f"added {len(todo)} cleaned novel views to {dst}/dense_base; cleaned renders kept in {clean_dir}")
