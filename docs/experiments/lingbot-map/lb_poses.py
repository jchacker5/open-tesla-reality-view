"""A/B arm: replace COLMAP's per-frame poses with LingBot-Map's front-camera trajectory, keep everything else.

Kept from the COLMAP run (per-car constants): camera intrinsics + distortion, the rig (cam_from_rig of every
camera relative to the front camera). Replaced: the rig pose of every frame, from LingBot-Map's front stream,
Sim3-aligned to COLMAP's front centres on the frames both have (so both arms live in the same world frame).
Result: every frame of every camera gets a pose, not only the ones COLMAP registered.
Points: LingBot front depth only (confident, non-sky), in the same frame.

Usage: lb_poses.py <colmap_txt_dir> <front.npz> <src_work> <out_model_dir>
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from tsplat import holdout

col, npz, src, out = (Path(p) for p in sys.argv[1:5])
out.mkdir(parents=True, exist_ok=True)


def rows(name):
    return [ln.split() for ln in (col / name).read_text().splitlines() if ln and not ln.startswith("#")]


def qt(q, t):
    """COLMAP (qw qx qy qz, t) -> 4x4."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    T[:3, 3] = t
    return T


# rig: camera id -> cam_from_rig (ref sensor = identity)
r = rows("rigs.txt")[0]
ref = int(r[3])
cam_from_rig = {ref: np.eye(4)}
k = 4
while k < len(r):
    cid = int(r[k + 1])
    cam_from_rig[cid] = qt([float(v) for v in r[k + 3 : k + 7]], [float(v) for v in r[k + 7 : k + 10]])
    k += 10

imgs = rows("images.txt")  # pose lines have exactly 10 fields; POINTS2D lines have 3k (or none)
imgs = [p for p in imgs if len(p) == 10]
cam_of = {p[9].split("/")[0]: int(p[8]) for p in imgs}
ref_cam = [c for c, i in cam_of.items() if i == ref][0]
col_front = {
    int(Path(p[9]).stem): qt([float(v) for v in p[1:5]], [float(v) for v in p[5:8]]) for p in imgs if int(p[8]) == ref
}

# LingBot front stream -> c2w, Sim3-aligned (Umeyama) to COLMAP front centres
z = np.load(npz)
w2c = z["w2c"]
n = len(w2c)
c2w = np.tile(np.eye(4), (n, 1, 1))
c2w[:, :3, :3] = w2c[:, :, :3].transpose(0, 2, 1)
c2w[:, :3, 3] = -np.einsum("nji,nj->ni", w2c[:, :, :3], w2c[:, :, 3])
idx = sorted(col_front)
A = c2w[idx, :3, 3]
B = np.array([np.linalg.inv(col_front[i])[:3, 3] for i in idx])


def umeyama(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, D, Vt = np.linalg.svd((B - mb).T @ (A - ma) / len(A))
    Sg = np.eye(3)
    Sg[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ Sg @ Vt
    s = np.trace(np.diag(D) @ Sg) / (A - ma).var(0).sum()
    return s, R, mb - s * R @ ma


# COLMAP's front track can break into disconnected pieces; align on the largest consistent subset
# (RANSAC over 3-frame Sim3 hypotheses, inliers within 5% of the COLMAP path length)
path = np.linalg.norm(np.diff(B, axis=0), axis=1).sum()
rng = np.random.default_rng(0)
best = np.ones(len(A), bool)
best_n = 0
for _ in range(2000):
    pick = rng.choice(len(A), 3, replace=False)
    s, R, t = umeyama(A[pick], B[pick])
    inl = np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1) < 0.05 * path
    if inl.sum() > best_n:
        best, best_n = inl, inl.sum()
s, R, t = umeyama(A[best], B[best])
err = np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1)
print(
    f"Sim3 on {best.sum()}/{len(idx)} front frames: inlier rmse {np.sqrt((err[best] ** 2).mean()):.3f} "
    f"({100 * np.sqrt((err[best] ** 2).mean()) / path:.2f}% of path); COLMAP frames off LingBot's track: "
    f"{[i for i, b in zip(idx, best, strict=True) if not b]}"
)


def aligned_front_w2c(i):
    T = np.eye(4)
    T[:3, :3] = R @ c2w[i, :3, :3]
    T[:3, 3] = s * R @ c2w[i, :3, 3] + t
    return np.linalg.inv(T)


# images: every camera x every frame on disk
id_of = {p[9]: int(p[0]) for p in imgs}
next_id = max(id_of.values()) + 1
lines = []
for cam, cid in sorted(cam_of.items()):
    for f in sorted((src / "images" / cam).glob("*.jpg")):
        i = int(f.stem)
        name = f"{cam}/{f.name}"
        iid = id_of.get(name)
        if iid is None:
            iid, next_id = next_id, next_id + 1
        W = cam_from_rig[cid] @ aligned_front_w2c(i)
        qx, qy, qz, qw = Rotation.from_matrix(W[:3, :3]).as_quat()
        lines += [f"{iid} {qw} {qx} {qy} {qz} {W[0, 3]} {W[1, 3]} {W[2, 3]} {cid} {name}", ""]
(out / "images.txt").write_text("\n".join(lines) + "\n")
(out / "cameras.txt").write_text((col / "cameras.txt").read_text())

# points: COLMAP's (no tracks) + LingBot front depth (excluding held-out and guard frames)
meta = json.loads((src / "meta.json").read_text()) if (src / "meta.json").is_file() else {}
split = (
    holdout.plan([f"{ref_cam}/{name}" for name in z["names"]], float(meta["fps"]), float(meta["dur"]))
    if meta.get("fps") and meta.get("dur")
    else holdout.Split()
)
pts = []  # COLMAP points dropped: part of its model is a misplaced second piece
H, Wd = z["pre_hw"]
for i in range(0, n, 3):
    if Path(str(z["names"][i])).stem in split.held:
        continue
    d, K = z["depth"][i], z["K"][i]
    v, u = np.mgrid[0:H:4, 0:Wd:4]
    zz = d[::4, ::4]
    X = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * zz, (v + 0.5 - K[1, 2]) / K[1, 1] * zz, zz], -1)
    ok = z["conf"][i][::4, ::4] > np.percentile(z["conf"][i], 60)
    sp = src / "sky" / ref_cam / f"{z['names'][i]}.png"
    if sp.exists():
        ok &= ~(np.asarray(Image.open(sp).convert("L").resize((Wd, H), Image.NEAREST))[::4, ::4] > 127)
    Xc = X[ok]
    near = np.linalg.norm(Xc, axis=1) < np.percentile(np.linalg.norm(Xc, axis=1), 90)
    Xw = (s * (R @ (c2w[i, :3, :3] @ Xc[near].T + c2w[i, :3, 3:4]))).T + t
    rgb = np.asarray(Image.open(src / "images" / ref_cam / str(z["names"][i])).convert("RGB").resize((Wd, H)))[
        ::4, ::4
    ][ok][near]
    pts.append(np.hstack([Xw, rgb]))
P = np.concatenate(pts)
(out / "points3D.txt").write_text(
    "\n".join(f"{j + 1} {p[0]} {p[1]} {p[2]} {int(p[3])} {int(p[4])} {int(p[5])} 0" for j, p in enumerate(P)) + "\n"
)
print(f"{len(lines) // 2} images ({len(id_of)} were registered by COLMAP), {len(P)} points -> {out}")
