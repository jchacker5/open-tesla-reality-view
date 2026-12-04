"""Build an otrv dense_base/ (COLMAP TXT model + images + sky/mover masks) from LingBot-Map poses.

Each Tesla camera was run through LingBot-Map as its own monocular stream (lb_infer.py), so every stream
has its own world frame and scale. The front stream is the reference: the rig pose at time t is the
front camera pose. Every other camera c is placed with a fixed cam_from_rig transform:
  rotation    hand-eye solve (Kabsch) from stream c's own motion vs the front's: the rotation axis of
              each relative motion and the direction of travel, both seen in camera coordinates
  translation the rig's nominal lever arm in metres (rig_config.json) x units-per-metre, where
              units-per-metre comes from the front camera's height above the road (CAM_HEIGHT_M)
Intrinsics: per camera, median of LingBot's per-frame pinhole estimate, mapped back to source pixels.
Points: high-confidence, non-sky depth from every stream, scaled into the front stream's units.

Usage: lb_to_colmap.py <src_work> <npz_dir> <out_work>
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

CAM_HEIGHT_M = 1.4
CAMS = ["front", "back", "left_pillar", "right_pillar", "left_repeater", "right_repeater"]

src, npz_dir, out = (Path(p) for p in sys.argv[1:4])
rig = {c["image_prefix"].rstrip("/"): c for c in json.loads((src / "rig_config.json").read_text())[0]["cameras"]}
S = {c: dict(np.load(npz_dir / f"{c}.npz")) for c in CAMS}


def c2w(w2c):
    T = np.tile(np.eye(4), (len(w2c), 1, 1))
    R, t = w2c[:, :, :3], w2c[:, :, 3]
    T[:, :3, :3] = R.transpose(0, 2, 1)
    T[:, :3, 3] = -np.einsum("nji,nj->ni", R, t)
    return T


P = {c: c2w(S[c]["w2c"]) for c in CAMS}
pre_h, pre_w = S["front"]["pre_hw"]
src_w, src_h = S["front"]["src_wh"]
sx, sy = pre_w / src_w, pre_h / src_h


def unproject(c, i, stride=1):
    d, K = S[c]["depth"][i], S[c]["K"][i]
    v, u = np.mgrid[0:pre_h:stride, 0:pre_w:stride]
    z = d[::stride, ::stride]
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * z
    y = (v + 0.5 - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], -1), u, v


# --- metric scale from the front camera's height over the road ahead (camera y points down) ---
heights = []
for i in range(0, len(P["front"]), 4):
    X, u, v = unproject("front", i, 2)
    road = (v > 0.8 * pre_h) & (np.abs(u - pre_w / 2) < 0.2 * pre_w)
    heights.append(np.median(X[road][:, 1]))
units_per_m = float(np.median(heights)) / CAM_HEIGHT_M


def path_len(T):
    return float(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum())


L_front = path_len(P["front"])
print(f"front path {L_front / units_per_m:.1f} m (height-scaled), units/m {units_per_m:.4f}")


def axis_dir(Ts, k=6):
    """Per frame pair: the relative rotation axis (camera coords) and the travel direction."""
    axes, dirs = [], []
    for i in range(len(Ts) - k):
        R0, R1 = Ts[i][:3, :3], Ts[i + k][:3, :3]
        rv = Rotation.from_matrix(R0.T @ R1).as_rotvec()
        axes.append(rv)  # magnitude = angle: turns get weight, straight driving ~0
        d = R0.T @ (Ts[i + k][:3, 3] - Ts[i][:3, 3])
        dirs.append(d / (np.linalg.norm(d) + 1e-12))
    return np.array(axes), np.array(dirs)


a_f, d_f = axis_dir(P["front"])
cam_from_rig, scale_to_front = {"front": np.eye(4)}, {"front": 1.0}
for c in CAMS[1:]:
    a_c, d_c = axis_dir(P[c])
    # Kabsch: find R with R @ (front vectors) ~ (cam vectors); the rotation axis is weighted by angle*10
    A = np.concatenate([a_f * 10, d_f])
    B = np.concatenate([a_c * 10, d_c])
    U, _, Vt = np.linalg.svd(B.T @ A)
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    q = rig[c]["cam_from_rig_rotation"]  # COLMAP order w, x, y, z
    R_nom = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    dev = np.degrees(Rotation.from_matrix(R @ R_nom.T).magnitude())
    if dev > 20:
        print(f"{c}: hand-eye rotation {dev:.0f} deg from nominal -> keep nominal")
        R = R_nom
    else:
        print(f"{c}: hand-eye rotation refines nominal by {dev:.1f} deg")
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.array(rig[c]["cam_from_rig_translation"]) * units_per_m
    cam_from_rig[c] = T
    scale_to_front[c] = L_front / path_len(P[c])
    print(f"{c}: depth scale to front units x{scale_to_front[c]:.3f}")

# --- layout ---
base = out / "dense_base"
shutil.rmtree(base, ignore_errors=True)
(base / "sparse").mkdir(parents=True)
(base / "sky").mkdir()
(base / "images" / "masks").mkdir(parents=True)


def binarise(p_in, p_out):
    a = np.asarray(Image.open(p_in).convert("L"))
    Image.fromarray(np.where(a > 127, 255, 0).astype(np.uint8)).save(p_out)


cams_txt, imgs_txt, pts, cols = [], [], [], []
img_id = 0
for cid, c in enumerate(CAMS, 1):
    K = np.median(S[c]["K"], axis=0)
    fx, fy, cx, cy = K[0, 0] / sx, K[1, 1] / sy, K[0, 2] / sx, K[1, 2] / sy
    cams_txt.append(f"{cid} PINHOLE {src_w} {src_h} {fx} {fy} {cx} {cy}")
    (base / "images" / c).mkdir()
    rig_from_cam = np.linalg.inv(cam_from_rig[c])
    for i, name in enumerate(S[c]["names"]):
        stem = f"{c}_{Path(str(name)).stem}"
        shutil.copy(src / "images" / c / str(name), base / "images" / c / f"{stem}.jpg")
        for msrc, mdst in (
            (src / "sky" / c / f"{name}.png", base / "sky" / f"{stem}.png"),
            (src / "masks" / c / f"{name}.png", base / "images" / "masks" / f"{stem}.png"),
        ):
            if msrc.exists():
                binarise(msrc, mdst)
        Tw = P["front"][i] @ rig_from_cam  # camera c to front-stream world
        w2c = np.linalg.inv(Tw)
        qx, qy, qz, qw = Rotation.from_matrix(w2c[:3, :3]).as_quat()
        t = w2c[:3, 3]
        img_id += 1
        imgs_txt += [f"{img_id} {qw} {qx} {qy} {qz} {t[0]} {t[1]} {t[2]} {cid} {c}/{stem}.jpg", ""]
        if i % 3 == 0:  # points: every 3rd frame, confident, not sky, within 60 m
            X, u, v = unproject(c, i, 4)
            conf = S[c]["conf"][i][::4, ::4]
            ok = conf > np.percentile(S[c]["conf"][i], 60)
            skyp = src / "sky" / c / f"{name}.png"
            if skyp.exists():
                sky = np.asarray(Image.open(skyp).convert("L").resize((pre_w, pre_h), Image.NEAREST))[::4, ::4] > 127
                ok &= ~sky
            Xs = X[ok] * scale_to_front[c]
            ok2 = np.linalg.norm(Xs, axis=1) < 60 * units_per_m
            Xs = Xs[ok2]
            pts.append(Xs @ Tw[:3, :3].T + Tw[:3, 3])
            rgb = np.asarray(Image.open(src / "images" / c / str(name)).convert("RGB").resize((pre_w, pre_h)))
            cols.append(rgb[::4, ::4][ok][ok2])

pts, cols = np.concatenate(pts), np.concatenate(cols)
(base / "sparse" / "cameras.txt").write_text("\n".join(cams_txt) + "\n")
(base / "sparse" / "images.txt").write_text("\n".join(imgs_txt) + "\n")
(base / "sparse" / "points3D.txt").write_text(
    "\n".join(
        f"{k + 1} {p[0]} {p[1]} {p[2]} {r} {g} {b} 0" for k, (p, (r, g, b)) in enumerate(zip(pts, cols, strict=True))
    )
    + "\n"
)
print(f"{img_id} images, {len(pts)} points -> {base}")
