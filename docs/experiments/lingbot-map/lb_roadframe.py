"""Per camera stream: rotation from the road frame (up = road normal from LingBot depth, fwd = travel)."""

import numpy as np
from PIL import Image


def road_frame(S, src, cam, rng=None):
    rng = rng or np.random.default_rng(0)
    w2c = S["w2c"]
    n = len(w2c)
    H, W = S["pre_hw"]
    ups, dirs = [], []
    C = -np.einsum("nji,nj->ni", w2c[:, :, :3], w2c[:, :, 3])
    for i in range(0, n, 3):
        d, K = S["depth"][i], S["K"][i]
        v, u = np.mgrid[0:H:2, 0:W:2]
        z = d[::2, ::2]
        X = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0] * z, (v + 0.5 - K[1, 2]) / K[1, 1] * z, z], -1)
        sel = v > 0.6 * H
        mp = src / "masks" / cam / f"{S['names'][i]}.png"
        if mp.exists():  # masks are white where the image is usable (ego car black)
            m = np.asarray(Image.open(mp).convert("L").resize((W, H), Image.NEAREST))[::2, ::2] > 127
            sel &= m
        P = X[sel]
        if len(P) < 200:
            continue
        best, bn = None, 0
        tol = 0.02 * np.median(np.linalg.norm(P, axis=1))
        for _ in range(200):
            a, b, c = P[rng.choice(len(P), 3, replace=False)]
            nv = np.cross(b - a, c - a)
            nn = np.linalg.norm(nv)
            if nn < 1e-9:
                continue
            nv /= nn
            k = int((np.abs((P - a) @ nv) < tol).sum())
            if k > bn:
                best, bn = (nv, a), k
        nv, a = best
        if nv @ (-a) < 0:
            nv = -nv  # normal points from road towards the camera (up)
        if bn > 0.3 * len(P):
            ups.append(nv)
        if i + 3 < n:
            R = w2c[i][:, :3]
            dv = R @ (C[i + 3] - C[i])
            dirs.append(dv / (np.linalg.norm(dv) + 1e-12))
    up = np.median(ups, 0)
    up /= np.linalg.norm(up)
    fwd = np.median(dirs, 0)
    fwd -= (fwd @ up) * up
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    # camera-from-road rotation: columns are the road axes (right, -up, fwd) in camera coords (y down)
    return np.stack([right, -up, fwd], 1), len(ups)
