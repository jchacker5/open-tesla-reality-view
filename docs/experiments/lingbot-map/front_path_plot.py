"""Top-view plot of the front-camera path: COLMAP centres vs LingBot-Map, RANSAC Sim3-aligned as in lb_poses.py.

Usage: front_path_plot.py <colmap_txt_dir> <front.npz> <out.png>"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

col, npz, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
rows = [ln.split() for ln in (col / "images.txt").read_text().splitlines() if ln and not ln.startswith("#")]
rows = [p for p in rows if len(p) == 10 and p[9].startswith("front/")]


def c(p):
    q = [float(v) for v in p[1:5]]
    t = np.array([float(v) for v in p[5:8]])
    R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
    return -R.T @ t


colf = {int(Path(p[9]).stem): c(p) for p in rows}
z = np.load(npz)
w = z["w2c"]
C = -np.einsum("nji,nj->ni", w[:, :, :3], w[:, :, 3])
idx = sorted(colf)
A = C[idx]
B = np.array([colf[i] for i in idx])


def um(A, B):
    ma, mb = A.mean(0), B.mean(0)
    U, D, Vt = np.linalg.svd((B - mb).T @ (A - ma) / len(A))
    S = np.eye(3)
    S[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (A - ma).var(0).sum()
    return s, R, mb - s * R @ ma


path = np.linalg.norm(np.diff(B, axis=0), axis=1).sum()
rng = np.random.default_rng(0)
best = None
bn = 0
for _ in range(2000):
    k = rng.choice(len(A), 3, replace=False)
    s, R, t = um(A[k], B[k])
    inl = np.linalg.norm((s * (R @ A.T)).T + t - B, axis=1) < 0.05 * path
    if inl.sum() > bn:
        best, bn = inl, inl.sum()
s, R, t = um(A[best], B[best])
L = (s * (R @ C.T)).T + t
# plot in the road plane: PCA of COLMAP centres
m = B.mean(0)
_, _, V = np.linalg.svd(B - m)


def P(X):
    return (X - m) @ V[:2].T


b, lb = P(B), P(L)
fig, ax = plt.subplots(figsize=(9, 3.4), dpi=130)
ax.plot(lb[:, 0], lb[:, 1], "-", c="#d62728", lw=2, label="LingBot-Map front camera (all 120 frames)")
ax.plot(b[:, 0], b[:, 1], "o", c="#1f77b4", ms=3.5, label=f"COLMAP front camera ({len(idx)} registered frames)")
ax.plot(
    b[best][:, 0], b[best][:, 1], "o", mfc="none", mec="k", ms=7, mew=0.6, label=f"frames used for alignment ({bn})"
)
ax.set_aspect("equal")
ax.set_xticks([])
ax.set_yticks([])
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=8, frameon=False)
ax.set_title(
    "Front-camera path, top view: the two agree for frames 0-40, then disagree (neither is ground truth)", fontsize=10
)
fig.tight_layout()
fig.savefig(out, bbox_inches="tight")
print(bn, len(idx))
