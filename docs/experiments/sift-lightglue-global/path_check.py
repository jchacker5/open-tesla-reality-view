"""Top view of every camera path in one or more COLMAP TXT models, with the front step-size spread.

Usage: path_check.py <model_txt_dir>... <out.png>"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

fig, axs = plt.subplots(1, len(sys.argv) - 2, figsize=(6 * (len(sys.argv) - 2), 5))
for ax, d in zip(np.atleast_1d(axs), sys.argv[1:-1], strict=True):
    rows = [ln.split() for ln in (Path(d) / "images.txt").read_text().splitlines() if ln and not ln.startswith("#")]
    rows = [r for r in rows if len(r) == 10]
    cams = {}
    for r in rows:
        q = [float(v) for v in r[1:5]]
        t = np.array([float(v) for v in r[5:8]])
        R = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        cams.setdefault(r[9].split("/")[0], []).append((int(Path(r[9]).stem), -R.T @ t))
    allc = np.array([c for v in cams.values() for _, c in v])
    m = allc.mean(0)
    _, _, V = np.linalg.svd(allc - m)
    for cam, v in sorted(cams.items()):
        v.sort()
        P = (np.array([c for _, c in v]) - m) @ V[:2].T
        ax.plot(P[:, 0], P[:, 1], ".-", ms=3, lw=0.6, label=f"{cam} ({len(v)})")
    f = sorted(cams["front"])
    C = np.array([c for _, c in f])
    st = np.linalg.norm(np.diff(C, axis=0), axis=1)
    ax.set_title(
        f"{d.split('/')[-1]}: front step median {np.median(st):.3f} max/med {st.max() / np.median(st):.1f}", fontsize=9
    )
    ax.set_aspect("equal")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(sys.argv[-1], dpi=110)
