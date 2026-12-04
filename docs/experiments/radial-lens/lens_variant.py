"""Run otrv's default SfM on a copy of a prepped work dir, with a different COLMAP camera model.

Usage: uv run python lens_variant.py <src_work> <dst_work> <OPENCV|RADIAL|SIMPLE_RADIAL>
"""

import shutil
import subprocess
import sys
from pathlib import Path

from tsplat import recon

src, dst, model_name = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
shutil.rmtree(dst, ignore_errors=True)
dst.mkdir(parents=True)
for name in ("images", "masks", "sky", "viewer"):
    shutil.copytree(src / name, dst / name)
for name in ("rig_config.json", "meta.json", "sky.json"):
    shutil.copy(src / name, dst / name)
have = {str(p.relative_to(dst / "images")) for p in (dst / "images").glob("*/*.jpg")}
pairs = [ln for ln in (src / "pairs.txt").read_text().splitlines() if all(x in have for x in ln.split())]
(dst / "pairs.txt").write_text("\n".join(pairs) + "\n")
print(f"{len(have)} images, {len(pairs)} pairs")

real_sh = recon.sh


def sh(*args: str) -> None:
    args = list(args)
    if "--ImageReader.camera_model" in args:
        args[args.index("--ImageReader.camera_model") + 1] = model_name
    real_sh(*args)


recon.sh = sh
model = recon.sfm(dst, global_mapper=True)
recon.undistort(dst, model)
recon.snapshot_dense(dst)
subprocess.run(["colmap", "model_analyzer", "--path", str(model)])
