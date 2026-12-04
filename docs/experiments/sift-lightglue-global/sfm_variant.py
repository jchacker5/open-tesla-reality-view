"""Re-run otrv's SfM on a copy of a prepped work dir with extra COLMAP feature/matching options.

Usage (from the otrv checkout): uv run python sfm_variant.py <src_work> <dst_work> <variant>
Copies the prep outputs (images, masks, sky, rig, pairs, meta, viewer), drops known-corrupt frames,
then runs recon.sfm + undistort + snapshot exactly as `otrv recon` does, with the variant's options
appended to feature_extractor / matches_importer. Afterwards `otrv recon <dst> --skip-sfm --eval` trains.
"""

import shutil
import subprocess
import sys
from pathlib import Path

from tsplat import recon

VARIANTS = {
    "sift_dense": (  # more, smaller SIFT features: helps on 456x294 / 226x144 frames
        [
            "--SiftExtraction.peak_threshold",
            "0.002",
            "--SiftExtraction.max_num_features",
            "16384",
            "--SiftExtraction.domain_size_pooling",
            "1",
        ],
        ["--FeatureMatching.guided_matching", "1"],
    ),
    "sift_lightglue": (
        ["--SiftExtraction.peak_threshold", "0.002", "--SiftExtraction.max_num_features", "4096"],
        ["--FeatureMatching.type", "SIFT_LIGHTGLUE"],
    ),
    "aliked_lightglue": (
        ["--FeatureExtraction.type", "ALIKED_N16ROT", "--AlikedExtraction.max_num_features", "4096"],
        ["--FeatureMatching.type", "ALIKED_LIGHTGLUE"],
    ),
}
CORRUPT = ["left_repeater/00074.jpg"]  # black fade frame between two drives: crashes Brush (docs/EXPERIMENTS.md)

src, dst, variant = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
fx, mx = VARIANTS[variant]
if dst.exists():
    shutil.rmtree(dst)
dst.mkdir(parents=True)
for name in ("images", "masks", "sky", "viewer"):
    if (src / name).is_dir():
        shutil.copytree(src / name, dst / name)
for name in ("rig_config.json", "pairs.txt", "meta.json", "sky.json"):
    if (src / name).exists():
        shutil.copy(src / name, dst / name)
for rel in CORRUPT:
    for d in ("images", "masks", "sky"):
        for p in (dst / d / rel, dst / d / f"{rel}.png"):
            p.unlink(missing_ok=True)

real_sh = recon.sh


def sh(*args: str) -> None:
    extra = fx if args[1] == "feature_extractor" else mx if args[1] == "matches_importer" else []
    if extra:
        print("  +", " ".join(extra))
    real_sh(*args, *extra)


recon.sh = sh
model = recon.sfm(dst)
recon.undistort(dst, model)
recon.snapshot_dense(dst)
subprocess.run(["colmap", "model_analyzer", "--path", str(model)])
