"""Run LingBot-Map (v1, Apache-2.0) streaming inference on one image folder; save poses/intrinsics/depth.

Usage: lb_infer.py <image_dir> <out.npz> [--device mps|cpu]
Output (per frame, in the model's 518-wide preprocessed frame): w2c (S,3,4), K (S,3,3), depth (S,H,W),
conf (S,H,W), plus the preprocessed size and the source image size so callers can map K back.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path.home() / ".local/opt/lingbot-map"))
from lingbot_map.models.gct_stream import GCTStream  # noqa: E402
from lingbot_map.utils.geometry import closed_form_inverse_se3_general  # noqa: E402
from lingbot_map.utils.load_fn import load_and_preprocess_images  # noqa: E402
from lingbot_map.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("image_dir")
ap.add_argument("out")
ap.add_argument("--device", default="mps")
ap.add_argument("--window", type=int, default=24)  # KV frames kept; 64 (demo default) swaps on a 32 GB Mac
ap.add_argument("--kf", type=int, default=2)
ap.add_argument("--ckpt", default=str(Path.home() / ".cache/lingbot/lingbot-map.pt"))
a = ap.parse_args()

dev = torch.device(a.device)
paths = sorted(str(p) for p in Path(a.image_dir).glob("*.jpg"))
src_w, src_h = Image.open(paths[0]).size
imgs = load_and_preprocess_images(paths, mode="crop", image_size=518, patch_size=14)
H, W = imgs.shape[-2:]
print(f"{len(paths)} frames {src_w}x{src_h} -> {W}x{H}", flush=True)

model = GCTStream(
    img_size=518,
    patch_size=14,
    enable_3d_rope=True,
    max_frame_num=1024,
    kv_cache_sliding_window=a.window,
    kv_cache_scale_frames=8,
    kv_cache_cross_frame_special=True,
    kv_cache_include_scale_frames=True,
    use_sdpa=True,
    camera_num_iterations=4,
)
sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
missing, unexpected = model.load_state_dict(sd.get("model", sd), strict=False)
print(f"ckpt loaded (missing={len(missing)} unexpected={len(unexpected)})", flush=True)
if dev.type == "mps":  # MPS has no float64: the 3D RoPE tables are precomputed in complex128
    for m in model.modules():
        f = getattr(m, "freqs", None)
        if isinstance(f, torch.Tensor) and f.dtype in (torch.complex128, torch.float64):
            m.freqs = f.to(torch.complex64 if f.is_complex() else torch.float32)
model = model.to(dev).eval()
if dev.type == "mps":  # as demo.py does on CUDA: trunk in half precision, heads stay fp32
    model.aggregator = model.aggregator.to(torch.float16)
del sd

t0 = time.time()
with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "mps"):
    pred = model.inference_streaming(
        imgs.to(dev), num_scale_frames=8, keyframe_interval=a.kf, output_device=torch.device("cpu")
    )
print(f"inference {time.time() - t0:.1f}s ({(time.time() - t0) / len(paths):.2f}s/frame)", flush=True)

ext, K = pose_encoding_to_extri_intri(pred["pose_enc"].float(), (H, W))
e4 = torch.zeros((*ext.shape[:-2], 4, 4))
e4[..., :3, :4] = ext
e4[..., 3, 3] = 1
w2c = closed_form_inverse_se3_general(e4)[..., :3, :4]  # camera head predicts c2w (see demo.py)
sq = lambda t: t[0] if t.shape[0] == 1 else t  # noqa: E731
np.savez_compressed(
    a.out,
    w2c=sq(w2c).numpy(),
    K=sq(K).numpy(),
    depth=sq(pred["depth"]).float().numpy()[..., 0],
    conf=sq(pred["depth_conf"]).float().numpy(),
    names=np.array([Path(p).name for p in paths]),
    pre_hw=np.array([H, W]),
    src_wh=np.array([src_w, src_h]),
)
print("saved", a.out, flush=True)
