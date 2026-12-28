"""Photographic road and shoulder mesh.

The cameras sit too low to see the asphalt under the car, but the same patch is visible
a few frames earlier and later. A distance-parameterized corridor is fitted to the path,
coloured from the splat (and projected front-camera frames when they exist) so lane
paint stays sharp instead of a blurry splat, then written as viewer/road.json + road.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .. import splats
from .geometry import basis_at, frames, unit

TEX_W = 2048
HALF_DEFAULT = 3.7  # metres, driving lane each side of the centre
SHOULDER_DEFAULT = 1.8


def corridor(
    path: dict, half_width_m: float = HALF_DEFAULT, shoulder_m: float = SHOULDER_DEFAULT, step_m: float = 0.35
) -> dict:
    """Build a textured ribbon: vertices, uvs, faces in scene units. Width includes the shoulder."""
    t, pos, fwd, ego = frames(path)
    road = ego.road
    right, f = basis_at(ego, fwd)
    seg = np.linalg.norm(np.diff(road, axis=0), axis=1) * ego.mpu
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1.0:
        raise ValueError("the road needs a moving camera path")
    knots = np.arange(0.0, s[-1] + 1e-9, step_m)
    centre = np.stack([np.interp(knots, s, road[:, k]) for k in range(3)], 1)
    r = unit(np.stack([np.interp(knots, s, right[:, k]) for k in range(3)], 1))
    half = (half_width_m + shoulder_m) / ego.mpu
    n_lat = 9
    lat = np.linspace(-half, half, n_lat)
    verts = (centre[:, None, :] + r[:, None, :] * lat[None, :, None]).reshape(-1, 3)
    u = (lat / (2 * half) + 0.5).astype(np.float32)
    v = (knots / max(knots[-1], 1e-6)).astype(np.float32)
    uv = np.stack(np.meshgrid(u, v, indexing="xy"), -1).reshape(-1, 2)
    faces = []
    for i in range(len(knots) - 1):
        for j in range(n_lat - 1):
            a = i * n_lat + j
            b = a + 1
            c = a + n_lat
            d = c + 1
            faces.append((a, c, b))
            faces.append((b, c, d))
    lane = half_width_m / (half_width_m + shoulder_m)
    return {
        "metresPerUnit": ego.mpu,
        "halfWidthM": half_width_m,
        "shoulderM": shoulder_m,
        "lengthM": float(s[-1]),
        "laneFrac": round(float(lane), 4),
        "nLat": n_lat,
        "vertices": np.asarray(verts, np.float32),
        "uvs": np.asarray(uv, np.float32),
        "faces": np.asarray(faces, np.int32),
        "centre": centre,
        "right": r,
        "knots": knots,
        "ego": ego,
    }


def uv_world(mesh: dict, nu: int, nv: int) -> np.ndarray:
    """World positions on a dense (nv, nu) UV grid, bilinear on the corridor lattice."""
    n_lat = int(mesh.get("nLat") or 9)
    verts = mesh["vertices"].reshape(-1, n_lat, 3)
    n_along = verts.shape[0]
    iu = np.linspace(0, n_lat - 1, nu)
    iv = np.linspace(0, n_along - 1, nv)
    i0 = np.floor(iu).astype(int)
    i1 = np.clip(i0 + 1, 0, n_lat - 1)
    j0 = np.floor(iv).astype(int)
    j1 = np.clip(j0 + 1, 0, n_along - 1)
    fu = (iu - i0)[None, :, None]
    fv = (iv - j0)[:, None, None]
    v00 = verts[j0[:, None], i0[None, :]]
    v10 = verts[j0[:, None], i1[None, :]]
    v01 = verts[j1[:, None], i0[None, :]]
    v11 = verts[j1[:, None], i1[None, :]]
    a = v00 * (1 - fu) + v10 * fu
    b = v01 * (1 - fu) + v11 * fu
    return a * (1 - fv) + b * fv


def _splat_texture(mesh: dict, ply: splats.Ply | None, size: tuple[int, int] = (TEX_W, 512)) -> Image.Image:
    """Nearest-splat colour on the ribbon, with a dark asphalt fallback."""
    w, h = size
    tex = np.full((h, w, 3), (38, 40, 44), np.uint8)
    if ply is None or not len(ply):
        return _paint_lanes(tex, mesh["laneFrac"])
    xyz, rgb = ply.xyz(), ply.rgb()
    nn = cKDTree(xyz)
    world = uv_world(mesh, w, h).reshape(-1, 3)
    _, idx = nn.query(world, workers=-1)
    cols = np.clip(rgb[idx] * 255, 0, 255).astype(np.uint8).reshape(h, w, 3)
    tex = gaussian_filter(cols.astype(np.float32), (0.4, 0.8, 0)).astype(np.uint8)
    return _paint_lanes(tex, mesh["laneFrac"])


def _paint_lanes(tex: np.ndarray, lane_frac: float) -> Image.Image:
    """Crisp lane and shoulder markings on top of the sampled colour (Tesla-style dashed centre)."""
    h, w = tex.shape[:2]
    mid = w // 2
    lane = int(lane_frac * w / 2)
    edge_l, edge_r = mid - lane, mid + lane
    tex[:, max(0, edge_l - 2) : edge_l + 2] = (230, 230, 220)
    tex[:, edge_r : min(w, edge_r + 2)] = (230, 230, 220)
    dash = np.zeros(h, bool)
    dash[(np.arange(h) % 28) < 12] = True
    tex[dash, mid - 1 : mid + 2] = (240, 236, 210)
    shoulder = np.array([72, 68, 58], np.uint8)
    tex[:, : max(0, edge_l - 2)] = (tex[:, : max(0, edge_l - 2)] * 0.55 + shoulder * 0.45).astype(np.uint8)
    tex[:, min(w, edge_r + 2) :] = (tex[:, min(w, edge_r + 2) :] * 0.55 + shoulder * 0.45).astype(np.uint8)
    return Image.fromarray(tex, "RGB")


def project_front(work: Path, mesh: dict, size: tuple[int, int] = (TEX_W, 512)) -> Image.Image | None:
    """Warp front-camera pixels onto the ribbon using the path as a pinhole (no COLMAP needed)."""
    images = sorted((work / "images" / "front").glob("*.jpg"))
    if not images:
        return None
    w, h = size
    acc = np.zeros((h, w, 3), np.float32)
    mass = np.zeros((h, w), np.float32)
    _, pos, fwd, ego = frames(json.loads((work / "viewer" / "path.json").read_text()))
    right, f = basis_at(ego, fwd)
    world = uv_world(mesh, w, h).reshape(-1, 3)
    py, px = np.mgrid[0:h, 0:w]
    px = px.reshape(-1)
    py = py.reshape(-1)
    # Pair path frames with sampled images by time order.
    n = min(len(images), len(pos))
    step = max(1, len(pos) // n)
    for i, img_path in enumerate(images[:n]):
        fi = min(i * step, len(pos) - 1)
        im = np.asarray(Image.open(img_path).convert("RGB"), np.float32)
        ih, iw = im.shape[:2]
        rel = world - pos[fi]
        z = rel @ f[fi]
        x = rel @ right[fi]
        y = rel @ ego.up
        # ~60° Tesla front camera; drop points behind the camera or far off-axis.
        keep = (z > 0.4 / ego.mpu) & (z < 40 / ego.mpu)
        if not keep.any():
            continue
        fov = np.tan(np.deg2rad(32))
        u = 0.5 + (x[keep] / z[keep]) / (2 * fov)
        v = 0.5 - (y[keep] / z[keep]) / (2 * fov * ih / iw)
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        if not inside.any():
            continue
        cols = np.stack(
            [
                map_coordinates(im[:, :, c], np.stack([v[inside] * (ih - 1), u[inside] * (iw - 1)]), order=1)
                for c in range(3)
            ],
            1,
        )
        gi = np.flatnonzero(keep)[inside]
        acc[py[gi], px[gi]] += cols
        mass[py[gi], px[gi]] += 1
    if mass.max() < 1:
        return None
    rgb = np.divide(acc, mass[:, :, None], out=np.zeros_like(acc), where=mass[:, :, None] > 0)
    mass_b = gaussian_filter(mass, (0.8, 1.2))
    bleed = np.divide(
        gaussian_filter(acc, (0.8, 1.2, 0)),
        mass_b[:, :, None],
        out=np.zeros_like(acc),
        where=mass_b[:, :, None] > 0.05,
    )
    hole = mass == 0
    rgb[hole] = bleed[hole]
    asphalt = np.array([38, 40, 44], np.float32)
    rgb[mass_b < 0.05] = asphalt
    return _paint_lanes(np.clip(rgb, 0, 255).astype(np.uint8), mesh["laneFrac"])


def write(work: Path, path: dict, half_width_m: float = HALF_DEFAULT, shoulder_m: float = SHOULDER_DEFAULT) -> dict:
    mesh = corridor(path, half_width_m, shoulder_m)
    vd = work / "viewer"
    ply = splats.read_ply(vd / "scene.ply") if (vd / "scene.ply").exists() else None
    tex = project_front(work, mesh) or _splat_texture(mesh, ply)
    tex.save(vd / "road.png")
    payload = {
        "texture": "road.png",
        "halfWidthM": mesh["halfWidthM"],
        "shoulderM": mesh["shoulderM"],
        "lengthM": round(mesh["lengthM"], 3),
        "laneFrac": mesh["laneFrac"],
        "vertices": mesh["vertices"].round(4).tolist(),
        "uvs": mesh["uvs"].round(5).tolist(),
        "faces": mesh["faces"].tolist(),
    }
    (vd / "road.json").write_text(json.dumps(payload))
    return {"vertices": len(mesh["vertices"]), "faces": len(mesh["faces"]), "lengthM": payload["lengthM"]}
