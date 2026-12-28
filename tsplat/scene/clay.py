"""FSD-style clay overlay: crisp lane paint, crosswalks, building slabs, vehicle shells.

The viewer swaps materials when clay mode is on. This module only writes the geometry
description (viewer/clay.json) from the path, road mesh and tracked actors — no third-party code.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .. import splats
from .geometry import basis_at, frames


def lane_polylines(path: dict, offsets_m: tuple[float, ...] = (-1.85, 1.85)) -> list[list[list[float]]]:
    _t, _pos, fwd, ego = frames(path)
    right, _f = basis_at(ego, fwd)
    road = ego.road
    lanes = []
    for off in offsets_m:
        pts = road + right * (off / ego.mpu)
        lanes.append(pts.round(4).tolist())
    return lanes


def crosswalks(path: dict, every_m: float = 40.0) -> list[dict]:
    _t, _pos, fwd, ego = frames(path)
    right, f = basis_at(ego, fwd)
    road = ego.road
    seg = np.linalg.norm(np.diff(road, axis=0), axis=1) * ego.mpu
    s = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    for mark in np.arange(every_m, max(s[-1] - 5, 0), every_m):
        i = int(np.searchsorted(s, mark))
        i = min(i, len(road) - 1)
        p = road[i]
        r, fwd_i = right[i], f[i]
        stripes = []
        for k in range(6):
            o = (k - 2.5) * (0.45 / ego.mpu)
            a = p + r * (-3.2 / ego.mpu) + fwd_i * o
            b = p + r * (3.2 / ego.mpu) + fwd_i * o
            stripes.append([a.round(4).tolist(), b.round(4).tolist()])
        out.append({"s": round(float(mark), 2), "stripes": stripes})
    return out


def buildings(work: Path, path: dict, max_n: int = 24) -> list[dict]:
    """Slab buildings from splat clusters 1.6–8 m above the road, just off the corridor."""
    ply_path = work / "viewer" / "scene.ply"
    if not ply_path.exists():
        return []
    ply = splats.read_ply(ply_path)
    ego = splats.EgoPath.from_dict(path)
    xyz = ply.xyz()
    lat, height, idx = ego.nearest_road(xyz)
    keep = (height > 1.6) & (height < 8.0) & (lat > 4.0) & (lat < 18.0)
    if keep.sum() < 20:
        return []
    pts = xyz[keep]
    # 4 m voxels in the path frame
    right, fwd = ego.horizontal_basis()
    uv = (pts - ego.road[0]) @ np.stack([right, fwd], 1)
    gx = np.floor(uv[:, 0] * ego.mpu / 6).astype(int)
    gz = np.floor(uv[:, 1] * ego.mpu / 8).astype(int)
    cells: dict[tuple[int, int], list[int]] = {}
    for i, key in enumerate(zip(gx, gz, strict=True)):
        cells.setdefault(key, []).append(i)
    out = []
    for (_gx, _gz), ids in sorted(cells.items(), key=lambda kv: -len(kv[1])):
        if len(ids) < 8 or len(out) >= max_n:
            continue
        chunk = pts[ids]
        lo, hi = chunk.min(0), chunk.max(0)
        centre = (lo + hi) / 2
        size = np.maximum((hi - lo) * ego.mpu, [4.0, 3.0, 4.0])
        size[1] = float(np.clip(np.ptp(chunk @ ego.up) * ego.mpu, 3.0, 12.0))
        yaw = float(np.arctan2(fwd[0], fwd[2]))
        out.append({"p": centre.round(4).tolist(), "size": size.round(3).tolist(), "yaw": round(yaw, 4)})
    return out


def write(work: Path, path: dict, summary: dict | None = None) -> dict:
    payload = {
        "lanes": lane_polylines(path),
        "centre": lane_polylines(path, (0.0,))[0],
        "crosswalks": crosswalks(path),
        "buildings": buildings(work, path),
        "actors": (work / "viewer" / "actors.json").is_file(),
    }
    (work / "viewer" / "clay.json").write_text(json.dumps(payload))
    return {
        "lanes": len(payload["lanes"]),
        "crosswalks": len(payload["crosswalks"]),
        "buildings": len(payload["buildings"]),
    }
