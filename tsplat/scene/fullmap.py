"""Persistent full-drive map: stitch consecutive reconstructed windows into one path.

Clean-room: concatenate paths so each section continues from the previous pose (rigid
translate+rotate in the road plane). Positions are converted to metres before aligning so
windows with different metresPerUnit stay the same physical length. Each viewer's copy is
written back in that run's scene units so the overlay lines up with its splat.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .geometry import frames, unit


def _align(prev_p: np.ndarray, prev_f: np.ndarray, next_p: np.ndarray, next_f: np.ndarray, up: np.ndarray):
    """Rotate `next` around `up` so next_f matches prev_f, then translate next_p onto prev_p."""
    a = unit(prev_f - (prev_f @ up) * up)
    b = unit(next_f - (next_f @ up) * up)
    # signed angle around up
    ang = np.arctan2(np.cross(b, a) @ up, float(b @ a))
    c, s = np.cos(ang), np.sin(ang)
    # Rodrigues around up
    k = up
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    R = np.eye(3) * c + s * K + (1 - c) * np.outer(k, k)
    t = prev_p - R @ next_p
    return R, t


def _payload(up, mpu, sections, frames_rec) -> dict:
    return {
        "up": up.tolist() if hasattr(up, "tolist") else list(up),
        "metresPerUnit": float(mpu),
        "sections": sections,
        "frames": frames_rec,
        "dur": frames_rec[-1]["t"] if frames_rec else 0,
    }


def _localize(world_p: np.ndarray, world_f: np.ndarray, times: np.ndarray, R: np.ndarray, tvec: np.ndarray, mpu: float):
    """World metres -> this run's scene units via the inverse of (R, t)."""
    rinv = R.T
    p = ((rinv @ (world_p - tvec).T).T) / mpu
    f = unit((rinv @ world_f.T).T)
    rec = []
    for i, ti in enumerate(times):
        rec.append(
            {
                "t": round(float(ti), 3),
                "p": p[i].round(4).tolist(),
                "f": f[i].round(5).tolist(),
            }
        )
    return rec


def stitch(works: list[Path], out: Path | None = None) -> dict:
    if len(works) < 1:
        raise ValueError("full map needs at least one reconstructed run")
    sections = []
    world_p: list[np.ndarray] = []
    world_f: list[np.ndarray] = []
    times: list[float] = []
    xforms: list[tuple[np.ndarray, np.ndarray, float]] = []
    t_off = 0.0
    R, tvec = np.eye(3), np.zeros(3)
    prev_end_p = prev_end_f = None
    up = None
    for work in works:
        vd = work / "viewer"
        path = json.loads((vd / "path.json").read_text())
        t, pos, fwd, ego = frames(path)
        mpu = float(ego.mpu)
        if up is None:
            up = ego.up
        pos_m = pos * mpu
        if prev_end_p is not None:
            R, tvec = _align(prev_end_p, prev_end_f, pos_m[0], fwd[0], up)
        pos_w = (R @ pos_m.T).T + tvec
        fwd_w = unit((R @ fwd.T).T)
        xforms.append((R.copy(), tvec.copy(), mpu))
        for i in range(len(pos_w)):
            times.append(float(t[i] + t_off))
            world_p.append(pos_w[i])
            world_f.append(fwd_w[i])
        sections.append(
            {
                "name": work.name,
                "t0": round(float(t_off), 3),
                "t1": round(float(t_off + t[-1]), 3),
                "n": len(pos_w),
                "hasSplat": (vd / "scene.ply").is_file(),
                "hasRoad": (vd / "road.json").is_file(),
            }
        )
        dt = float(t[1] - t[0]) if len(t) > 1 else 0.1
        t_off = times[-1] + dt
        prev_end_p, prev_end_f = pos_w[-1], fwd_w[-1]
    P = np.asarray(world_p, float)
    F = np.asarray(world_f, float)
    T = np.asarray(times, float)
    dest = out or (works[0] / "viewer" / "fullmap.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    first = _payload(up, xforms[0][2], sections, _localize(P, F, T, xforms[0][0], xforms[0][1], xforms[0][2]))
    dest.write_text(json.dumps(first))
    # each viewer gets the same path in its own scene units so the overlay matches its splat
    for work, (Rw, tw, mpu) in zip(works, xforms, strict=True):
        local = _payload(up, mpu, sections, _localize(P, F, T, Rw, tw, mpu))
        (work / "viewer" / "fullmap.json").write_text(json.dumps(local))
    return {"sections": len(sections), "frames": len(T), "dur": first["dur"], "path": str(dest)}
