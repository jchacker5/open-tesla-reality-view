"""Persistent full-drive map: stitch consecutive reconstructed windows into one path.

Clean-room: concatenate paths so each section continues from the previous pose (rigid
translate+rotate in the road plane). The viewer can show the whole corridor at once.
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


def stitch(works: list[Path], out: Path | None = None) -> dict:
    if len(works) < 1:
        raise ValueError("full map needs at least one reconstructed run")
    sections = []
    all_frames = []
    t_off = 0.0
    R, tvec = np.eye(3), np.zeros(3)
    prev_end_p = prev_end_f = None
    up = None
    for work in works:
        vd = work / "viewer"
        path = json.loads((vd / "path.json").read_text())
        times, pos, fwd, ego = frames(path)
        if up is None:
            up = ego.up
        if prev_end_p is not None:
            R, tvec = _align(prev_end_p, prev_end_f, pos[0], fwd[0], up)
        pos_w = (R @ pos.T).T + tvec
        fwd_w = unit((R @ fwd.T).T)
        local = []
        for i, _fr in enumerate(path["frames"]):
            rec = {
                "t": round(float(times[i] + t_off), 3),
                "p": pos_w[i].round(4).tolist(),
                "f": fwd_w[i].round(5).tolist(),
            }
            local.append(rec)
            all_frames.append(rec)
        sections.append(
            {
                "name": work.name,
                "t0": round(float(t_off), 3),
                "t1": round(float(t_off + times[-1]), 3),
                "n": len(local),
                "hasSplat": (vd / "scene.ply").is_file(),
                "hasRoad": (vd / "road.json").is_file(),
            }
        )
        t_off = all_frames[-1]["t"] + (times[1] - times[0] if len(times) > 1 else 0.1)
        prev_end_p, prev_end_f = pos_w[-1], fwd_w[-1]
    payload = {
        "up": (up.tolist() if up is not None else [0, -1, 0]),
        "metresPerUnit": float(json.loads((works[0] / "viewer" / "path.json").read_text()).get("metresPerUnit", 1)),
        "sections": sections,
        "frames": all_frames,
        "dur": all_frames[-1]["t"] if all_frames else 0,
    }
    dest = out or (works[0] / "viewer" / "fullmap.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload))
    # also copy onto every member so each viewer can toggle full map
    for work in works:
        (work / "viewer" / "fullmap.json").write_text(json.dumps(payload))
    return {"sections": len(sections), "frames": len(all_frames), "dur": payload["dur"], "path": str(dest)}
