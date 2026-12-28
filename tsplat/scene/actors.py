"""Tracked moving vehicles as 3D textured shells.

Detections (from `prep --mask-movers` or a JSON file) are associated across time with
IoU + Hungarian matching, lifted onto the reconstructed road using class-typical sizes,
and written as viewer/actors.json. The viewer draws box shells; no CUDA tracker is used.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .geometry import basis_at, frames

COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEHICLES = {"car", "bus", "truck", "motorcycle", "bicycle"}
SIZES = {  # length, width, height in metres
    "car": (4.5, 1.85, 1.52),
    "truck": (8.4, 2.55, 3.2),
    "bus": (12.0, 2.55, 3.4),
    "motorcycle": (2.2, 0.85, 1.4),
    "bicycle": (1.8, 0.55, 1.15),
    "person": (0.7, 0.6, 1.7),
}
COLORS = {
    "car": (0.22, 0.26, 0.32),
    "truck": (0.42, 0.38, 0.30),
    "bus": (0.78, 0.72, 0.18),
    "motorcycle": (0.12, 0.12, 0.14),
    "bicycle": (0.15, 0.45, 0.62),
    "person": (0.75, 0.55, 0.35),
}


def iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0, ix1, iy1 = max(ax0, bx0), max(ay0, by0), min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0) + max(0.0, bx1 - bx0) * max(0.0, by1 - by0) - inter
    return inter / area if area > 1e-9 else 0.0


def associate(frames_dets: list[dict], iou_min: float = 0.28, max_age: int = 4) -> list[dict]:
    """Greedy-Hungarian tracks. Each detection is {t, class, box, score, cam}."""
    tracks: list[dict] = []
    active: list[int] = []
    uid = 0
    by_t: dict[float, list[dict]] = {}
    for d in frames_dets:
        by_t.setdefault(d["t"], []).append(d)
    for t in sorted(by_t):
        dets = [d for d in by_t[t] if d["class"] in VEHICLES]
        if not dets:
            continue
        live = [i for i in active if t - tracks[i]["last_t"] <= max_age * 0.2]
        if live:
            cost = np.ones((len(live), len(dets)))
            for r, ti in enumerate(live):
                prev = tracks[ti]["samples"][-1]["box"]
                for c, d in enumerate(dets):
                    if d["class"] != tracks[ti]["class"]:
                        continue
                    cost[r, c] = 1 - iou(prev, d["box"])
            rr, cc = linear_sum_assignment(cost)
            used = set()
            for r, c in zip(rr, cc, strict=True):
                if cost[r, c] <= 1 - iou_min:
                    tracks[live[r]]["samples"].append({**dets[c], "t": t})
                    tracks[live[r]]["last_t"] = t
                    used.add(c)
            dets = [d for i, d in enumerate(dets) if i not in used]
        for d in dets:
            tracks.append({"id": f"v{uid}", "class": d["class"], "samples": [{**d, "t": t}], "last_t": t})
            uid += 1
            active.append(len(tracks) - 1)
        active = [i for i in active if t - tracks[i]["last_t"] <= max_age * 0.2]
    return [tr for tr in tracks if len(tr["samples"]) >= 2]


def lift(track: dict, path: dict) -> dict | None:
    """Place a track on the road: distance from apparent height vs typical class height."""
    t, pos, fwd, ego = frames(path)
    right, f = basis_at(ego, fwd)
    samples = []
    L, W, H = SIZES.get(track["class"], SIZES["car"])
    for s in track["samples"]:
        i = int(np.argmin(np.abs(t - s["t"])))
        x0, y0, x1, y1 = s["box"]
        apparent = max(y1 - y0, 1e-3)
        dist_m = float(np.clip((H / apparent) * 0.35, 4.0, 45.0))
        cx = ((x0 + x1) / 2 - 0.5) * 2
        world = pos[i] + f[i] * (dist_m / ego.mpu) + right[i] * (cx * dist_m * 0.55 / ego.mpu)
        world = world - ego.up * (ego.cam_h / ego.mpu) + ego.up * ((H / 2) / ego.mpu)
        yaw = float(np.arctan2(fwd[i][0], fwd[i][2]))
        samples.append(
            {"t": round(float(s["t"]), 3), "p": world.round(4).tolist(), "yaw": round(yaw, 4), "visible": 1.0}
        )
    if len(samples) < 2:
        return None
    P = np.array([s["p"] for s in samples])
    if len(P) >= 3:
        P[1:-1] = (P[:-2] + P[1:-1] + P[2:]) / 3
    for s, p in zip(samples, P, strict=True):
        s["p"] = p.round(4).tolist()
    return {
        "id": track["id"],
        "class": track["class"],
        "length": L,
        "width": W,
        "height": H,
        "color": list(COLORS.get(track["class"], COLORS["car"])),
        "samples": samples,
    }


def load_detections(work: Path, explicit: Path | None, times: np.ndarray | None = None) -> list[dict]:
    """Read detections.json (prep --mask-movers or `otrv scene --detections`)."""
    path = explicit or work / "detections.json"
    if not path.is_file():
        return []
    data = json.loads(path.read_text())
    rows = data.get("frames", data if isinstance(data, list) else [])
    out = []
    for row in rows:
        cam = row.get("cam", "front")
        if cam != "front":
            continue
        if "t" in row:
            t = float(row["t"])
        else:
            stem = Path(str(row.get("file", "0"))).stem
            i = int(row.get("i", stem if stem.isdigit() else 0))
            if times is not None and len(times):
                t = float(times[min(max(i, 0), len(times) - 1)])
            else:
                t = float(i) * 0.2
        for obj in row.get("objects", []):
            cls = obj.get("class")
            if isinstance(cls, int):
                cls = COCO.get(cls)
            if cls not in VEHICLES:
                continue
            box = [float(x) for x in obj["box"]]
            if max(box) > 1.5:  # pixel boxes -> normalise if image size given
                w, h = row.get("size") or obj.get("size") or (1280, 720)
                box = [box[0] / w, box[1] / h, box[2] / w, box[3] / h]
            out.append({"t": t, "class": cls, "box": box, "score": float(obj.get("score", 1)), "cam": cam})
    return out


def write(work: Path, path: dict, detections: Path | None = None) -> dict:
    t, *_ = frames(path)
    dets = load_detections(work, detections, times=t)
    tracks = associate(dets) if dets else []
    lifted = [a for tr in tracks if (a := lift(tr, path))]
    payload = {"tracks": lifted, "source": "detections" if dets else "none"}
    if lifted:
        (work / "viewer" / "actors.json").write_text(json.dumps(payload))
    return {"tracks": len(lifted), "detections": len(dets)}
