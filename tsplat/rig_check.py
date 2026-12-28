"""Offline consistency check for six-camera nvs-export references. No image access."""

import numpy as np
from scipy.spatial.transform import Rotation

from .ingest import CAMS


def _numeric(value):
    # Reject bool (an int subclass), strings and arrays before coercion.
    return type(value) in (int, float) or (isinstance(value, np.generic) and value.dtype.kind in "iuf")


def _pose(value):
    raw = np.asarray(value, dtype=object)
    if raw.shape != (4, 4) or not all(_numeric(x) for x in raw.flat):
        raise ValueError("expected a numeric 4x4 pose")
    m = raw.astype(float)
    if not np.isfinite(m).all() or not np.array_equal(m[3], [0, 0, 0, 1]):
        raise ValueError("expected a finite homogeneous pose")
    r = m[:3, :3]
    # nvs-export rounds c2w entries to six decimal places.
    if not np.allclose(r.T @ r, np.eye(3), atol=4e-6, rtol=0) or np.linalg.det(r) <= 0:
        raise ValueError("expected a proper rotation")
    return m


def check_rig(views: dict, front_from_camera: dict, *, max_m: float, max_deg: float) -> dict:
    """Compare nvs/views.json to five independently supplied camera-to-front poses.

    OpenCV axes (right, down, forward), column vectors. Expected translations are
    camera centres in front-frame metres, NOT COLMAP cam_from_rig translations.
    Confidence is the fraction of timestamps with all six poses within both
    tolerances, not a probability. Require unanimous support at >=3 distinct
    timestamps. This checks consistency only, not absolute accuracy or sync.
    Malformed inputs raise ValueError or KeyError and must never be admitted.
    """
    if views["convention"] != "opencv c2w (x right, y down, z forward); intrinsics in pixels":
        raise ValueError("unsupported pose convention")
    scale = views["metresPerUnit"]
    if not all(_numeric(x) for x in (scale, max_m, max_deg)):
        raise ValueError("expected numeric scale and tolerances")
    if not np.isfinite([scale, max_m, max_deg]).all() or min(scale, max_m, max_deg) <= 0 or max_deg >= 180:
        raise ValueError("invalid metric scale or tolerances")
    if set(front_from_camera) != set(CAMS) - {"front"}:
        raise ValueError("expected one calibration per non-front camera")
    expected = {cam: _pose(m) for cam, m in front_from_camera.items()}
    frames = {}
    for ref in views["references"]:
        t, cam = ref["t"], ref["camera"]
        if not _numeric(t) or not np.isfinite(t) or cam not in CAMS:
            raise ValueError("invalid time or camera")
        frame = frames.setdefault(t, {})
        if cam in frame:
            raise ValueError("duplicate camera at one timestamp")
        frame[cam] = _pose(ref["c2w"])

    supported = 0
    complete = 0
    for frame in frames.values():
        if len(frame) != len(CAMS):
            continue
        complete += 1
        front = frame["front"]
        world_to_front = front[:3, :3].T
        for cam, target in expected.items():
            pose = frame[cam]
            centre = scale * (world_to_front @ (pose[:3, 3] - front[:3, 3]))
            delta = target[:3, :3].T @ world_to_front @ pose[:3, :3]
            angle = np.degrees(Rotation.from_matrix(delta).magnitude())
            if not (np.linalg.norm(centre - target[:3, 3]) <= max_m and angle <= max_deg):
                break
        else:
            supported += 1

    return {
        "ok": supported == len(frames) >= 3,
        "timestamps": len(frames),
        "complete": complete,
        "supported": supported,
        "confidence": supported / len(frames) if frames else 0.0,
    }
