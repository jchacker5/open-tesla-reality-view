"""Shared path-frame helpers for the optional scene layer (metres, +up)."""

from __future__ import annotations

import numpy as np

from ..splats import EgoPath


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-8)


def frames(path: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, EgoPath]:
    """Return times, camera positions, forward vectors and the EgoPath."""
    ego = EgoPath.from_dict(path)
    t = np.array([f["t"] for f in path["frames"]], float)
    f = unit(np.array([f["f"] for f in path["frames"]], float))
    return t, ego.P, f, ego


def basis_at(ego: EgoPath, fwd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (right, fwd_h) unit vectors, flattened onto the road plane."""
    f = fwd - np.outer(fwd @ ego.up, ego.up)
    f = unit(f)
    right = unit(np.cross(f, ego.up))
    return right, f


def ground(ego: EgoPath) -> np.ndarray:
    return ego.road
