"""Sparse held-out checks for one fused static landmark map, independent of camera fitting.

Use independent, predeclared probes at a held-out instant. Each key identifies a
landmark across cameras. A probe is an observed static pixel, a known moving
feature, or an unsupported direction. Missing predictions must stay in the
reference set. Coverage is over sampled static observations, not solid angle.
This diagnostic cannot verify split provenance or establish driving accuracy.
"""

from dataclasses import dataclass
from math import dist, isfinite

import numpy as np

from .ingest import CAMS


@dataclass(frozen=True)
class View:
    projection: np.ndarray  # 3x4 world to undistorted pixels, positive depth forward
    width: int
    height: int
    static: dict[str, tuple[float, float]]
    dynamic: frozenset[str] = frozenset()
    unsupported: frozenset[str] = frozenset()

    def inside(self, x, y):
        return 0 <= x < self.width and 0 <= y < self.height


def evaluate(
    landmarks: dict[str, tuple[float, float, float]],
    views: dict[str, View],
    *,
    min_coverage: float,
    max_error_px: float,
) -> dict:
    """Require static support in every camera and reject visible moving IDs in the static map.

    Unsupported IDs never provide evidence, even if a point projects there.
    A visible projection here means in frame with positive depth. Reference
    observations supply visibility labels, not an inferred occlusion model.
    """
    if not 0 < min_coverage <= 1 or not isfinite(max_error_px) or max_error_px < 0:
        raise ValueError("invalid coverage or error threshold")
    if views.keys() - set(CAMS):
        raise ValueError("unknown camera")

    # Motion belongs to the shared landmark. Unsupported directions are view-specific.
    static_ids, dynamic_ids = set(), set()
    reports, failures = {}, []
    for cam in CAMS:
        if cam not in views:
            failures.append(f"{cam}: missing view")
            continue
        view = views[cam]
        matrix = np.asarray(view.projection, dtype=float)
        if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"{cam}: invalid projection")
        if not (0 < view.width < np.inf and 0 < view.height < np.inf):
            raise ValueError(f"{cam}: invalid dimensions")
        if view.static.keys() & (view.dynamic | view.unsupported) or view.dynamic & view.unsupported:
            raise ValueError(f"{cam}: overlapping labels")

        if static_ids & view.dynamic or dynamic_ids & view.static.keys():
            raise ValueError(f"{cam}: conflicting motion labels")
        static_ids.update(view.static)
        dynamic_ids.update(view.dynamic)

        errors = []
        artifacts = 0
        for key in view.static.keys() | view.dynamic:
            if key in view.static and not view.inside(*view.static[key]):
                raise ValueError(f"{cam}: invalid reference pixel")
            if key not in landmarks:
                continue
            x, y, z = landmarks[key]
            if not all(map(isfinite, (x, y, z))):
                raise ValueError(f"{cam}: nonfinite landmark")
            with np.errstate(over="ignore", invalid="ignore"):
                u, v, depth = matrix @ (x, y, z, 1)
                if not all(map(isfinite, (u, v, depth))):
                    raise ValueError(f"{cam}: nonfinite projection")
                if depth <= 0:
                    continue
                pixel = (u / depth, v / depth)
                if not all(map(isfinite, pixel)):
                    raise ValueError(f"{cam}: nonfinite projection")
            if not view.inside(*pixel):
                continue
            if key in view.dynamic:
                artifacts += 1
            else:
                errors.append(dist(pixel, view.static[key]))

        observed = len(view.static)
        coverage = len(errors) / observed if observed else None
        worst = max(errors, default=None)
        reports[cam] = {
            "observed_static": observed,
            "covered_static": len(errors),
            "coverage": coverage,
            "unsupported": len(view.unsupported),
            "dynamic": len(view.dynamic),
            "dynamic_artifacts": artifacts,
            "max_error_px": worst,
        }
        if coverage is None or coverage < min_coverage:
            failures.append(f"{cam}: insufficient static coverage")
        if artifacts:
            failures.append(f"{cam}: dynamic leakage")
        if worst is not None and worst > max_error_px:
            failures.append(f"{cam}: reprojection error")
    return {"per_camera": reports, "failures": failures}
