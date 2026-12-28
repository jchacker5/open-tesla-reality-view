"""Check a bounded window of original presentation timestamps before resampling.

This is a diagnostic for constant-cadence sources. It does not inspect media,
estimate offsets, repair gaps or certify the resampled JPEGs.
"""

from dataclasses import dataclass
from fractions import Fraction

from .ingest import CAMS

MAX_FRAMES = 4096


@dataclass(frozen=True)
class SourceTiming:
    pts: tuple[int, ...]  # original ticks, presentation order, no sorting or padding
    time_base: Fraction  # seconds per tick
    # Independently observed capture times of the first and last source frames
    # in seconds on one verified shared clock. Never derive these from local
    # MP4 starts, filename times, frame counts or the PTS being checked.
    clock_id: str | None = None
    first_s: Fraction | None = None
    last_s: Fraction | None = None


def check_source_timing(streams: dict[str, SourceTiming], *, period_s: Fraction, tolerance_s: Fraction) -> dict:
    """Check same-index pairing only. All input seconds use exact Fraction values.

    Supply an independent nominal frame period and a timing budget below half
    that period. The budget applies to cadence, accumulated drift, endpoint
    corroboration and the full six-way span at every index. Return only
    relative diagnostics. Unknown clock evidence or invalid input cannot pass.
    """

    def reject(reason, camera=None, index=None):
        return dict(ok=False, reason=reason, camera=camera, index=index)

    if (
        not isinstance(period_s, Fraction)
        or not isinstance(tolerance_s, Fraction)
        or not 0 <= tolerance_s < period_s / 2
    ):
        return reject("invalid timing budget")
    if set(streams) != set(CAMS):
        return reject("expected six cameras")
    ref = streams["front"]
    n = len(ref.pts)
    if not 3 <= n <= MAX_FRAMES:
        return reject("unsupported window size")
    if not isinstance(ref.clock_id, str) or not ref.clock_id.strip():
        return reject("unknown shared clock")

    for cam in CAMS:
        s = streams[cam]
        if s.clock_id != ref.clock_id or not isinstance(s.first_s, Fraction) or not isinstance(s.last_s, Fraction):
            return reject("missing shared clock evidence", cam)
        if len(s.pts) != n:
            return reject("unequal source counts", cam)
        if not isinstance(s.time_base, Fraction) or s.time_base <= 0 or any(type(p) is not int for p in s.pts):
            return reject("invalid source timestamps", cam)
        for i in range(1, n):
            step = s.pts[i] - s.pts[i - 1]
            if step <= 0:
                return reject("duplicate or reversed PTS", cam, i)
            if abs(step * s.time_base - period_s) > tolerance_s:
                return reject("cadence discontinuity", cam, i)
            elapsed = (s.pts[i] - s.pts[0]) * s.time_base
            if abs(elapsed - i * period_s) > tolerance_s:
                return reject("cadence drift", cam, i)
        if abs(s.last_s - s.first_s - elapsed) > tolerance_s:
            return reject("clock endpoint mismatch", cam, n - 1)

    worst = Fraction(0)
    for i in range(n):
        times = [s.first_s + (s.pts[i] - s.pts[0]) * s.time_base for s in streams.values()]
        span = max(times) - min(times)
        if span > tolerance_s:
            return reject("cross-camera skew", index=i)
        worst = max(worst, span)
    ends = [s.last_s for s in streams.values()]
    end_span = max(ends) - min(ends)
    if end_span > tolerance_s:
        return reject("cross-camera endpoint skew", index=n - 1)
    return dict(ok=True, frames=n, max_skew_s=float(max(worst, end_span)))
