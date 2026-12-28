from dataclasses import replace
from fractions import Fraction

import pytest

from tsplat.ingest import CAMS
from tsplat.source_timing import MAX_FRAMES, SourceTiming, check_source_timing


@pytest.fixture
def streams():
    return {
        cam: SourceTiming(
            tuple(10**18 + i * 40 for i in range(6)), Fraction(1, 1000), "shared", Fraction(9), Fraction(46, 5)
        )
        for cam in CAMS
    }


def check(streams, tolerance=Fraction(1, 200)):
    return check_source_timing(streams, period_s=Fraction(1, 25), tolerance_s=tolerance)


def test_distinct_tick_rates_and_local_origins(streams):
    streams["back"] = replace(streams["back"], pts=tuple(range(0, 21600, 3600)), time_base=Fraction(1, 90000))
    assert check(streams) == dict(ok=True, frames=6, max_skew_s=0)
    streams["back"] = replace(streams["back"], time_base=Fraction(1, 60000))
    assert check(streams)["reason"] == "cadence discontinuity"


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (dict(clock_id=None), "missing shared clock evidence"),
        (dict(clock_id="unrelated"), "missing shared clock evidence"),
        (dict(last_s=None), "missing shared clock evidence"),
        (dict(last_s=Fraction(10)), "clock endpoint mismatch"),
        (dict(pts=(0, 40, 80, 160, 200, 240)), "cadence discontinuity"),
        (dict(pts=(0, 40, 80, 80, 160, 200)), "duplicate or reversed PTS"),
        (dict(pts=(0, 40, 80, 79, 160, 200)), "duplicate or reversed PTS"),
        (dict(pts=(0, 42, 84, 126, 168, 210)), "cadence drift"),
        (dict(pts=(0, 40, 80, 120, 160)), "unequal source counts"),
        (dict(time_base=Fraction(0)), "invalid source timestamps"),
    ],
)
def test_one_stream_rejects_whole_window(streams, changes, reason):
    streams["left_pillar"] = replace(streams["left_pillar"], **changes)
    result = check(streams)
    assert not result["ok"] and result["reason"] == reason and result["camera"] == "left_pillar"


def test_identical_zero_based_pts_do_not_establish_clock(streams):
    local = {cam: SourceTiming(tuple(range(0, 240, 40)), s.time_base) for cam, s in streams.items()}
    assert check(local)["reason"] == "unknown shared clock"


def test_offset_despite_identical_pts(streams):
    for cam, ms in [("left_pillar", 3), ("right_pillar", -3)]:
        s = streams[cam]
        streams[cam] = replace(s, first_s=s.first_s + Fraction(ms, 1000), last_s=s.last_s + Fraction(ms, 1000))
    assert check(streams)["reason"] == "cross-camera skew"
    assert check(streams, Fraction(6, 1000))["max_skew_s"] == 0.006


def test_interior_skew_despite_matching_endpoints(streams):
    for cam, t in [("left_pillar", 84), ("right_pillar", 76)]:
        streams[cam] = replace(streams[cam], pts=(0, 40, t, 120, 160, 200))
    result = check(streams)
    assert not result["ok"] and result["index"] == 2


@pytest.mark.parametrize("n", [0, 2, MAX_FRAMES + 1])
def test_bounded_support(streams, n):
    assert (
        check({cam: replace(s, pts=tuple(range(n))) for cam, s in streams.items()})["reason"]
        == "unsupported window size"
    )


def test_ambiguous_budget_or_missing_camera(streams):
    assert not check(streams, Fraction(1, 50))["ok"]
    del streams["back"]
    assert not check(streams)["ok"]


def test_independent_endpoints_must_also_agree(streams):
    for cam, ms in [("left_pillar", 4), ("right_pillar", -4)]:
        s = streams[cam]
        streams[cam] = replace(s, last_s=s.last_s + Fraction(ms, 1000))
    assert check(streams)["reason"] == "cross-camera endpoint skew"
