from dataclasses import replace
from unittest import TestCase

import numpy as np

from tsplat.ingest import CAMS
from tsplat.visibility import View, evaluate


class TestVisibility(TestCase):
    def setUp(self):
        # Six translated pinholes share two landmarks. At depth 10, one
        # world unit is ten pixels. Expected pixels are independent of evaluate.
        self.points = {"a": (0, 0, 10), "b": (1, 1, 10), "blind": (0, 0, 8)}
        self.views = {}
        for i, cam in enumerate(CAMS):
            matrix = np.array([[100, 0, 80, -100 * i], [0, 100, 60, 0], [0, 0, 1, 0]])
            self.views[cam] = View(
                matrix,
                160,
                120,
                {"a": (80 - 10 * i, 60), "b": (90 - 10 * i, 70)},
                frozenset({"moving"}),
                frozenset({"blind"}),
            )

    def score(self, coverage=1, limit=0):
        return evaluate(self.points, self.views, min_coverage=coverage, max_error_px=limit)

    def test_perfect_shared_geometry(self):
        report = self.score()
        assert report["failures"] == []
        assert set(report["per_camera"]) == set(CAMS)
        for row in report["per_camera"].values():
            assert row == {
                "observed_static": 2,
                "covered_static": 2,
                "coverage": 1,
                "unsupported": 1,
                "dynamic": 1,
                "dynamic_artifacts": 0,
                "max_error_px": 0,
            }

    def test_single_bad_view_cannot_average_away(self):
        self.views["back"].projection[:2, 3] += [30, 40]
        report = self.score(limit=4.99)
        assert report["failures"] == ["back: reprojection error"]
        assert report["per_camera"]["back"]["max_error_px"] == 5
        assert self.score(limit=5)["failures"] == []

    def test_missing_behind_and_right_boundary_do_not_count(self):
        del self.points["b"]
        for point in (None, (0, 0, -10), (0, 0, 0), (8, 0, 10)):
            if point:
                self.points["b"] = point
            report = self.score()
            row = report["per_camera"]["front"]
            assert row["coverage"] == 0.5
            assert row["max_error_px"] == 0
            assert "front: insufficient static coverage" in report["failures"]
            expected = []
            if point == (8, 0, 10):
                # Off the front edge but still visible and misplaced in the other views.
                expected = [f"{cam}: reprojection error" for cam in CAMS if cam != "front"]
            assert self.score(coverage=0.5)["failures"] == expected

    def test_motion_is_separate_from_static_error(self):
        self.points["moving"] = (0, 0, 10)
        report = self.score()
        assert report["failures"] == [f"{cam}: dynamic leakage" for cam in CAMS]
        for row in report["per_camera"].values():
            assert row["dynamic_artifacts"] == 1
            assert row["coverage"] == 1 and row["max_error_px"] == 0

    def test_absent_view_and_no_observations_fail_closed(self):
        del self.views["back"]
        self.views["front"] = replace(self.views["front"], static={})
        report = self.score()
        assert set(report["failures"]) == {"back: missing view", "front: insufficient static coverage"}
        row = report["per_camera"]["front"]
        assert row["coverage"] is None and row["max_error_px"] is None

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.score(limit=float("nan"))
        self.points["a"] = (0, 0, float("nan"))
        with self.assertRaises(ValueError):
            self.score()
        self.views["front"] = replace(self.views["front"], dynamic=frozenset({"a"}))
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.score()

    def test_homogeneous_overflow_cannot_fake_zero_error(self):
        self.points["far"] = (1, 1, 2)
        self.views["front"] = replace(self.views["front"], projection=1e308 * np.eye(3, 4), static={"far": (0, 0)})
        with self.assertRaisesRegex(ValueError, "nonfinite projection"):
            self.score()

    def test_normalization_overflow_cannot_hide_as_missing(self):
        self.points["near"] = (10, 1, 1e-308)
        self.views["front"] = replace(
            self.views["front"], projection=np.eye(3, 4), static={"a": (0, 0), "near": (1, 1)}
        )
        with self.assertRaisesRegex(ValueError, "nonfinite projection"):
            self.score(coverage=0.5)

    def test_conflicting_motion_labels_even_outside_frame(self):
        # b projects beyond this crop, so counting visible artifacts alone misses it.
        self.views["back"] = replace(self.views["back"], width=75, static={"a": (70, 60)}, dynamic=frozenset({"b"}))
        with self.assertRaisesRegex(ValueError, "conflicting motion labels"):
            self.score()

    def test_unsupported_is_view_specific(self):
        self.views["back"] = replace(self.views["back"], static={"a": (70, 60)}, unsupported=frozenset({"b"}))
        assert self.score()["failures"] == []
