import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tsplat.prep import RIG
from tsplat.rig_check import check_rig


@pytest.fixture
def rig():
    # Synthetic ground truth only. Production prep values are approximate priors.
    expected = {}
    for cam, (yaw, centre) in RIG.items():
        if cam != "front":
            m = np.eye(4)
            m[:3, :3] = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
            m[:3, 3] = centre
            expected[cam] = m
    refs = []
    for t in range(4):
        front = np.eye(4)
        front[:3, :3] = Rotation.from_euler("xyz", [12, 17 * t, -33], degrees=True).as_matrix()
        front[:3, 3] = [t * t, 2, 3 * t]
        for cam in RIG:
            pose = front @ expected.get(cam, np.eye(4))
            pose[:3, 3] /= 2.5
            refs.append({"camera": cam, "t": t, "c2w": pose.round(6).tolist()})
    return dict(
        convention="opencv c2w (x right, y down, z forward); intrinsics in pixels", metresPerUnit=2.5, references=refs
    ), expected


def check(views, expected):
    return check_rig(views, expected, max_m=0.02, max_deg=0.5)


def test_moving_rig(rig):
    rig[0]["references"].reverse()
    assert check(*rig) == dict(ok=True, timestamps=4, complete=4, supported=4, confidence=1.0)


@pytest.mark.parametrize("error", ["missing", "translation", "rotation"])
def test_one_bad_frame_rejects(rig, error):
    refs = rig[0]["references"]
    m = np.array(refs[-1]["c2w"])
    if error == "missing":
        refs.pop()
    elif error == "translation":
        refs[-1]["c2w"][0][3] += 0.01  # 2.5 cm
    else:
        m[:3, :3] = m[:3, :3] @ Rotation.from_euler("z", 0.6, degrees=True).as_matrix()
        refs[-1]["c2w"] = m.tolist()
    result = check(*rig)
    assert not result["ok"]
    assert result["confidence"] == 0.75


@pytest.mark.parametrize("count", [0, 1, 2])
def test_insufficient_support(rig, count):
    del rig[0]["references"][6 * count :]
    assert not check(*rig)["ok"]


def test_wrong_scale_and_inverted_extrinsics(rig):
    views, expected = rig
    assert not check(views, {cam: np.linalg.inv(m) for cam, m in expected.items()})["ok"]
    views["metresPerUnit"] = 1
    assert not check(*rig)["ok"]


@pytest.mark.parametrize("error", ["duplicate", "reflection", "nan", "convention"])
def test_invalid_inputs(rig, error):
    views, _ = rig
    refs = views["references"]
    if error == "duplicate":
        refs.append(refs[0])
    elif error == "reflection":
        refs[0]["c2w"] = np.diag([-1, 1, 1, 1]).tolist()
    elif error == "nan":
        refs[0]["c2w"][0][3] = np.nan
    else:
        views["convention"] = "w2c"
    with pytest.raises(ValueError):
        check(*rig)


@pytest.mark.parametrize("field", ["metresPerUnit", "max_m", "max_deg", "t"])
@pytest.mark.parametrize("bad", [True, np.bool_(True), "1", None, [1], np.array(1), 1 + 0j])
def test_reject_non_numeric_scalars(rig, field, bad):
    views, expected = rig
    # Unit scale and three timestamps so True and (False, True, 2) would
    # otherwise be indistinguishable from a valid, fully supported window.
    views["metresPerUnit"] = 1
    views["references"] = views["references"][:18]
    for ref in views["references"]:
        pose = np.array(ref["c2w"])
        pose[:3, 3] *= 2.5
        ref["c2w"] = pose.tolist()
    limits = dict(max_m=1, max_deg=1)
    assert check_rig(views, expected, **limits)["ok"]
    if field == "t":
        for ref in views["references"]:
            ref["t"] = (False if bad is True else 0, bad, 2)[ref["t"]]
    elif field == "metresPerUnit":
        views[field] = bad
    else:
        limits[field] = bad
    with pytest.raises(ValueError):
        check_rig(views, expected, **limits)


@pytest.mark.parametrize("bad", [True, "1"])
def test_reject_coercible_pose_entries(rig, bad):
    rig[0]["references"][0]["c2w"][3][3] = bad
    with pytest.raises(ValueError):
        check(*rig)
