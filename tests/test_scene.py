"""Optional scene layer: road corridor, tracking, full map, flicker, clay, CLI wiring."""

import json

import numpy as np
import pytest
from PIL import Image
from splatfix import make_ply, path_dict, write_path

from tsplat.scene import Options, actors, clay, compare, flicker, fullmap, road, signals, signs
from tsplat.scene import run as scene_run
from tsplat.scene.geometry import frames


def test_iou_and_hungarian_tracks_same_class():
    assert actors.iou([0, 0, 1, 1], [0, 0, 1, 1]) == 1
    assert actors.iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0
    dets = [
        {"t": 0.0, "class": "car", "box": [0.4, 0.4, 0.6, 0.7], "score": 1, "cam": "front"},
        {"t": 0.2, "class": "car", "box": [0.41, 0.41, 0.61, 0.71], "score": 1, "cam": "front"},
        {"t": 0.4, "class": "car", "box": [0.42, 0.42, 0.62, 0.72], "score": 1, "cam": "front"},
        {"t": 0.0, "class": "truck", "box": [0.1, 0.2, 0.3, 0.5], "score": 1, "cam": "front"},
        {"t": 0.2, "class": "truck", "box": [0.11, 0.21, 0.31, 0.51], "score": 1, "cam": "front"},
    ]
    tracks = actors.associate(dets)
    assert {t["class"] for t in tracks} == {"car", "truck"}
    assert all(len(t["samples"]) >= 2 for t in tracks)


def test_corridor_is_metric_and_paints_lane_marks():
    mesh = road.corridor(path_dict(n=21, step=1.0, mpu=1.0))
    assert mesh["lengthM"] == 20
    assert mesh["vertices"].shape[1] == 3 and mesh["faces"].shape[1] == 3
    tex = np.zeros((64, 256, 3), np.uint8)
    im = road._paint_lanes(tex, mesh["laneFrac"])
    arr = np.asarray(im)
    assert arr[0, 128].sum() > 400  # dashed centre
    assert arr[0, 2].sum() > 0  # shoulder


def test_clay_lanes_follow_the_path():
    path = path_dict()
    lanes = clay.lane_polylines(path)
    assert len(lanes) == 2 and len(lanes[0]) == 21
    xs = [p[0] for p in lanes[0]]
    assert min(xs) < 0 < max([p[0] for p in lanes[1]])


def test_traffic_light_blobs_stack():
    rgb = np.zeros((240, 240, 3), np.uint8)
    rgb[20:26, 118:124] = (220, 20, 20)
    rgb[36:42, 118:124] = (20, 200, 40)
    blobs = signals.hsv_blobs(rgb)
    assert len(blobs) >= 1
    heads = signals.stack_heads(np.array([[0.5, 0.12, 0, 0.02], [0.5, 0.20, 1, 0.02]]))
    assert heads and heads[0]["u"] == 0.5


def test_fullmap_stitches_consecutive_windows(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_path(a / "viewer" / "path.json", n=5, step=1.0)
    write_path(b / "viewer" / "path.json", n=5, step=1.0)
    out = fullmap.stitch([a, b], tmp_path / "fullmap.json")
    data = json.loads((tmp_path / "fullmap.json").read_text())
    assert out["sections"] == 2 and data["sections"][1]["t0"] > 0
    assert len(data["frames"]) == 10


def test_fullmap_rescales_metres_per_unit(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_path(a / "viewer" / "path.json", n=5, step=1.0, mpu=1.0)
    write_path(b / "viewer" / "path.json", n=5, step=1.0, mpu=2.0)
    fullmap.stitch([a, b], tmp_path / "fullmap.json")
    data_a = json.loads((a / "viewer" / "fullmap.json").read_text())
    data_b = json.loads((b / "viewer" / "fullmap.json").read_text())
    assert data_a["metresPerUnit"] == 1.0 and data_b["metresPerUnit"] == 2.0
    zs_a = [f["p"][2] for f in data_a["frames"]]
    zs_b = [f["p"][2] for f in data_b["frames"]]
    # 4 m + 8 m of travel; first-run units keep metres, second-run units are half size
    assert zs_a[-1] == pytest.approx(12.0, abs=0.05)
    assert zs_b[-1] == pytest.approx(4.0, abs=0.05)
    assert zs_b[0] == pytest.approx(-2.0, abs=0.05)


def test_flicker_score_on_two_frames(tmp_path):
    folder = tmp_path / "frames"
    folder.mkdir()
    Image.new("RGB", (8, 8), (10, 10, 10)).save(folder / "000.png")
    Image.new("RGB", (8, 8), (20, 10, 10)).save(folder / "001.png")
    s = flicker.score(flicker.load_frames(folder))
    assert s["pairs"] == 1 and s["mean"] > 0 and s["flicker"] == round(s["mean"] / 255.0, 6)


def test_compare_layout_one_frame(tmp_path):
    work = tmp_path / "w"
    write_path(work / "viewer" / "path.json")
    (work / "images" / "front").mkdir(parents=True)
    Image.new("RGB", (64, 48), (30, 40, 50)).save(work / "images" / "front" / "000.jpg")
    chase = tmp_path / "chase.png"
    Image.new("RGB", (64, 48), (80, 90, 100)).save(chase)
    out = work / "compare.png"
    compare.compare(work, [chase], out, fps=1)
    im = Image.open(out)
    assert im.size == compare.SIZE


def test_scene_run_writes_road_and_clay(tmp_path):
    from tsplat import splats

    work = tmp_path / "drive"
    write_path(work / "viewer" / "path.json")
    splats.write_ply(work / "viewer" / "scene.ply", make_ply([[0, 0, z] for z in range(21)]))
    summary = scene_run(work, Options(floaters=False, vehicles=False, lights=False, signs=False))
    assert "road.json" in summary["wrote"] and "clay.json" in summary["wrote"]
    assert (work / "viewer" / "road.png").is_file()
    assert json.loads((work / "viewer" / "fullmap.json").read_text())["sections"]


def test_cli_scene_flicker_map_reality(tmp_path, monkeypatch, capsys):
    from tsplat import __main__ as cli
    from tsplat import splats

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OTRV_SKIP_DOCTOR", "1")
    work = tmp_path / "work" / "d"
    work.mkdir(parents=True)
    (work / "meta.json").write_text("{}")
    write_path(work / "viewer" / "path.json")
    splats.write_ply(work / "viewer" / "scene.ply", make_ply([[0, 0, z] for z in range(21)]))
    cli.main(["scene", "d", "--no-floaters", "--no-vehicles", "--no-lights", "--no-signs"])
    assert (work / "viewer" / "road.json").is_file()
    frames = work / "render" / "splat"
    frames.mkdir(parents=True)
    Image.new("RGB", (8, 8), (0, 0, 0)).save(frames / "0.png")
    Image.new("RGB", (8, 8), (8, 0, 0)).save(frames / "1.png")
    cli.main(["flicker", "d"])
    out = capsys.readouterr().out
    assert "flicker:" in out
    cli.main(["map", "d"])
    assert (work / "viewer" / "fullmap.json").is_file()
    cli.main(["reality", "d", "--skip-recon", "--skip-scene", "--no-view"])
    assert "PROGRESS" in capsys.readouterr().out


def test_sign_panels_json_serializable():
    rgb = np.zeros((80, 80, 3), np.uint8)
    rgb[20:50, 20:50] = (220, 180, 20)
    found = signs.panels(rgb)
    json.dumps(found)
    assert found
    assert type(found[0]["diamond"]) is bool


def test_load_detections_maps_frame_index_to_path_time(tmp_path):
    path = path_dict(n=5, step=1.0)
    (tmp_path / "detections.json").write_text(
        json.dumps(
            {
                "frames": [
                    {
                        "cam": "front",
                        "i": 2,
                        "objects": [{"class": "car", "box": [0.4, 0.4, 0.6, 0.7], "score": 1}],
                    }
                ]
            }
        )
    )
    t, *_ = frames(path)
    dets = actors.load_detections(tmp_path, None, times=t)
    assert dets[0]["t"] == t[2]


def test_project_front_fills_texture_columns(tmp_path):
    work = tmp_path / "w"
    write_path(work / "viewer" / "path.json", n=8, step=1.0)
    front = work / "images" / "front"
    front.mkdir(parents=True)
    Image.new("RGB", (64, 48), (200, 20, 20)).save(front / "000.jpg")
    mesh = road.corridor(path_dict(n=8, step=1.0))
    im = road.project_front(work, mesh, size=(128, 32))
    arr = np.asarray(im)
    red = arr[:, :, 0] > 140
    assert red.mean() > 0.12
    assert red.any(axis=0).sum() > 20  # more than the 9 lattice columns


def test_frames_helper_matches_path():
    path = path_dict(n=4, step=2.0)
    t, pos, fwd, ego = frames(path)
    assert len(t) == 4 and pos[-1, 2] == 6 and np.allclose(fwd[0], [0, 0, 1])
    assert ego.mpu == 1.0
