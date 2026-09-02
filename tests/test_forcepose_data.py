import json
from pathlib import Path

import numpy as np
import pytest

from pose2sim_pipeline_gui.forcepose_data import (
    ForcePoseSettings, frame_number, prepare_sequence, read_keypoints, short_gap_interpolation,
)
from pose2sim_pipeline_gui.forcepose_bridge import resolve_source_offset


def points(n=26):
    return np.column_stack([np.arange(n) + 200, np.arange(n) + 100, np.ones(n)])


def write_pose(path, detections):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"people": [{"pose_keypoints_2d": x.ravel().tolist()} for x in detections]}), encoding="utf-8")


@pytest.mark.parametrize("model,count", [("Body", 17), ("Body_with_feet", 26), ("Whole_body", 133), ("Lower_body", 26)])
def test_supported_layout_keeps_coco_order(tmp_path, model, count):
    path = tmp_path / "cam01_000001.json"
    write_pose(path, [points(count)])
    xy, confidence = read_keypoints(path, model)
    np.testing.assert_array_equal(xy, points(count)[:17, :2])
    assert confidence.tolist() == [1] * 17


def test_multiple_people_not_silently_selected(tmp_path):
    path = tmp_path / "cam01_000001.json"
    write_pose(path, [points(), points()])
    with pytest.raises(ValueError, match="多人"):
        read_keypoints(path, "Body_with_feet")
    write_pose(path, [np.zeros((26, 3)), points()])
    assert np.isfinite(read_keypoints(path, "Body_with_feet")[0]).all()


def test_layout_mismatch_and_bad_confidence(tmp_path):
    path = tmp_path / "cam01_000001.json"
    pose = points()
    pose[7, 2] = 0.1
    write_pose(path, [pose])
    assert np.isnan(read_keypoints(path, "Body_with_feet")[0][7]).all()
    with pytest.raises(ValueError, match="不一致"):
        read_keypoints(path, "Body")


@pytest.mark.parametrize("fps", [25, 30, 50, 59.94, 60, 120])
def test_resampling_preserves_nonzero_time_and_screen_normalization(fps):
    times = 12 + np.arange(round(4 * fps)) / fps
    pose = np.broadcast_to(np.array([320., 240.]), (len(times), 17, 2)).copy()
    result = prepare_sequence(times, pose, np.arange(len(times)), 640, 480, ForcePoseSettings("cam01.mp4", 71))
    assert result.times[0] == 12
    np.testing.assert_allclose(np.diff(result.times), .02)
    np.testing.assert_allclose(result.coordinates, 0, atol=1e-6)
    assert result.source_frames[0] == 0


def test_short_gaps_only_and_no_endpoint_extrapolation():
    times = np.arange(250) / 50
    pose = np.ones((250, 17, 2))
    pose[0, 0] = np.nan
    pose[20:25, 1] = np.nan
    pose[100:106, 3] = np.nan
    filled, count = short_gap_interpolation(times, pose)
    assert count == 5
    assert np.isnan(filled[0, 0]).all()
    assert np.isfinite(filled[20:25, 1]).all()
    assert np.isnan(filled[100:106, 3]).all()
    result = prepare_sequence(times, pose, np.arange(250), 640, 480, ForcePoseSettings("cam01.mp4", 70))
    assert set(result.segments) == {0, 1}
    assert not np.any((result.times >= 2) & (result.times <= 2.1))


def test_timestamp_holes_split_windows():
    times = np.r_[np.arange(100) / 50, 4 + np.arange(100) / 50]
    result = prepare_sequence(times, np.ones((200, 17, 2)), np.arange(200), 640, 480, ForcePoseSettings("cam01.mp4", 70))
    assert len(result.metadata["segments"]) == 2
    assert len(result.times) == 200


def test_short_segment_not_estimated():
    with pytest.raises(ValueError, match="1.6 秒"):
        prepare_sequence(np.arange(80) / 50, np.ones((80, 17, 2)), np.arange(80), 640, 480, ForcePoseSettings("cam01.mp4", 70))


@pytest.mark.parametrize("mass", [0, -1, float("nan"), float("inf")])
def test_mass_requires_actual_positive_finite_value(mass):
    with pytest.raises(ValueError, match="实际体重"):
        ForcePoseSettings("cam01.mp4", mass).validate()


def test_interval_crop_preserves_global_clock():
    times = np.arange(400) / 50 + 10
    result = prepare_sequence(times, np.ones((400, 17, 2)), np.arange(400), 640, 480,
                              ForcePoseSettings("cam01.mp4", 70, 11, 14))
    assert result.times[0] == 11
    assert result.times[-1] == 14
    assert result.source_frames[0] == 50


def test_sync_offset_inferred_from_matching_detections(tmp_path):
    files = []
    for i in range(3):
        pose = points() + i
        write_pose(tmp_path / "raw" / f"cam01_{i + 11:06d}.json", [pose])
        path = tmp_path / "sync" / f"cam01_{i + 1:06d}.json"
        write_pose(path, [pose])
        files.append(path)
    assert resolve_source_offset(files, tmp_path / "raw") == 10
    assert frame_number(files[0]) == 1
    assert resolve_source_offset(files, tmp_path / "missing") is None


def test_portrait_rotation_matches_opencv_screen_dimensions(tmp_path, monkeypatch):
    from subprocess import CompletedProcess
    from pose2sim_pipeline_gui import forcepose_data as data
    payload = {"streams": [{"width": 1920, "height": 1080, "avg_frame_rate": "60/1",
                            "side_data_list": [{"rotation": 90}]}],
               "frames": [{"best_effort_timestamp_time": str(4 + i / 60)} for i in range(100)]}
    monkeypatch.setattr(data.shutil, "which", lambda _: "ffprobe")
    monkeypatch.setattr(data.subprocess, "run", lambda *args, **kwargs: CompletedProcess([], 0, json.dumps(payload), ""))
    timeline = data.probe_timeline(tmp_path / "portrait.mp4")
    assert (timeline.width, timeline.height) == (1080, 1920)
    assert timeline.times[0] == 0
    assert timeline.fps == 60


def test_source_frame_shape_must_match_timestamps():
    with pytest.raises(ValueError, match="源视频帧号"):
        prepare_sequence(np.arange(100) / 50, np.ones((100, 17, 2)), np.arange(90), 640, 480,
                         ForcePoseSettings("cam01.mp4", 70))
