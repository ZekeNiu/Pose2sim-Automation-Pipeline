"""Regression checks for the distinction between video provenance and synchronization."""

from threading import Event
from types import SimpleNamespace
import json
import os

import numpy as np
import pytest

from pose2sim_pipeline_gui import live_sources as sources
from pose2sim_pipeline_gui.lab_replay import Decoder


def _frame(trial, layer, number, *people, camera="cam01"):
    folder = trial / layer / f"{camera}_json"
    folder.mkdir(parents=True, exist_ok=True)
    data = {"people": [{"pose_keypoints_2d": [p + 3.25, 100.0, .87]} for p in people]}
    path = folder / f"{camera}_{number:06d}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def trial(tmp_path):
    video = tmp_path / "videos/cam01.mp4"
    track = tmp_path / "pose-3d/test.trc"
    video.parent.mkdir()
    video.write_bytes(b"empty file, decoding is stubbed")
    for n in range(12):
        _frame(tmp_path, "pose", n, n, n + 20)
    for n in range(9):
        _frame(tmp_path, "pose-sync", n, n + 3, n + 23)
        _frame(tmp_path, "pose-associated", n, n + 3)
    track.parent.mkdir()
    track.touch()
    return tmp_path, video, track


def test_mapping_accepts_reordered_subset_and_rejects_legacy_raw_fallback(trial):
    folder, video, track = trial
    assert not sources.pairing_warnings(folder)
    result = sources.check_frame_mapping(video, track, Event())
    assert result.mapping.offset == 3 and result.mapping.verified == frozenset(range(9))
    for n in range(9):
        _frame(folder, "pose-associated", n, n)
    track.touch()
    result = sources.check_frame_mapping(video, track, Event())
    assert result.mapping is None and result.reason == "同步与匹配冲突"
    assert sources.pairing_warnings(folder) == {"cam01": "同步与匹配冲突"}
    # Live inference still bases its camera offsets solely on synchronized data.
    assert sources._matched_offset(video, None, Event()).offset == 3


def test_report_sampling_is_bounded_and_never_authorizes_playback(trial, monkeypatch):
    folder, video, track = trial
    visited = set()
    original = sources._identities

    def count(path):
        visited.add(path)
        return original(path)

    monkeypatch.setattr(sources, "_identities", count)
    assert not sources.pairing_warnings(folder)
    assert len(visited) <= 12
    untasted = next(p for p in (folder / "pose-associated/cam01_json").glob("*.json") if p not in visited)
    n = int(untasted.stem.split("_")[-1])
    _frame(folder, "pose-associated", n, n)
    track.touch()
    assert sources.check_frame_mapping(video, track, Event()).reason == "同步与匹配冲突"


def test_newer_video_and_conflicting_association_remain_distinct(trial):
    folder, video, track = trial
    t = track.stat().st_mtime + 10
    os.utime(video, (t, t))
    result = sources.check_frame_mapping(video, track, Event())
    assert result.reason == "录像晚于检测" and "副本" in result.detail
    assert sources.pairing_warnings(folder) == {"cam01": "录像晚于检测"}
    for n in range(9):
        _frame(folder, "pose-associated", n, n)
    track.touch()
    assert sources.pairing_warnings(folder) == {"cam01": "录像晚于检测、同步与匹配冲突"}
    assert sources._matched_offset(video, track, Event()) is None


def test_unverified_preview_requires_explicit_option(trial, monkeypatch):
    import cv2

    folder, video, track = trial
    _frame(folder, "pose-associated", 4, 4)
    track.touch()
    decoder = Decoder(folder, track)

    class MockVideo:
        def get(self, key):
            return 60

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: MockVideo())
    calls = []

    def read(path, index):
        calls.append((path, index))
        return np.zeros((10, 10, 3), np.uint8)

    monkeypatch.setattr(decoder, "_grab", read)
    try:
        _, display = decoder._read(0, 1 / 60, 1, (0,), False)
        assert not calls and display[0][1] is None and "同步与匹配冲突" in display[0][0]
        assert "第 4 帧" in decoder.guidance(0, 1) and "估看" in decoder.guidance(0, 1)
        _, approximate = decoder._read(0, 1 / 60, 1, (0,), True)
        assert calls == [(video, 1)] and approximate[0][1] is not None
        assert "估看" in approximate[0][0] and "未核对" in approximate[0][0]
    finally:
        decoder.close()


def test_distinguishes_missing_frame_timestamp_and_trajectory(trial):
    folder, _, track = trial
    _frame(folder, "pose-associated", 1)
    track.touch()
    decoder = Decoder(folder, track)
    without_track = Decoder(folder, None)
    try:
        _, images = decoder._read(0, 1 / 60, 1, (0,), False)
        assert "本帧缺少对应" in images[0][0]
        assert "相邻帧" in decoder.guidance(0, 1)
        assert not decoder.guidance(0, 2)
        _, images = decoder._read(0, 1 / 60, None, (0,), False)
        assert "时间不一致" in images[0][0]
        _, images = without_track._read(0, 1 / 60, None, (0,), False)
        assert "缺配套轨迹" in images[0][0]
    finally:
        decoder.close()
        without_track.close()


def test_association_guard_accepts_selected_people_and_empty_slots(trial):
    folder, video, track = trial
    selected = _frame(folder, "pose-associated", 4, 27, 7)
    data = json.loads(selected.read_text(encoding="utf-8"))
    data["people"].insert(1, {})  # Pose2Sim leaves an empty slot for an excluded camera.
    selected.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _frame(folder, "pose-associated", 5)
    track.touch()
    sources.validate_association(folder, sync_required=True)
    assert sources.check_frame_mapping(video, track, Event()).mapping.offset == 3
    _frame(folder, "pose-associated", 4, 27, 4)
    sources.validate_association(folder, frame_range=[0, 4])
    with pytest.raises(ValueError, match="cam01 第 4 帧人物匹配"):
        sources.validate_association(folder)


def test_association_guard_distinguishes_skipped_and_missing_sync(trial):
    folder, _, _ = trial
    missing = folder / "pose-sync" / "cam01_json" / "cam01_000004.json"
    missing.unlink()
    with pytest.raises(ValueError, match="cam01 第 4 帧缺少对应"):
        sources.validate_association(folder)
    (folder / "pose-sync").rename(folder / "backup")
    sources.validate_association(folder)
    with pytest.raises(ValueError, match="cam01 第 0 帧缺少对应"):
        sources.validate_association(folder, sync_required=True)


def test_preflight_only_stops_on_conflicting_internal_hole(tmp_path):
    # cam2 precedes cam10 in the upstream numeric camera order.
    for n in range(10):
        _frame(tmp_path, "pose", n, n, camera="cam10")
        _frame(tmp_path, "pose", n, n, camera="cam2")
        _frame(tmp_path, "pose-sync", n, n + 2, camera="cam10")
        if 1 < n < 8:
            _frame(tmp_path, "pose-sync", n, n, camera="cam2")
    sources.check_sync_gaps(tmp_path)
    (tmp_path / "pose-sync/cam2_json/cam2_000004.json").unlink()
    sources.check_sync_gaps(tmp_path, frame_range=[0, 4])
    with pytest.raises(ValueError, match="cam2 第 4 帧缺少同步记录.*cam10"):
        sources.check_sync_gaps(tmp_path)
    _frame(tmp_path, "pose-sync", 4, 4, 6, camera="cam10")
    sources.check_sync_gaps(tmp_path)
    _frame(tmp_path, "pose-sync", 4, 4, camera="cam10")
    sources.check_sync_gaps(tmp_path)


def test_verified_negative_target_is_not_an_estimate(trial):
    folder, _, track = trial
    for n in range(9):
        group = [n - 2] if n >= 2 else []
        _frame(folder, "pose-associated", n, *group)
        _frame(folder, "pose-sync", n, *group)
    track.touch()
    decoder = Decoder(folder, track)
    try:
        for estimate in (False, True):
            _, images = decoder._read(0, 1 / 60, 1, (0,), estimate)
            assert images[0][1] is None and "早于录像起点" in images[0][0]
        assert "估看" not in decoder.guidance(0, 1)
        assert not decoder.guidance(0, 2)
    finally:
        decoder.close()


def test_pipeline_validates_each_fresh_association_before_triangulating(trial, monkeypatch):
    from pose2sim_pipeline_gui import pipeline_cli
    import sys

    folder, _, _ = trial
    _frame(folder, "pose-associated", 4, 4)
    (folder / "Config.toml").touch()
    stages = []
    fake = SimpleNamespace(
        **{name: (lambda name=name: stages.append(name)) for name in pipeline_cli.DEFAULT_STEPS},
        config_dicts=[
            {"project": {"project_dir": str(folder), "frame_range": [0, 4]}},
            {"project": {"project_dir": str(folder)}},
        ],
    )
    monkeypatch.chdir(folder)
    monkeypatch.setitem(sys.modules, "Pose2Sim.Pose2Sim", SimpleNamespace(Pose2SimPipeline=lambda _: fake))
    steps = ["synchronization", "personAssociation", "triangulation"]
    with pytest.raises(ValueError, match="cam01 第 4 帧人物匹配"):
        pipeline_cli.run_steps(folder, steps)
    assert stages == steps[:2]
    stages.clear()
    # Hardware-synchronized recordings and previously reviewed 2D data are separate paths.
    pipeline_cli.run_steps(folder, steps, skip_synchronization=True)
    pipeline_cli.run_steps(folder, ["triangulation"])
    assert stages == ["personAssociation", "triangulation", "triangulation"]
