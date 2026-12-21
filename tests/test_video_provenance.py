"""The clip, the 2D sequence, and the sync mapping are independent checks."""
import hashlib
import json
import os
from threading import Event

import pytest

from pose2sim_pipeline_gui import live_sources as frames
from pose2sim_pipeline_gui.lab_replay import Decoder


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def touch_new(video, track):
    after = track.stat().st_mtime_ns + 5_000_000_000
    os.utime(video, ns=(after, after))


@pytest.fixture
def recording(tmp_path, monkeypatch):
    from pose2sim_pipeline_gui import paths
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    trial = tmp_path / "projects" / "冬训" / "右侧试跳"
    video = trial / "videos/right.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"same content")
    for layer, delta in (("pose", 0), ("pose-sync", 1), ("pose-associated", 1)):
        for n in range(4 - delta):
            record(trial / layer / f"right_json/right_{n:06}.json",
                   {"people": [{"pose_keypoints_2d": [n+delta, 2, 1]}]})
    track = trial / "pose-3d/t.trc"
    track.parent.mkdir()
    track.touch()
    return trial, video, track


@pytest.mark.parametrize("kind", ["single", "batch", "edited"])
def test_identical_media_after_copy_still_needs_all_sync_mappings(recording, kind):
    trial, video, track = recording
    if kind == "edited":
        record(trial / "source/pose_editor.json", {"video_sha256": {video.name: sha(video)}})
    else:
        root = trial if kind == "single" else trial.parent
        record(root / "source/motionlab_inputs.json", {video.relative_to(root).as_posix(): sha(video)})
    touch_new(video, track)
    assert frames.pairing_warnings(trial) == {}
    assert frames.check_frame_mapping(video, track, Event()).mapping.offset == 1
    assert frames.check_frame_mapping(video, None, Event()).mapping.offset == 1
    record(trial / "pose-sync/right_json/right_000001.json", {"people": []})
    assert frames.check_frame_mapping(video, track, Event()).reason == "同步与匹配冲突"
    assert frames.pairing_warnings(trial) == {"right": "同步与匹配冲突"}


def test_preserving_size_and_time_cannot_hide_replacement(recording):
    trial, video, track = recording
    record(trial / "source/motionlab_inputs.json", {"videos/right.mp4": sha(video)})
    before = video.stat()
    video.write_bytes(b"fake content")
    assert video.stat().st_size == before.st_size
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert frames.check_frame_mapping(video, track, Event()).reason == "录像内容不符"
    assert frames._matched_offset(video, None, Event()) is None
    assert frames.pairing_warnings(trial) == {"right": "录像内容不符"}


def test_old_project_reimport_with_original_file_dates_is_checked(recording):
    trial, video, track = recording
    marker = trial / "source/videos/.imported"
    marker.parent.mkdir(parents=True)
    marker.touch()
    touch_new(marker, track)
    assert frames._matched_offset(video, track, Event()) is None


def test_video_evidence_cannot_override_newer_2d_or_conflicting_edit(recording):
    trial, video, track = recording
    record(trial / "source/motionlab_inputs.json", {"videos/right.mp4": sha(video)})
    touch_new(video, track)
    touch_new(trial / "pose-associated/right_json/right_000001.json", track)
    assert frames.check_frame_mapping(video, track, Event()).reason == "轨迹早于匹配"
    record(trial / "source/pose_editor.json", {"video_sha256": {video.name: "0"*64}})
    assert frames._matched_offset(video, None, Event()) is None


@pytest.mark.parametrize("saved", [[], {}, {"videos/other.mp4": "0"*64}, {"videos/right.mp4": "bad"}])
def test_missing_or_corrupt_manifest_never_licenses_a_camera(recording, saved):
    trial, video, track = recording
    record(trial / "source/motionlab_inputs.json", saved)
    assert frames._matched_offset(video, track, Event()) is None


def test_decoder_drops_cached_images_on_replacement(recording, monkeypatch):
    import cv2
    trial, video, track = recording
    record(trial / "source/motionlab_inputs.json", {"videos/right.mp4": sha(video)})
    decoder = Decoder(trial, track)
    monkeypatch.setattr(cv2, "VideoCapture", lambda _: type("Clip", (), {"release": lambda self: None})())
    monkeypatch.setattr(decoder, "_grab", lambda *args: "image")
    try:
        assert decoder._read(0, 0, 0, (0,), False)[1][0][1] == "image"
        video.write_bytes(b"replacement")
        assert decoder._read(1, 0, 1, (0,), False)[1][0][1] is None
        assert "录像内容不符" in decoder.guidance(0, 1) or decoder.checks[0].reason == "录像内容不符"
    finally:
        decoder.close()


def test_legacy_cache_rechecks_changed_detections_and_does_not_mask_sync(recording, monkeypatch):
    from pose2sim_pipeline_gui import legacy_overlay, video_provenance as proof

    trial, video, track = recording
    overlay = trial / "pose/right_pose.mp4"
    overlay.write_bytes(b"annotated")
    touch_new(video, track)
    calls = []

    def rebuild(*args):
        calls.append(args[0])
        return len(calls) == 1

    monkeypatch.setattr(legacy_overlay, "matches_overlay", rebuild)
    assert frames.check_frame_mapping(video, track, Event()).mapping.offset == 1
    assert frames.check_frame_mapping(video, track, Event()).mapping.offset == 1
    assert calls == [video] and proof._cache(video).is_file()
    assert not frames.pairing_warnings(trial)
    raw = trial / "pose/right_json/right_000000.json"
    record(raw, {"people": []})
    assert frames.check_frame_mapping(video, track, Event()).mapping is None
    assert len(calls) == 2
    record(trial / "pose-sync/right_json/right_000000.json", {"people": []})
    assert frames.check_frame_mapping(video, track, Event()).reason == "同步与匹配冲突"


def test_duplicate_encoding_needs_exact_output_and_timeline(recording, monkeypatch):
    import shutil
    from pose2sim_pipeline_gui import video_provenance as proof
    from pose2sim_pipeline_gui.video import normalize_video
    import cv2
    import numpy as np

    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("ffmpeg unavailable")
    trial, video, track = recording
    retained = trial / "source/videos" / video.name
    retained.parent.mkdir(parents=True)

    def clip(path, flip=False):
        with_writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (80, 48))
        try:
            for i in range(4):
                frame = np.zeros((48, 80, 3), dtype=np.uint8)
                frame[8:28, i * 12:20 + i * 12] = 230
                with_writer.write(cv2.flip(frame, 1) if flip else frame)
        finally:
            with_writer.release()

    clip(retained)
    record(trial / "source/motionlab_inputs.json", {"videos/right.mp4": sha(retained)})
    normalize_video(retained, video)
    assert sha(video) != sha(retained)
    original_bytes = video.read_bytes()
    assert frames.check_frame_mapping(video, track, Event()).mapping.offset == 1
    proof._cache(video).unlink()
    with monkeypatch.context() as m:
        from pose2sim_pipeline_gui import forcepose_data
        probe = forcepose_data.probe_timeline

        def wrong_pts(clip):
            timeline = probe(clip)
            if clip == video:
                timeline.times[1] += .001
            return timeline

        m.setattr(forcepose_data, "probe_timeline", wrong_pts)
        assert frames._matched_offset(video, track, Event()) is None
        assert not proof._cache(video).exists()
    # A different recording even with identical timing and resolution.
    other = trial / "other.mp4"
    clip(other, True)
    normalize_video(other, video)
    assert frames._matched_offset(video, track, Event()) is None
    video.write_bytes(original_bytes)
    assert frames._matched_offset(video, track, Event()).offset == 1
    stop = Event()
    stop.set()
    assert frames._matched_offset(video, track, stop) is None


def test_cached_video_not_used_after_file_changes_during_check(recording, monkeypatch):
    from pose2sim_pipeline_gui import video_provenance as proof
    trial, video, track = recording
    record(trial / "source/motionlab_inputs.json", {"videos/right.mp4": sha(video)})
    original = proof._digest

    def changed(path, stop):
        value = original(path, stop)
        video.write_bytes(b"changed while reading")
        return value

    monkeypatch.setattr(proof, "_digest", changed)
    assert frames._matched_offset(video, track, Event()) is None
