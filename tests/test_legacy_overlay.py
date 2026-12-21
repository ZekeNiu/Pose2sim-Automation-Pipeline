"""Exercise the historical OpenCV overlay path without any project footage."""
from __future__ import annotations

from contextlib import contextmanager
import json
from threading import Event

import cv2
import numpy as np
import pytest

from pose2sim_pipeline_gui import legacy_overlay as legacy


@contextmanager
def _writer(path):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (192, 144))
    try:
        if not writer.isOpened():
            pytest.skip("OpenCV has no mp4v encoder")
        yield writer
    finally:
        writer.release()


@pytest.fixture
def clip(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from Pose2Sim import common, skeletons

    trial = tmp_path / "批次" / "不同试次"
    video = trial / "source/videos/侧面.mp4"
    pose = trial / "pose"
    overlay = pose / "侧面_pose.mp4"
    video.parent.mkdir(parents=True)
    (pose / "侧面_json").mkdir(parents=True)
    (trial.parent / "Config.toml").write_text('[pose]\npose_model="Body"', encoding="utf-8")
    (trial / "Config.toml").write_text('[pose]\nblur_faces=false', encoding="utf-8")
    with _writer(video) as writer:
        for i in range(8):
            frame = np.full((144, 192, 3), (28, 34, 10 + i * 20), np.uint8)
            cv2.circle(frame, (50 + i * 9, 55), 20, (224, 133, 56), -1)
            writer.write(frame)
    raw = {}
    reader = cv2.VideoCapture(str(video))
    try:
        with _writer(overlay) as writer:
            for i in range(8):
                ok, frame = reader.read()
                assert ok
                points = np.array([[42 + j * 5 + i, 42 + (j * 7) % 65, 0.85] for j in range(17)])
                data = {"people": [{"pose_keypoints_2d": points.ravel().tolist()}]}
                raw[i] = pose / "侧面_json" / f"侧面_{i:06d}.json"
                raw[i].write_text(json.dumps(data), encoding="utf-8")
                x, y, scores = ([column] for column in points.T)
                common.draw_bounding_box(frame, x, y, colors=common.colors, fontSize=2, thickness=common.thickness)
                common.draw_keypts(frame, x, y, scores, cmap_str="RdYlGn")
                common.draw_skel(frame, x, y, skeletons.COCO_17)
                writer.write(frame)
    finally:
        reader.release()
    return video, raw, overlay


def test_rebuild_batch_overlay_and_reject_last_frame_change(clip, tmp_path, monkeypatch):
    video, raw, overlay = clip
    scratch = tmp_path / "临时目录"
    scratch.mkdir()
    monkeypatch.setattr(legacy.tempfile, "tempdir", str(scratch))
    original = overlay.read_bytes()
    assert legacy.matches_overlay(video, dict(reversed(raw.items())), overlay, Event())
    raw[7].write_text('{"people":[]}', encoding="utf-8")
    assert not legacy.matches_overlay(video, raw, overlay, Event())
    assert overlay.read_bytes() == original
    assert not list(scratch.iterdir())


def test_requires_whole_file_equality_even_when_decoded_frames_match(clip):
    video, raw, overlay = clip
    with overlay.open("ab") as stream:
        stream.write(b"extra bytes")
    assert not legacy.matches_overlay(video, raw, overlay, Event())


def test_excludes_unsupported_models_cancelled_partial_and_missing_clips(clip, monkeypatch):
    video, raw, overlay = clip
    monkeypatch.setattr(legacy.subprocess, "Popen", lambda *a, **k: pytest.fail("unexpected renderer"))
    cancelled = Event()
    cancelled.set()
    assert not legacy.matches_overlay(video, raw, overlay, cancelled)
    for excluded in (0, 3):
        assert not legacy.matches_overlay(video, {i: p for i, p in raw.items() if i != excluded}, overlay, Event())
    assert not legacy.matches_overlay(video, raw, overlay.with_name("missing.mp4"), Event())
    assert not legacy.matches_overlay(video, raw, video, Event())
    (overlay.parent.parent / "Config.toml").write_text('[pose]\npose_model="Unknown()"', encoding="utf-8")
    assert not legacy.matches_overlay(video, raw, overlay, Event())


def test_cancellation_while_rendering_kills_worker_and_cleans_files(clip, monkeypatch, tmp_path):
    video, raw, overlay = clip
    stop = Event()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(legacy.tempfile, "tempdir", str(scratch))
    killed = []

    class Worker:
        def __init__(self, *args, **kwargs):
            stop.set()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def poll(self):
            return None

        def kill(self):
            killed.append(True)

    monkeypatch.setattr(legacy.subprocess, "Popen", Worker)
    assert not legacy.matches_overlay(video, raw, overlay, stop)
    assert killed and not list(scratch.iterdir())
