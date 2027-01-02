"""Synthetic originals, real variable-rate mux, publication, integrity checks and Qt playback."""

from contextlib import closing
import csv
import os
import time
from uuid import uuid4

import av
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from test_project_folders import isolated
from pose2sim_pipeline_gui import realtime_review as review
from pose2sim_pipeline_gui.capture_store import CaptureStore, _folder
from pose2sim_pipeline_gui.realtime_capture import Frame, LocalClip, new_measurement, finish_clip
from pose2sim_pipeline_gui.realtime_records import Measurement, MotionJournal


def _sample(raw):
    w, capture, device = new_measurement(["侧面"]), uuid4().hex, uuid4().hex
    sources = {"cam01": {"device": device, "kind": "camera", "config": {"fps": 30}}}
    if raw:
        store = CaptureStore()
        store.begin(w, capture, {device: 1}, local={device: 1})
    journal = MotionJournal(w, capture, sources, {}, {"mode": "2d"}, raw)
    clip = None
    for i, delta in enumerate((0.04, 0.08, 0.115, 0.16, 0.195, 0.224, 0.26, 0.32)):
        image = np.full((120, 160, 3), 20 * i, np.uint8)
        t = journal.origin + delta
        frame = Frame(device, i + 14, t, t, "a", image, dict(timeSource="host_receive", host_ns=round(t * 1e9)))
        if raw:
            if clip is None:
                clip = LocalClip(_folder(capture, device), capture, device, image, 30)
            clip.write(frame)
        angles = {"left_knee_deg": 45.0 + i}
        result = dict(
            points2d={"cam01": {"LHip": (80, 15), "LKnee": (70, 55 + i), "LAnkle": (88, 111)}},
            points3d={},
            metrics=angles,
            space="2d",
            status="二维投影",
            scores={},
            metrics2d={"cam01": angles},
            backend="test",
            quality=dict(views={"cam01": {"size": [160, 120]}}, segment_changed=i in (0, 5)),
        )
        journal.add(result, {"cam01": frame}, "cam01", "test")
    if clip:
        finish_clip(clip, store)
    assert not journal.finish()
    return Measurement(journal.root / "session.json")


def test_replay_raw_identity_geometry_and_replacement(isolated, tmp_path):
    m = _sample(True)
    with closing(review.VerifiedVideo(m, "cam01")) as video:
        p = video.path
        for i in (0, 4, 6, 2, 1):
            record = m.at(i)
            image, aligned = video.at(record)
            assert aligned and image.mean() == pytest.approx(20 * i, abs=6)
            record["result"]["quality"]["views"]["cam01"]["size"] = [150, 120]
            assert not video.at(record)[1]
            record["frames"]["cam01"]["meta"]["host_ns"] += 1
            assert video.at(record) == (None, False)
    exported = tmp_path / "with-video.mp4"
    review.export_skeleton(m, "cam01", exported, raw=True)
    assert exported.is_file()
    with p.open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="内容已改变"):
        review.VerifiedVideo(m, "cam01")


def test_review_comparison_paired_by_source_id(isolated, tmp_path, monkeypatch):
    m = _sample(True)

    class MockDetector:
        def __init__(self, *args):
            self.model = {"pose": "balanced"}

        def process(self, images, times, indices, cameras, ref, trusted):
            return {"metrics": {"left_knee_deg": 46.0 + indices[ref]}}

        def close(self):
            pass

    monkeypatch.setattr(review, "Vision", MockDetector)
    target = tmp_path / "compare.csv"
    review.recalculate(m, "cam01", target)
    with target.open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 8
    assert all(r["左膝角（°）重算减实时"] == "1.0" and r["投影对应"] == "同帧同画幅" for r in rows)


def test_data_only_review_exports_and_preserves_conflicting_files(isolated, tmp_path):
    m = _sample(False)
    target = tmp_path / "skeleton.mp4"
    review.export_skeleton(m, "cam01", target)
    with av.open(str(target)) as clip:
        times = [float(f.pts * f.time_base) for f in clip.decode(video=0)]
    assert np.allclose(times, np.array(m.times) - m.times[0], atol=0.0001)
    contents = target.read_bytes()
    with pytest.raises(FileExistsError):
        review.export_skeleton(m, "cam01", target)
    assert target.read_bytes() == contents
    with pytest.raises(ValueError, match="仅保存"):
        review.VerifiedVideo(m, "cam01")
    review.export_csv(m, tmp_path / "data.csv")
    assert "left_knee_deg" in (tmp_path / "data.csv").read_text(encoding="utf-8-sig")


@pytest.mark.parametrize("raw", [False, True])
def test_review_navigation(isolated, raw):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    m = _sample(raw)
    app = QApplication.instance() or QApplication([])
    dialog = review.ReviewDialog(None, m.root / "session.json")
    dialog.show()

    def drain(predicate):
        end = time.monotonic() + 5
        while not predicate():
            app.processEvents()
            assert time.monotonic() < end, dialog.status.text()
            time.sleep(0.005)

    try:
        drain(lambda: dialog.index == 0)
        assert dialog.raw.isEnabled() == raw
        dialog.slider.setValue(6)
        assert dialog.index == 6 and len(dialog.metrics.rows) == 2
        assert dialog.metrics.rows[-1][1]["left_knee_deg"] == 51.0
        dialog.step(-1)
        assert dialog.index == 5
        dialog.metrics.select.click()
        picker = dialog.metrics.picker
        assert not picker.isWindow() and picker.pick_button.isEnabled()
        picker.pick_button.click()
        dialog.picture.grab()
        QTest.mouseClick(dialog.picture, Qt.LeftButton, pos=dialog.picture._last_points["LKnee"].toPoint())
        assert picker.isVisible() and picker.part.currentData()=="knee" and picker.side.currentData()=="left"
        picker.reject()
        assert dialog.index==5
        if raw:
            dialog.raw.setChecked(True)
            drain(lambda: dialog.decode is None)
            assert "同帧原片" in dialog.video_title.text(), dialog.status.text()
        dialog.toggle()
        drain(lambda: not dialog.playing)
        assert dialog.index == 7
    finally:
        dialog.close()
        app.processEvents()
