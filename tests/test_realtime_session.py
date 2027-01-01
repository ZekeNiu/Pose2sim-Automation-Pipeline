"""Headless desktop scenarios. Does not open any camera or network."""

import math
import time
from uuid import uuid4

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from test_trial_desktop import dashboard
from test_mobile_capture import Phones
from test_capture_store import export, videos
from test_realtime_capture import Lens
from test_project_folders import isolated
from pose2sim_pipeline_gui.realtime_capture import Frame, new_measurement
from pose2sim_pipeline_gui.realtime_engine import Timeline
from pose2sim_pipeline_gui.realtime_records import MotionJournal, Measurement, records
from pose2sim_pipeline_gui.realtime_views import MetricPanel
from pose2sim_pipeline_gui import paths


def spin(predicate, limit=10):
    end = time.monotonic() + limit
    while not predicate():
        QApplication.processEvents()
        time.sleep(0.01)
        assert time.monotonic() < end


def observation(i, t, err=0.002, segment="first"):
    return Frame("a", i, t, t, segment, np.zeros((50, 80, 3), np.uint8), {}, err)


def test_matching_uses_valid_subset_no_duplicates_or_cross_session():
    m = Timeline()
    for n, stamp, uncertainty in (
        ("a", 1, 0.002),
        ("b", 1.008, 0.003),
        ("c", 1.007, 0.03),
        ("d", 1.008, math.inf),
    ):
        m.add(n, observation(0, stamp, uncertainty))
    frames, good = m.select(1.02, "abcd", "a")
    assert good == {"a", "b"} and len(frames) == 4
    assert m.select(1.021, "abcd", "a") == ({}, set())
    m.add("b", observation(0, 1.03, segment="next"))
    assert m.generation == 1 and list(m.select(1.032, "abcd", "a")[0]) == ["b"]
    for i in range(20):
        m.add("a", observation(i + 1, 1.000 + i * 0.033))
    assert len(m.buffers["a"]) == 6 and m.skipped > 0
    assert not m.select(3, "abcd", "a")[0]


def test_motion_data_only_recovery_and_channels(isolated, tmp_path):
    w = new_measurement(["左侧"])
    j = MotionJournal(w, uuid4().hex, {}, {}, {"quality": "fast"}, False)
    for i in range(12):
        f = observation(i, j.origin + 0.1 * i)
        j.add(
            dict(
                space="2d",
                metrics=dict(example=float(i), missing=float("nan")),
                quality=dict(segment_changed=i == 4),
            ),
            {"cam01": f},
            "cam01",
            "",
        )
    assert not j.finish()
    file = records(w.project_dir)[0]
    m = Measurement(file)
    assert m.breaks == {4} and m.at(3)["result"]["metrics"]["missing"] is None
    assert len(m.data) == 12 and not m.partial and not list(w.project_dir.rglob("*.mp4"))
    m.export(tmp_path / "test.csv", {})
    with pytest.raises(FileExistsError):
        m.export(tmp_path / "test.csv", {})
    with pytest.raises(ValueError):
        new_measurement(["左侧"], w)
    with m.file.open("ab") as stream:
        stream.write(b'{"t":')
    assert Measurement(file).partial


def test_monitor_read_only_close_and_reconnect(dashboard):
    w = dashboard
    w.mobile.control.link = Phones()
    existing = set(paths.PROJECTS_DIR.iterdir())
    w.open_monitor()
    mon = w.monitor
    s = mon.session
    s.attach("0", "虚拟相机", opener=Lens)
    spin(lambda: "cam01" in mon.tiles and mon.tiles["cam01"].image.paints > 0)
    mon.preview.setChecked(False)
    assert not mon.tiles and s.views["cam01"].camera.thread.is_alive()
    mon.close()
    assert not s.views and set(paths.PROJECTS_DIR.iterdir()) == existing


def test_capture_survives_close_model_failure_and_stop(dashboard, monkeypatch):
    from pose2sim_pipeline_gui import realtime_session

    class Bad:
        def __init__(self, **kw):
            raise RuntimeError("模拟模型错误")

    monkeypatch.setattr(realtime_session, "Inference", Bad)
    w = dashboard
    w.mobile.control.link = Phones()
    w.open_monitor()
    mon = w.monitor
    s = mon.session
    s.attach("0", "模拟相机", opener=Lens)
    spin(lambda: s.views["cam01"].frame is not None)
    src = s.views["cam01"].camera
    mon.save_video.setChecked(True)
    mon.action()
    assert s.armed and not s.recording
    mon.action()
    mon.bones.setChecked(True)
    spin(lambda: "模拟模型错误" in s.error and src.written > 3)
    mon.close()
    count = src.written
    assert s.recording and w.live_bar.isVisible()
    spin(lambda: src.written >= count + 6)
    w.live_stop.click()
    assert not s.recording
    spin(lambda: not s.jobs)
    info = s.store.status(s.take)
    assert info["devices"][src.device]["state"] == "published"
    assert not records(s.output.project_dir)
    assert (s.output.project_dir / "source/videos/cam01.mp4").exists()


def test_same_frame_and_curve_break(dashboard):
    panel = MetricPanel()
    panel.add(0.0, dict(space="2d", metrics={"left_knee_deg": 90.0}), "cam01")
    panel.add(0.02, dict(space="3d", metrics={"left_knee_deg": 50.0}), "cam01")
    assert panel.graph.samples == [(0.02, 50.0)]
    panel.add(0.05, dict(space="3d", metrics={"left_knee_deg": 0.0}), "cam01")
    assert panel.graph.samples[-1] == (0.05, 0.0)
    panel.add(0.5, dict(space="3d", metrics={}), "cam01")
    assert panel.graph.samples[-1][1] is None
    panel.deleteLater()


def test_mixed_capture_unordered_publish_and_disconnect(dashboard, tmp_path, videos):
    w = dashboard
    net = w.mobile.control.link = Phones()
    d = net.ids[0]
    net.receive(d, "idle")
    w.mobile.tick()
    w.open_monitor()
    m = w.monitor
    s = m.session
    m.discover()
    s.attach("0", "电脑", opener=Lens)
    spin(lambda: s.views["cam02"].frame is not None)
    m.save_video.setChecked(True)
    m.action()
    capture = s.take
    net.receive(d, "ready", capture)
    w.mobile.tick()
    m.action()
    net.receive(d, "recording", capture)
    w.mobile.tick()
    spin(lambda: s.views["cam02"].camera.written >= 10)
    net.events.put(("offline", d, {}))
    w.mobile.tick()
    m.action()
    assert s.ctl.needs_confirmation(d)
    assert s.ctl.active["cameras"] == {d: 1}
    spin(lambda: not s.jobs)
    assert not s.error
    assert (s.output.project_dir / "source/videos/cam02.mp4").exists()
    net.receive(d, "saved", capture)
    w.mobile.tick()
    assert not s.ctl.active
    folder = tmp_path / "phone"
    export(folder, d, videos[d], capture=capture)
    s.store.import_files(capture, d, folder)
    report = s.store.status(capture)
    assert all(row["state"] == "published" for row in report["devices"].values())
    assert len(list((s.output.project_dir / "videos").glob("*.mp4"))) == 2
    m.close()


def test_video_and_data_same_measurement(dashboard, monkeypatch):
    from pose2sim_pipeline_gui import realtime_session

    class Source:
        def __init__(self, **_):
            self.pending = None
            self.ready = True

        def submit(self, frames, cameras, reference, scale, epoch, vertical):
            self.pending = frames, epoch

        def poll(self):
            if not self.pending:
                return
            frames, epoch = self.pending
            self.pending = None
            return (
                frames,
                epoch,
                dict(
                    space="2d",
                    metrics={"left_knee_deg": 10.0},
                    quality={},
                    points2d={},
                    status="二维投影",
                    processing_ms=1.0,
                    scores={},
                    metrics2d={},
                ),
            )

        def close(self):
            pass

    monkeypatch.setattr(realtime_session, "Inference", Source)
    dashboard.mobile.control.link = Phones()
    dashboard.open_monitor()
    m = dashboard.monitor
    s = m.session
    s.attach("0", "采集测试", opener=Lens)
    spin(lambda: s.views["cam01"].frame is not None)
    m.save_data.setChecked(True)
    m.save_video.setChecked(True)
    m.action()
    m.action()
    spin(lambda: s.measure.count >= 6)
    m.preview.setChecked(False)
    m.close()
    recorded = s.measure.count
    spin(lambda: s.measure.count >= recorded + 6)
    dashboard.live_stop.click()
    spin(lambda: not s.jobs)
    mdata = Measurement(records(s.saved.project_dir)[0])
    raw = s.store.status(s.take)
    assert raw["trial_id"] == mdata.meta["trial"] and mdata.meta["capture"] == s.take
    assert not mdata.partial and len(mdata.times) >= 12
    assert not s.error
    assert next(iter(raw["devices"].values()))["state"] == "published"


def test_camera_mode_must_not_silently_change(dashboard):
    dashboard.mobile.control.link = Phones()
    dashboard.open_monitor()
    m = dashboard.monitor
    s = m.session
    s.attach("0", "模拟相机", fps=60, size=(1280, 720), opener=Lens)
    spin(lambda: s.views["cam01"].frame is not None)
    with pytest.raises(ValueError, match="1280"):
        s.prepare(True, False)
    assert not s.armed
    m.close()


def test_existing_plan_reorders_late_device_and_never_arms_other_paired_camera(dashboard):
    w = dashboard
    net = w.mobile.control.link = Phones()
    w.placement.continue_button.click()
    a, b, c = net.ids[:3]
    w.mobile.assignments = {1: a, 2: b}
    for d in (b, c):
        net.receive(d, "idle")
    w.mobile.tick()
    w.open_monitor(project=True)
    m = w.monitor
    m.discover()
    assert [v.device for v in m.session.views.values()] == [b]
    net.receive(a, "idle")
    w.mobile.tick()
    m.discover()
    assert [v.device for v in m.session.views.values()] == [a, b]
    m.close()


def test_monitor_reopen_clears_prior_data_and_stale_camera(dashboard):
    w = dashboard
    w.mobile.control.link = Phones()
    w.open_monitor()
    m = w.monitor
    m.session.saved = w.workspace
    m.close()
    w.open_monitor()
    assert not m.session.saved and not m.review.isVisible()
    m.close()
    with pytest.raises(ValueError):
        m.enter(sources=("0", "file:///unexpected"))
    assert not m.session.views
