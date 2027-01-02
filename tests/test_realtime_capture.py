"""Camera reads are synthetic. The mux, full decode and project publication are real."""

import json
import time
import hashlib
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from test_project_folders import isolated
from pose2sim_pipeline_gui.capture_store import CaptureStore
from pose2sim_pipeline_gui.realtime_capture import CameraSource, finish_clip, new_measurement, source_key
from pose2sim_pipeline_gui.realtime_session import Session
from pose2sim_pipeline_gui import lab_devices


class Lens:
    def __init__(self, *args):
        self.i = 0
        self.closed = False

    def isOpened(self):
        return True

    def get(self, key):
        return 30.0

    def read(self):
        time.sleep(0.025)
        self.i += 1
        return True, np.full((120, 160, 3), self.i % 200, np.uint8)

    def release(self):
        self.closed = True


def test_reopening_windows_camera_bypasses_graphics_on_same_backend(monkeypatch):
    import cv2
    from pose2sim_pipeline_gui.live_sources import _open_camera

    calls = []
    class Fake:
        def __init__(self, *args):
            calls.append(args)

        def set(self, key, value):
            calls.append((key, value))

    monkeypatch.setattr(cv2, "VideoCapture", Fake)
    _open_camera(str(cv2.CAP_MSMF + 2), 30, (1280, 720), software_msmf=True)
    assert calls == [
        (2, cv2.CAP_MSMF, [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE]),
        (cv2.CAP_PROP_FRAME_WIDTH, 1280),
        (cv2.CAP_PROP_FRAME_HEIGHT, 720),
        (cv2.CAP_PROP_FPS, 30),
    ]


def wait(predicate):
    end = time.monotonic() + 5
    while not predicate():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_separate_lifetime_and_published_source(isolated):
    store = CaptureStore()
    w = new_measurement(["正面"])
    source = CameraSource("0", "电脑", opener=Lens)
    source.start()
    try:
        wait(lambda: source.latest)
        capture = uuid4().hex
        plan = {source.device: 1}
        store.begin(w, capture, plan, local=plan)
        source.arm(capture)
        wait(lambda: source.written >= 12 or source.error)
        assert not source.error
        clip = source.detach()
        count = source.written
        journal = finish_clip(clip, store)
        assert source.read_count > count
        slot = journal["devices"][source.device]
        assert slot["state"] == "published"
        assert slot["media"]["frames"] == count and not slot["media"]["clock_verified"]
        assert slot["meta"]["timeSource"] == "host_receive"
        rows = [
            json.loads(line)
            for line in (store.evidence(w, capture) / source.device / "frames.jsonl").read_text().splitlines()
        ]
        assert len(rows) == count
        assert np.all(np.diff([r["index"] for r in rows]) == 1)
        assert (w.project_dir / "source/videos/cam01.mp4").is_file()
        with pytest.raises(ValueError):
            new_measurement(["正面"], w)
    finally:
        source.detach()
        source.close()
        source.thread.join(1)
    assert not source.thread.is_alive()


def test_addresses_are_not_device_credentials():
    assert source_key("rtsp://secret:pass@a/1") == source_key("rtsp://a/1")
    with pytest.raises(ValueError):
        source_key("file://a/1")


class Interruptible(Lens):
    """A controlled outage without touching an actual capture backend."""

    def __init__(self):
        super().__init__()
        self.failures = 0
        self.attempts = 0
        self.raise_once = False

    def read(self):
        self.attempts += 1
        if self.raise_once:
            self.raise_once = False
            raise OSError("synthetic transient")
        if self.failures:
            self.failures -= 1
            return False, None
        return super().read()


def _recovery_case(monkeypatch, lenses):
    import cv2

    device = lab_devices.VideoDevice(0, "模拟相机", hashlib.sha256(b"device-path").hexdigest())
    available = [device]
    monkeypatch.setattr(lab_devices, "list_video_devices", lambda: list(available))
    calls = []

    def opener(source, fps, size):
        calls.append((source, fps, size))
        return lenses[len(calls) - 1]

    camera = CameraSource(str(cv2.CAP_MSMF), device.name, device.identity, fps=30, size=(160, 120), opener=opener)
    camera._read_delays = (0.005, 0.005, 0.005)
    camera._reopen_delays = (0.005, 0.005)
    return camera, available, calls


def test_transient_read_failure_preserves_handle_and_changes_clock_segment(monkeypatch):
    lens = Interruptible()
    camera, _, calls = _recovery_case(monkeypatch, [lens])
    camera.start()
    try:
        wait(lambda: camera.latest)
        before = camera.latest
        lens.raise_once = True
        wait(lambda: camera.latest and camera.latest.segment != before.segment)
        assert len(calls) == 1 and not lens.closed
        assert all(f.segment == camera.latest.segment for f in camera.frames)
        assert camera.latest.index > before.index and camera.latest.stamp > before.stamp
        assert not camera.error and not camera.recovering
    finally:
        camera.close()
        camera.thread.join(1)


def test_reopen_same_device_clears_manual_offset_and_rechecks_calibration(monkeypatch):
    from pose2sim_pipeline_gui.realtime_calibration_core import profile, difference

    old, new = Interruptible(), Interruptible()
    camera, _, calls = _recovery_case(monkeypatch, [old, new])
    host = SimpleNamespace(
        mobile=SimpleNamespace(control=SimpleNamespace(active={}), store=None),
        prefs=SimpleNamespace(value=lambda *args: "{}"),
    )
    session = Session(host)
    session.add(camera.device, camera.title, camera)
    try:
        wait(lambda: camera.latest)
        session.sync_options["cam01"] = 0.01
        session.observe(False)
        assert "manual_offset_s" in session.views["cam01"].frame.meta
        original = profile(session.snapshot()["cam01"])
        old.failures = 30
        wait(lambda: old.closed and new.i > 0 and camera.latest is not None)
        session.observe(False)
        assert len(calls) == 2 and calls[0] == calls[1]
        assert session.views["cam01"].device == camera.device
        assert session.timeline.generation == 1 and not session.sync_options
        after = profile(session.snapshot()["cam01"])
        assert "核对" in difference(original, after)
        assert "恢复" in session.notice and "manual_offset_s" not in session.views["cam01"].frame.meta
    finally:
        session.shutdown()
        camera.thread.join(1)


def test_refuse_device_replacement_and_allow_explicit_retry(monkeypatch):
    old, new = Interruptible(), Interruptible()
    camera, devices, calls = _recovery_case(monkeypatch, [old, new])
    original = devices[0]
    camera.start()
    try:
        wait(lambda: camera.latest)
        devices[0] = lab_devices.VideoDevice(0, original.name, "different")
        old.failures = 30
        camera.thread.join(2)
        assert not camera.thread.is_alive() and camera.latest is None
        assert len(calls) == 1 and old.closed and "变化" in camera.error
        devices[0] = original
        camera.reconnect()
        wait(lambda: camera.latest)
        assert len(calls) == 2 and not camera.error and not new.closed
        with pytest.raises(ValueError, match="释放"):
            camera.reconnect()
    finally:
        camera.close()
        camera.thread.join(1)


def test_automatic_retries_are_bounded_and_cancelable(monkeypatch):
    lenses = [Interruptible() for _ in range(3)]
    for lens in lenses:
        lens.failures = 99
    camera, _, calls = _recovery_case(monkeypatch, lenses)
    camera.start()
    camera.thread.join(2)
    assert not camera.thread.is_alive() and "未恢复" in camera.error
    assert len(calls) == 3 and all(lens.closed and lens.attempts == 4 for lens in lenses)
    lens = Interruptible()
    lens.failures = 99
    camera, _, calls = _recovery_case(monkeypatch, [lens])
    camera._read_delays = (2.0,)
    camera.start()
    wait(lambda: camera.recovering)
    camera.close()
    camera.thread.join(0.5)
    assert not camera.thread.is_alive() and lens.closed and len(calls) == 1


def test_recheck_identity_after_open_before_delivering_any_frame(monkeypatch):
    old, other = Interruptible(), Interruptible()
    camera, devices, calls = _recovery_case(monkeypatch, [old, other])
    source = camera.opener

    def substitute(*args):
        driver = source(*args)
        if driver is other:
            devices.clear()
        return driver

    camera.opener = substitute
    old.failures = 10
    camera.start()
    camera.thread.join(2)
    assert not camera.thread.is_alive() and old.closed and other.closed
    assert not other.attempts and len(calls) == 2
    assert camera.latest is None and "变化" in camera.error


def test_armed_or_data_only_read_failure_never_restarts_implicitly(monkeypatch):
    lens = Interruptible()
    camera, _, calls = _recovery_case(monkeypatch, [lens])
    camera.session_busy = lambda: True
    lens.failures = 10
    camera.start()
    camera.thread.join(1)
    assert camera.error and not camera.thread.is_alive()
    assert len(calls) == 1 and lens.attempts == 1
    with pytest.raises(ValueError, match="结束"):
        camera.reconnect()


def test_no_reopen_by_unverified_manual_number():
    lens = Interruptible()
    lens.failures = 99
    camera = CameraSource("0", "相机", opener=lambda *_: lens)
    camera._read_delays = (0.001,)
    camera.start()
    camera.thread.join(1)
    assert not camera.can_reopen and lens.closed and lens.attempts == 2
    with pytest.raises(ValueError, match="原设备"):
        camera.reconnect()


def test_read_failure_during_recording_keeps_only_real_frames(isolated, monkeypatch):
    source_lens = Interruptible()
    source, _, calls = _recovery_case(monkeypatch, [source_lens])
    w, store, capture = new_measurement(["模拟"]), CaptureStore(), uuid4().hex
    source.start()
    try:
        wait(lambda: source.latest)
        plan = {source.device: 1}
        store.begin(w, capture, plan, local=plan)
        source.arm(capture)
        wait(lambda: source.written >= 6)
        source_lens.failures = 10
        source.thread.join(1)
        assert not source.thread.is_alive() and len(calls) == 1 and source_lens.failures == 9
        assert source.error and not source.recovering
        with pytest.raises(ValueError, match="结束"):
            source.reconnect()
        clip = source.detach()
        received = source.written
        assert clip.meta["readFailure"]["next_index"] == source.read_count
        result = finish_clip(clip, store)
        slot = result["devices"][source.device]
        assert slot["state"] == "published" and slot["media"]["frames"] == received
        assert "读取中断" in slot["meta"]["reason"]
        assert any(e.get("kind") == "error" and "读取中断" in e.get("message", "") for e in slot["events"])
    finally:
        source.detach()
        source.close()
        source.thread.join(1)
