"""The project and detached views must share one camera, timeline and take."""

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication

from test_mobile_capture import Phones
from test_realtime_capture import Lens
from test_realtime_session import spin
from test_trial_desktop import dashboard
from pose2sim_pipeline_gui import desktop
from pose2sim_pipeline_gui.realtime_monitor import phone_capabilities


def enter_project(w):
    w.mobile.control.link = Phones()
    w.placement.continue_button.click()
    w.devices_btn.click()
    m = w.monitor
    assert m.embedded and m.isVisible() and not m.isWindow()
    assert not w.mobile.organizer.isVisible() and not m.needs_model()
    assert "已打开" not in w.status.text()
    return m


def snapshot(w, name):
    if base := os.getenv("MOTIONLAB_SURFACE_QA"):
        QApplication.processEvents()
        w.grab().save(str(Path(base) / (name + ".png")))


def test_detach_fullscreen_and_dock_use_one_session(dashboard):
    w = dashboard
    if os.getenv("MOTIONLAB_SURFACE_QA"):
        from PySide6.QtGui import QFontDatabase
        for name in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf"):
            QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"]) / "Fonts" / name))
        desktop.style(QApplication.instance())
    w.resize(1060, 705)
    m = enter_project(w)
    snapshot(w, "empty")
    session = m.session
    session.attach("0", "电脑摄像头", opener=Lens)
    spin(lambda: bool(m.tiles and m.tiles["cam01"].image.paints))
    snapshot(w, "project")
    m.deferred = True
    m.metrics.setChecked(True)
    m.deferred = True
    snapshot(w, "compact")
    m.metrics.setChecked(False)
    camera = session.views["cam01"].camera
    m.pop_out.click()
    assert m.isWindow() and m.isVisible() and w.mobile.detached.isVisible()
    assert w.monitor.session is session and session.views["cam01"].camera is camera
    m.close()
    assert m.isVisible() and m.embedded and not m.isWindow()
    m.fullscreen()
    assert m.isFullScreen()
    m.fullscreen()
    assert m.embedded and m.isVisible()
    assert session.views["cam01"].camera is camera and camera.thread.is_alive()
    w.video_mode(0)
    assert not session.views and not m.isVisible()
    spin(lambda: not camera.thread.is_alive())


def test_embedded_take_survives_change_of_page_and_returns(dashboard):
    w = dashboard
    m = enter_project(w)
    s = m.session
    s.project = None
    s.attach("0", "电脑", opener=Lens)
    spin(lambda: s.views["cam01"].frame is not None)
    m.save_video.setChecked(True)
    m.action()
    try:
        m.action()
        camera = s.views["cam01"].camera
        key = s.take
        spin(lambda: camera.written >= 4)
        w.video_mode(0)
        assert w.live_bar.isVisible() and s.recording
        spin(lambda: camera.written >= 9)
        w.video_mode(2)
        assert m.isVisible() and m.embedded and s.take == key and s.recording
        assert s.views["cam01"].camera is camera
    finally:
        if s.busy:
            m.action()
        spin(lambda: not s.jobs)
    assert not s.error
    assert next(iter(s.store.status(key)["devices"].values()))["state"] == "published"


def test_capability_is_not_inferred_from_an_unknown_version_string():
    assert "升级" in phone_capabilities({}, True)[2]
    assert not phone_capabilities({}, False)[2]
    assert not phone_capabilities({"remote": True, "previewSent": 0}, True)[2]
    assert "升级" in phone_capabilities({"appVersion": "5.0"}, True)[2]
    assert phone_capabilities({"remote": True, "previewProtocol": 2, "appVersion": "0.16.0"})[0] == "0.16.0"
