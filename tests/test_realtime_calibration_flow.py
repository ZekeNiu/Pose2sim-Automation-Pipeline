"""Exercise only the live calibration UI, with projected images and an in-memory session."""

import os
import time

import pytest
import test_realtime_surface as surface_tests
import toml
from PySide6.QtCore import QEvent, Qt
from PySide6.QtWidgets import QApplication, QWidget
from test_realtime_calibration import board_image, rig, snapshot

from pose2sim_pipeline_gui.inline_panel import present_inline
from pose2sim_pipeline_gui.realtime_calibration import CalibrationDialog
from pose2sim_pipeline_gui.realtime_calibration_core import camera_table, profiles

dashboard = surface_tests.dashboard


def test_monitor_routes_reuse_one_page_and_the_same_session(dashboard):
    monitor = surface_tests.enter_project(dashboard)
    s = monitor.session
    s.attach("0", "模拟机位 1", opener=surface_tests.Lens)
    surface_tests.spin(lambda: bool(monitor.tiles and monitor.tiles["cam01"].image.paints))
    monitor.calibration()
    panel = monitor.cal_dialog
    assert not panel.isWindow() and panel.options.isHidden()
    s.attach("1", "模拟机位 2", opener=surface_tests.Lens)
    surface_tests.spin(lambda: bool(s.views["cam02"].frame))
    panel._refresh_preview()
    assert panel.time_btn.isVisible() and not panel.options.isHidden()
    panel.time_btn.click()
    assert not monitor.cal_dialog and monitor.time_dialog and not monitor.time_dialog.isWindow()
    monitor.time_dialog.reject()
    assert monitor.session is s and not monitor.time_dialog and not s.sync_options
    monitor.calibration()
    monitor.cal_dialog.back.click()
    assert not monitor.cal_dialog
    assert all(v.camera.thread.is_alive() for v in s.views.values())
    dashboard.video_mode(0)


@pytest.fixture
def flow(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    host = QWidget()
    host.setAttribute(Qt.WA_DontShowOnScreen)
    host.resize(860, 510)
    host.show()
    cams = rig()
    views = snapshot(cams)
    for k, c in cams.items():
        views[k]["image"] = board_image(c, "charuco")
    state = {"mode": "auto", "names": list(views), "bones": True, "busy": False, "local": False}
    applied = []
    d = CalibrationDialog(host, tmp_path, lambda: views, lambda *args: applied.append(args))
    d.set_context(lambda: state)
    surface = present_inline(host, d)
    app.processEvents()
    yield d, state, views, applied, host, surface
    if surface.isVisible():
        d.close()
    host.close()
    host.deleteLater()
    app.sendPostedEvents(None, QEvent.DeferredDelete)


def wait(d):
    deadline = time.monotonic() + 6
    while d.pending is not None:
        QApplication.processEvents()
        assert time.monotonic() < deadline
        time.sleep(0.004)
    for _ in range(3):
        QApplication.processEvents()


def test_single_camera_and_live_return_signal(flow):
    d, state, _, applied, _, surface = flow
    state["names"] = ["cam01"]
    d._refresh_preview()
    assert d.options.isHidden() and d.time_btn.isHidden()
    assert "无需标定" in d.condition.text()
    seen = []
    d.monoRequested.connect(lambda: seen.append(surface.isHidden()))
    state["busy"] = True
    d._refresh_preview()
    d.next_btn.click()
    assert not seen
    state["busy"] = False
    d._refresh_preview()
    d.next_btn.click()
    assert seen == [True] and not applied and not d.page_timer.isActive()


def test_time_shortcut_only_for_local_unlocked_modes(flow):
    d, state, views, _, _, surface = flow
    assert d.time_btn.isHidden()
    views["cam02"]["trusted_time"] = False
    state.update(local=True, busy=True)
    d._refresh_preview()
    assert "时间" in d.condition.text()
    assert d.time_btn.isVisible() and not d.time_btn.isEnabled()
    seen = []
    d.timingRequested.connect(lambda: seen.append(surface.isHidden()))
    state["busy"] = False
    d._refresh_preview()
    d.time_btn.click()
    assert seen == [True]


def test_calibration_flow_with_live_preview_stale_profile_and_undo(flow):
    d, _, views, applied, host, _ = flow
    cams = rig()
    host.resize(640, 365)
    d._use_lens(cams, profiles(views), {})
    d.choices["board"].click()
    d.next_btn.click()
    wait(d)
    assert d.page == "board" and len(d.board_preview.views) == 2
    assert not d.home_preview.views
    assert d.next_btn.mapTo(host, d.next_btn.rect().bottomLeft()).y() < host.height()
    d.measured.setChecked(True)
    d.next_btn.click()
    wait(d)
    assert len(d.placements) == 1 and "计算外参" in d.next_btn.text()
    d.next_btn.click()
    wait(d)
    assert d.page == "review" and d.proposal
    assert not d.apply_btn.isEnabled() and not applied
    views["cam01"]["segment"] = "other"
    d.confirmed.click()
    d.apply_btn.click()
    assert not applied and not d.confirmed.isChecked()
    views["cam01"]["segment"] = "A"
    d.confirmed.click()
    d.apply_btn.click()
    assert len(applied) == 1
    d.clear_btn.click()
    assert applied[-1] == ({}, {})
    d.undo_btn.click()
    assert applied[-1][1]["version"] == applied[0][1]["version"]
    d.check_btn.click()
    assert d.page == "check"
    d.next_btn.click()
    assert d.reference.frames and d.next_btn.text() == "核对长度"
    d.change.click()
    assert d.page == "home" and len(d.placements) == 1
    d.back.click()
    assert not d.page_timer.isActive()


def test_scene_uses_loaded_lens_then_stays_on_requested_step(flow, tmp_path):
    d, _, views, _, _, _ = flow
    cams = rig()
    d.choices["scene"].click()
    d.next_btn.click()
    assert d.page == "lens"
    d.extra.click()
    assert d.page == "reuse"
    path = tmp_path / "intrinsic.toml"
    path.write_text(toml.dumps({k: camera_table(v) for k, v in cams.items()}), encoding="utf-8")
    d._read(path)
    wait(d)
    assert not d.next_btn.isEnabled()
    d.accept_lens.click()
    d.next_btn.click()
    assert d.page == "scene" and d.observed == profiles(views)
    d.scene_xyz.setPlainText("0 0 0\n1 0 0\n0 1 0\n1 1 0\n0 0 1\n1 0 1\n1 1 1")
    d.next_btn.click()
    assert d.scene.frames and "场景" in d.next_btn.text()
    d.scene.hidden_point.click()
    assert d.scene.preview.points == [None]
    d.scene._back()
    assert not d.scene.preview.points
    d.scene_xyz.clear()
    assert not d.scene.frames and "截取" in d.next_btn.text()


def test_body_requires_real_clock_evidence_and_does_not_start_on_ambiguous_data(flow):
    d, state, views, _, _, _ = flow
    d._use_lens(rig(), profiles(views), {})
    state.update(local=True)
    views["cam02"].update(uncertainty_s=float("inf"), trusted_time=True)
    d.show_method("body")
    assert "收帧" in d.body_status.text()
    assert not d.next_btn.isEnabled()
    views["cam02"].update(uncertainty_s=0.002)
    state["bones"] = False
    d._refresh_preview()
    assert "骨架" in d.body_status.text() and not d.next_btn.isEnabled()
    state["bones"] = True
    d._refresh_preview()
    d.next_btn.click()
    assert d.clock.isActive()
    d.next_btn.click()
    assert not d.clock.isActive() and not d.proposal
