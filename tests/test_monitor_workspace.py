"""Verify workspace navigation, source constraints and on-screen metric editing without a camera."""

import time

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui import desktop
from pose2sim_pipeline_gui.monitor_layout import placement
from pose2sim_pipeline_gui.realtime_capture import Frame
from pose2sim_pipeline_gui.realtime_metrics import METRICS
from pose2sim_pipeline_gui.realtime_picker import applicable
from test_mobile_capture import Phones
from test_realtime_capture import Lens
from test_realtime_readouts import frame, observation, ui  # noqa: F401
from test_realtime_session import spin
from test_realtime_surface import enter_project
from test_trial_desktop import dashboard  # noqa: F401


def test_adaptive_monitor_honors_lens_orientation_and_manual_position():
    for aspects in ((9 / 16,), (9 / 16, 9 / 16)):
        assert placement(1160, 625, aspects, plot=True, model=False).side
    for aspects in ((16 / 9,), (9 / 16, 16 / 9), (16 / 9,) * 4):
        assert not placement(1160, 625, aspects, plot=True, model=False).side
    assert not placement(1160, 625, (9 / 16, 9 / 16), plot=True, model=True).side
    assert not placement(700, 400, (9 / 16,), plot=True, model=False, preference="right").side


def test_background_error_reaches_previous_page(dashboard):
    from concurrent.futures import Future

    w = dashboard
    w.mobile.control.link = Phones()
    w.quick_button.click()
    m = w.monitor
    w.leave_quick()
    failed = Future()
    failed.set_exception(OSError("存储不足"))
    m.session.jobs.append(("电脑录像", failed))
    m.last_poll = 0
    m.tick()
    assert "存储不足" in w.status.text()
    w.quick_button.click()
    assert "存储不足" in m.issue.toolTip()


def test_mixed_orientation_and_display_controls_are_independent(dashboard):
    m = enter_project(dashboard)
    m.timer.stop()
    s = m.session
    dashboard.resize(1380, 860)
    for i, shape in enumerate(((640, 360, 3), (360, 640, 3))):
        s.attach(str(i), f"机位{i}", opener=Lens)
        v = s.views[f"cam0{i+1}"]
        now = time.perf_counter()
        v.frame = Frame(v.device, 1, now, now, "synthetic", np.zeros(shape, np.uint8))
    m.metrics.setChecked(True)
    m.deferred = True
    for _ in range(3):
        QApplication.processEvents()
        m.arrange()
    assert m.body.orientation() == Qt.Vertical
    assert m.tiles["cam02"].width() > m.tiles["cam01"].width()
    for key, tile in m.tiles.items():
        f = s.views[key].frame
        tile.image.show_live(f, True, False, f.received)
        tile.image.grab()
        target = tile.image.target
        assert abs(target.width() / target.height() - f.image.shape[1] / f.image.shape[0]) < .001
        assert target.left() >= -0.001 and target.top() >= -0.001
    m.panel.overlay.setChecked(True)
    camera_button = m.tiles["cam02"].image.edit_readouts
    assert camera_button.isVisible()
    camera_button.click()
    assert m.panel.picker.target == "cam02"
    m.panel.picker.basket[0].click()
    m.panel.picker.accept_button.click()
    assert m.panel.overlay_keys("cam02") == ["right_knee_deg"]
    assert m.panel.overlay_keys("cam01") == ["left_knee_deg", "right_knee_deg"]
    m.position_plot("right")
    m.panel.plot.setChecked(False)
    m.arrange()
    assert m.panel.overlay.isChecked() and not m.panel.plot.isChecked()
    assert m.panel.graph.isHidden()
    m.panel.plot.setChecked(True)
    m.arrange()
    assert m.panel.overlay.isChecked() and m.body.orientation() == Qt.Horizontal
    m.panel.add(.1, dict(space="3d", metrics={}), "cam01")
    assert not m.tiles["cam02"].image.edit_readouts.isVisible()
    m.panel.add(.2, dict(space="2d", metrics={}), "cam01")
    assert m.tiles["cam02"].image.edit_readouts.isVisible()


def test_quick_page_works_without_project_and_docks_one_session(dashboard):
    w = dashboard
    w.mobile.control.link = Phones()
    w.go(desktop.Page.PROJECT)
    w.quick_button.click()
    m = w.monitor
    assert w.quick_active and m.isVisible() and m.embedded and not m.isWindow()
    assert m.session.project is None and not m.session.busy
    m.session.attach("0", "电脑", opener=Lens)
    spin(lambda: bool(m.tiles and m.tiles["cam01"].image.paints))
    source = m.session.views["cam01"].camera
    m.pop_out.click()
    assert m.isVisible() and m.isWindow() and w.quick_detached.isVisible()
    m.close()
    assert m.isVisible() and m.embedded and m.quick and not w.quick_detached.isVisible()
    assert m.session.views["cam01"].camera is source
    w.go(desktop.Page.PROJECT)
    assert not w.quick_active and not m.isVisible() and not m.session.views
    spin(lambda: not source.thread.is_alive())


def test_quick_page_does_not_interrupt_active_take(dashboard):
    w = dashboard
    w.mobile.control.link = Phones()
    w.quick_button.click()
    m = w.monitor
    s = m.session
    s.attach("0", "电脑", opener=Lens)
    spin(lambda: s.views["cam01"].frame is not None)
    source = s.views["cam01"].camera
    m.save_video.setChecked(True)
    m.action()
    try:
        m.action()
        spin(lambda: source.written > 4)
        take = s.take
        w.go(desktop.Page.PROJECT)
        assert w.live_bar.isVisible() and s.recording
        spin(lambda: source.written > 8)
        w.quick_button.click()
        assert s.recording and s.take == take and s.views["cam01"].camera is source
    finally:
        if s.busy:
            m.action()
        spin(lambda: not s.jobs)
    assert not s.error


def test_video_to_quick_preserves_session(dashboard):
    m = enter_project(dashboard)
    s = m.session
    s.attach("0", "电脑", opener=Lens)
    spin(lambda: s.views["cam01"].frame is not None)
    source = s.views["cam01"].camera
    dashboard.quick_button.click()
    assert m.quick and s.views["cam01"].camera is source
    dashboard.leave_quick()
    assert not m.quick and m.isVisible()
    assert s.views["cam01"].camera is source


def test_placement_preserves_graph_width_and_respects_explicit_change():
    for ratios in ((0.5625,), (1.78,), (0.5625, 0.5625), (1.78, 0.56), (0.56,) * 4):
        for model in (True, False):
            plan = placement(1100, 620, ratios, plot=True, model=model, preference="bottom")
            assert not plan.side and plan.graph >= 140
            assert 1 <= plan.columns <= len(ratios)
            assert placement(1100, 620, ratios, plot=True, model=model, preference="right").side
    assert placement(1100, 620, (0.56,) * 4, plot=True, model=False).columns == 4
    assert not placement(900, 500, [0.56], plot=False, model=True, preference="right").side


def test_real_metric_prerequisites():
    def ok(key, space, **quality):
        return applicable(key, METRICS[key][1], space, quality)

    for mode in ("2d", "mono", "3d"):
        assert ok("left_knee_deg", mode)
        assert not ok("left_knee_deg_s", mode, time_trusted=False)
        assert ok("left_knee_x_px", mode) == (mode == "2d")
        assert ok("left_ankle_index_deg", mode) == (mode == "mono")
        assert ok("shoulder_yaw_deg", mode, vertical=True) == (mode == "3d")
        assert not ok("com_x_m", mode)
    assert ok("com_speed_m_s", "3d", metric_scale=True)
    assert not ok("com_x_m", "3d", metric_scale=True)
    assert ok("com_x_m", "3d", metric_scale=True, vertical=True)


def test_readout_click_opens_side_picker_without_moving(ui):
    w, p = ui.image, ui.panel
    observation(w, frame())
    before = dict(p.positions)
    key = "left_knee_deg"
    QTest.mouseClick(w, Qt.LeftButton, pos=w.boxes[key].center().toPoint())
    QApplication.processEvents()
    picker = p.picker
    assert picker and not picker.isWindow()
    assert picker._inline_surface.width() <= 416
    assert picker.kind.x() < picker.part.x() < picker.side.x()
    assert picker.part.currentData() == "knee" and picker.side.currentData() == "left"
    assert p.positions == before and not w.click.isActive()
    picker.reject()
    for key in tuple(p.keys):
        p.remove_metric(key)
    assert not p.keys and not p.graph.samples
    p.choose()
    p.picker.items["left_shoulder_deg"][0].setCheckState(Qt.Checked)
    p.picker.accept_button.click()
    assert p.keys == ["left_shoulder_deg"]


def test_two_portrait_views_independent_readings_and_layout_change(dashboard):
    m = enter_project(dashboard)
    s = m.session
    m.timer.stop()
    dashboard.resize(1400, 820)
    m.position_plot("bottom")
    for i in (0, 1):
        s.attach(str(i), f"机位{i}", opener=Lens)
        now = time.perf_counter()
        s.views[f"cam0{i + 1}"].frame = Frame(str(i), 1, now, now, "X", np.zeros((640, 360, 3), np.uint8))
    s.reference = "cam01"
    m.metrics.setChecked(True)
    m.deferred = True
    QApplication.processEvents()
    m.arrange()
    m.panel.add(1, dict(space="2d", metrics={"left_knee_deg": 40}), "cam01")
    m.tiles["cam02"].image.angles = {"left_knee_deg": 12}
    m.fit_views()
    assert m.panel.aside and m.numbers.isVisible()
    assert [v.text() for v in m.numbers.fields[0][1][:2]] == ["40.0°", "机位 2   12.0°"]
    m.numbers.fields[0][2].click()
    assert m.panel.keys == ["right_knee_deg"]
    m.position_plot("right")
    QApplication.processEvents()
    m.arrange()
    assert m.body.orientation() == Qt.Horizontal and m.numbers.column
    m.position_plot("top")
    assert m.body.indexOf(m.panel) == 0
    m.position_plot("bottom")
    assert m.body.orientation() == Qt.Vertical and m.body.indexOf(m.panel) == 1


def test_cancel_while_page_is_hidden_releases_source(dashboard):
    m = enter_project(dashboard)
    s = m.session
    s.project = None
    s.attach("0", "电脑", opener=Lens)
    spin(lambda: s.views["cam01"].frame is not None)
    source = s.views["cam01"].camera
    m.save_video.setChecked(True)
    m.action()
    assert s.armed
    dashboard.go(desktop.Page.PROJECT)
    dashboard.live_stop.click()
    spin(lambda: not source.thread.is_alive())
    assert not s.busy and not s.views


def test_guided_setup_distinguishes_single_camera_and_geometry(dashboard):
    m = enter_project(dashboard)
    m.timer.stop()
    s = m.session
    s.attach("0", "电脑", opener=Lens)
    m.arrange()
    m.three.click()
    assert m.mode.currentData() == "mono" and m.stick_panel.currentIndex() == 0
    s.attach("1", "电脑 2", opener=Lens)
    m.mode.setCurrentIndex(m.mode.findData("auto"))
    m.arrange()
    assert m.spatial_action.isVisible() and m.spatial_action.text() == "空间标定"
    m.spatial_action.click()
    assert m.cal_dialog and not m.cal_dialog.isWindow()
    m.cal_dialog.reject()
    s.cameras = {k: object() for k in s.views}
    m.arrange()
    assert m.spatial_action.text() == "核对时间"
    m.spatial_action.click()
    assert m.time_dialog and not m.time_dialog.isWindow()
    m.time_dialog.reject()
    assert not s.sync_options
    s.sync_options = {k: 0.0 for k in s.views}
    m.arrange()
    assert m.stick_panel.currentIndex() == 0
