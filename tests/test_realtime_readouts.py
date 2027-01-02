"""Synthetic frames only. No devices, recording, model loading or network I/O."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QHelpEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui.realtime_capture import Frame
from pose2sim_pipeline_gui.realtime_picker import classify, joint_filter
from pose2sim_pipeline_gui.realtime_views import MetricPanel, Picture


class Preferences(dict):
    def value(self, key, fallback):
        return self.get(key, fallback)

    def setValue(self, key, value):
        self[key] = value


@pytest.fixture
def ui():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    prefs = Preferences()
    panel, picture = MetricPanel(), Picture()
    panel.configure(prefs)
    panel.bind_picture(picture, "cam01")
    panel.set_reference("cam01")
    for w in (panel, picture):
        w.setAttribute(Qt.WA_DontShowOnScreen)
        w.resize(780, 410)
        w.show()
    app.processEvents()
    yield SimpleNamespace(panel=panel, image=picture, app=app, prefs=prefs)
    panel.close()
    picture.close()
    for w in (panel, picture):
        w.deleteLater()
    app.processEvents()


def frame(index=0, t=1.0, segment="A", *, device="camera", **meta):
    return Frame(device, index, t, t, segment, np.full((360, 640, 3), index, np.uint8), meta)


def observation(picture, f, *, bones=True, overlay=True, value=83.4):
    picture.set_observation(f, {"LKnee": (326, 184)}, {"LKnee": 0.9}, {"left_knee_deg": value})
    picture.show_live(f, bones, overlay, f.received + 0.01)
    picture.grab()


def result(angle, space="2d"):
    return {"space": space, "metrics": {} if angle is None else {"left_knee_deg": angle}}


def test_scope_gap_and_independent_refresh(ui):
    p = ui.panel
    p.add(0.0, result(0.0), "cam01")
    assert p.readings[0][1].text().startswith("0.00")
    assert "角度变化范围" not in p.details("left_knee_deg")
    p.add(None, {"primary_updated": False}, "cam01")
    assert len(p.rows) == 1 and p.readings[0][1].text().startswith("0.00")
    p.add(0.01, result(13.0), "cam01")
    assert p.readings[0][1].text().startswith("13.00")
    p.expire()
    p.refresh()
    assert p.readings[0][1].text() == "—"
    assert len(p.rows) == 2 and p.graph.samples[-1][1] == 13.0
    p.add(0.5, dict(result(28.0), quality={"segment_changed": True}), "cam01")
    p.refresh()
    assert [v for _, v in p.graph.samples] == [0.0, 13.0, None, 28.0]
    assert "100%" in p.details("left_knee_deg")
    p.clear()
    p.add(1.0, result(5.0), "cam01")
    assert "cam01" in p.source
    p.add(1.05, result(None, "mono"), "cam01")
    assert len(p.rows) == 1 and p.readings[0][1].text() == "—"
    assert "单目估计" in p.source


def test_no_freeze_or_stale_keypoints(ui):
    w = ui.image
    observation(w, frame())
    live = frame(2, 1.065)
    w.show_live(live, True, True, 1.095)
    assert w.points and w.frame is live and w._lag == 65
    w.show_live(live, True, True, 1.151)
    assert w.frame is live and not w.points and not w.angles and not w.trail
    observation(w, live)
    w.set_observation(live, {}, {}, {})
    w.show_live(live, True, True, 1.095)
    assert not w.points
    for next_frame in (
        frame(3, 1.10, "B"),
        frame(3, 1.10, device="other"),
        frame(3, 1.10, rotation=90),
        frame(3, 1.10, crop="100 0 400 300"),
    ):
        observation(w, live)
        w.show_live(next_frame, True, True, 1.12)
        assert w.frame is next_frame and not w.points and not w.angles
    w.show_frame(live, {"LKnee": (1.0, 2.0)})
    assert w.points and not w._overlay
    w.show_frame(None)
    assert not w.points and w.image.isNull()


def test_drag_persists_proportional_position_without_focus_or_personal_data(ui):
    w, p = ui.image, ui.panel
    observation(w, frame(device="private-phone"))
    called = []
    w.focusAt.connect(lambda *args: called.append(args))
    key = "left_knee_deg"
    start = w.boxes[key].center().toPoint()
    target = QPoint(545, 241)
    QTest.mousePress(w, Qt.LeftButton, pos=start)
    QTest.mouseMove(w, target)
    QTest.mouseRelease(w, Qt.LeftButton, pos=target)
    w.grab()
    assert w.boxes[key].contains(target) and not w.click.isActive() and not called
    assert "private-phone" not in json.dumps(ui.prefs)
    restored = MetricPanel()
    restored.configure(ui.prefs)
    assert restored.positions == p.positions and ("cam01", key) in restored.positions
    w.resize(260, 155)
    w.grab()
    assert w.rect().contains(w.boxes[key].toRect())
    p.reset_positions()
    assert not p.positions
    restored.deleteLater()


def test_size_is_per_view_and_hidden_image_does_not_count_as_painted(ui):
    w, p = ui.image, ui.panel
    observation(w, frame())
    key, other = p.keys
    width = w.boxes[key].width()
    p.resize_readout("cam01", key, 1.75)
    w.grab()
    assert w.boxes[key].width() > width and w.boxes[other].width() == width
    assert not w.boxes[key].intersects(w.boxes[other])
    restored = MetricPanel()
    restored.configure(ui.prefs)
    assert restored.sizes == {("cam01", key): 1.75}
    restored.deleteLater()
    p.remove_metric(other)
    w.grab()
    assert list(w.boxes) == [key]
    p.reset_positions()
    assert not p.sizes
    before = w.paints
    w.layers["image"] = False
    observation(w, frame(1))
    assert w.paints == before


def test_add_via_joint_then_focus_returns(ui):
    p, w = ui.panel, ui.image
    called = []
    w.focusAt.connect(lambda *args: called.append(args))
    w.enlarged.connect(lambda: called.append("zoom"))
    observation(w, frame())
    pos = w._last_points["LKnee"].toPoint()
    # Plain joint clicks still request focus, a double-click cancels it.
    QTest.mouseClick(w, Qt.LeftButton, pos=pos)
    assert w.click.isActive()
    QTest.mouseDClick(w, Qt.LeftButton, pos=pos)
    assert not w.click.isActive() and called == ["zoom"]
    p.choose()
    p.picker.pick_button.click()
    w.grab()
    assert p.targeting and not w.boxes
    QTest.mouseClick(w, Qt.LeftButton, pos=pos)
    assert not p.targeting and not w.click.isActive()
    assert p.picker.side.currentData() == "left" and p.picker.part.currentData() == "knee"
    assert called == ["zoom"]
    p.picker.reject()
    QTest.mouseClick(w, Qt.LeftButton, pos=pos)
    w.click.stop()
    w._focus()
    assert called[-1][2] is False
    QTest.mousePress(w, Qt.LeftButton, pos=pos)
    w.pending = (*w.pending[:2], w.pending[2] - 0.6, w.pending[3])
    QTest.mouseRelease(w, Qt.LeftButton, pos=pos)
    w.click.stop()
    w._focus()
    assert called[-1][2] is True


def test_catalogue_filters_row_toggle_limit_and_apply(ui):
    p = ui.panel
    assert classify("left_ankle_index_deg_s") == ("ankle", "left", "角速度")
    assert classify("knee_diff_deg") == ("knee", "difference", "角度")
    assert classify("com_speed_m_s") == ("com", "center", "速率")
    assert joint_filter("RBigToe") == ("bigtoe", "right")
    assert joint_filter("Nose") is None
    p.choose()
    picker = p.picker
    assert set(picker.items) == set(p.definitions)
    picker.search.setText("左膝角速度")
    ui.app.processEvents()
    visible = [key for key, (item, *_rest) in picker.items.items() if not item.isHidden()]
    assert visible == ["left_knee_deg_s"]
    entry = picker.items[visible[0]][0]
    QTest.mouseClick(
        picker.options.viewport(), Qt.LeftButton, pos=picker.options.visualItemRect(entry).center()
    )
    assert picker.keys[-1] == visible[0]
    picker.items["neck_deg"][0].setCheckState(Qt.Checked)
    assert len(picker.keys) == 3 and "最多" in picker.hint.text()
    picker.basket[0].click()
    assert len(picker.keys) == 2 and p.keys[0] == "left_knee_deg"
    picker.accept_button.click()
    assert p.keys == ["right_knee_deg", "left_knee_deg_s"]
    assert p.graph.labels == [p.definitions["right_knee_deg"]]
    p.promote(1)
    assert p.graph.labels == [p.definitions["left_knee_deg_s"]]


def test_per_view_overlay_and_independent_switches(ui):
    p, w = ui.panel, ui.image
    other = Picture()
    other.resize(300, 180)
    p.bind_picture(other, "cam02")
    p.add(1.0, result(3.0), "cam01")
    observation(w, frame(), bones=False, value=3.0)
    observation(other, frame(device="phone2"), bones=False, value=45.0)
    assert other.boxes and other.angles["left_knee_deg"] == 45.0
    assert w.boxes and w.angles["left_knee_deg"] == 3.0
    assert other._readout_text("left_knee_deg") == ("左膝关节角度", "45.0°")
    assert w._readout_text("left_knee_deg") == ("左膝关节角度", "3.0°")
    p.add(1.04, dict(result(33.0, "3d"), quality={"group": ["cam01", "cam02"]}), "cam01")
    w.grab()
    other.grab()
    assert w.boxes and not other.boxes and p.primary["left_knee_deg"] == 33.0
    assert "cam02" in p.source
    assert w._readout_text("left_knee_deg") == ("左膝关节角度", "33.0°")
    assert p.readings[0][1].isHidden()
    p.set_overlays(True, ["cam02"])
    assert p.readings[0][1].isVisible() and p.readings[0][1].text() == "33.00°"
    p.set_overlays(True, ["cam01", "cam02"])
    assert p.readings[0][1].isHidden()
    p.plot.setChecked(False)
    w.grab()
    assert w.boxes and p.graph.isHidden()
    p.overlay.setChecked(False)
    p.plot.setChecked(True)
    w.grab()
    assert not w.boxes and not p.graph.isHidden()
    assert p.readings[0][1].isVisible()
    other.deleteLater()


def test_source_observation_lag_and_interval_detail(ui, monkeypatch):
    p, w = ui.panel, ui.image
    tips = []
    monkeypatch.setattr(
        "pose2sim_pipeline_gui.realtime_views.QToolTip",
        SimpleNamespace(showText=lambda pos, text, *args: tips.append(text)),
    )
    p.keys = ["left_knee_deg", "left_knee_deg_s"]
    for t, angle in [(0.0, 40.0), (0.1, 70.0), (0.2, 55.0)]:
        p.add(t, {"space": "2d", "metrics": dict(zip(p.keys, (angle, -25.0)))}, "cam01")
    p.refresh()
    observation(w, frame(), value=55.0)
    w.show_live(frame(2, 1.062), True, True, 1.08)
    w.grab()
    field = p.readings[0][0]
    assert field.text() == "左膝关节角度"
    assert w._readout_text(p.keys[0]) == (field.text(), "55.0°")
    for widget, pos in ((w, w.boxes[p.keys[0]].center().toPoint()), (field, field.rect().center())):
        ui.app.sendEvent(widget, QHelpEvent(QEvent.ToolTip, pos, widget.mapToGlobal(pos)))
    assert "62 毫秒" in tips[0] and "cam01" in tips[0]
    assert "二维投影" in tips[1] and "cam01" in tips[1]
    assert "最大值    70.00°    0.100 秒" in tips[1] and "最小值    40.00°    0.000 秒" in tips[1]
    assert "平均值    55.00°" in tips[1] and "角度变化范围    30.00°" in tips[1]
    p._manual_range((0.1, 0.2))
    field.click()
    assert "角度变化范围    15.00°" in tips[-1] and "平均值    62.50°" in tips[-1]
    p.readings[1][0].click()
    assert p.custom_window == (0.1, 0.2) and p.keys[0] == "left_knee_deg_s"
    assert "角度变化范围" not in tips[-1] and "-25.00 °/s" in tips[-1]
    p.expire()
    assert "当前 —" in p.details("left_knee_deg") and "15.00°" in p.details("left_knee_deg")
    p.clear()
    assert "cam01" not in p.details("left_knee_deg")


def test_long_metric_labels_fit_small_tiles_and_wrap_in_toolbar(ui):
    p, w = ui.panel, ui.image
    p.keys = ["left_ankle_index_deg_s", "right_ankle_index_deg_s", "ankle_index_diff_deg_s"]
    row = dict(zip(p.keys, (-124.2, 100.0, -224.2)))
    p.add(1.0, {"space": "2d", "metrics": row}, "cam01")
    f = frame()
    w.set_observation(f, {"LKnee": (326, 184)}, {}, row)
    w.show_live(f, True, True, 1.01)
    for size in [(640, 360), (241, 135), (135, 88)]:
        w.resize(*size)
        w.grab()
        assert len(w.boxes) == 3
        assert w._readout_text(p.keys[0]) == ("左踝关节角速度（足尖参照）", "-124.2 °/s")
        boxes = list(w.boxes.values())
        for i, rect in enumerate(boxes):
            assert w.rect().contains(rect.toRect())
            assert not any(rect.intersects(other) for other in boxes[:i])
    p.resize(600, 360)
    for overlay in (False, True):
        p.overlay.setChecked(overlay)
        for _ in range(4):
            ui.app.processEvents()
        for key, (field, value) in zip(p.keys, p.readings):
            assert field.width() >= field.fontMetrics().horizontalAdvance(field.text())
            assert field.text() == p.definitions[key][0]
            assert value.isHidden() is overlay


def test_curve_hover_does_not_bridge_missing_or_mutate_review_cursor(ui):
    p = ui.panel
    for t, value in [(0.0, 12.0), (0.1, 0.0), (0.2, None), (1.0, 15.0)]:
        p.add(t, result(value), "cam01")
    p.refresh()
    graph = p.graph
    graph.cursor = 1.0
    for t, expected in [(0.1, 0.0), (0.2, None), (0.6, None), (1.0, 15.0)]:
        graph.hover = 56 + graph.span_pixels() * t
        stamp, values = graph.inspected()
        assert stamp == pytest.approx(t)
        assert values[0] == expected
        graph.grab()
        assert graph.cursor == 1.0
    graph.zoom(0.5, 0.5)
    assert p.custom_window == pytest.approx((0.25, 0.75))
    graph.reset_range()
    assert graph.bounds() == (0.0, 1.0)


def test_overlay_close_add_follow_and_restart_preserve_main_selection(ui):
    p, image = ui.panel, ui.image
    left, right = p.keys
    p.add(1, result(45), "cam01")
    observation(image, frame())
    initial = p.graph.labels.copy()
    rect = image.boxes[left]
    QTest.mouseClick(image, Qt.LeftButton, pos=QPoint(round(rect.right() - 10), round(rect.center().y())))
    image.grab()
    assert not image.click.isActive() and p.picker is None
    assert list(image.boxes) == [right]
    assert p.overlay_keys("cam02") == p.keys == [left, right]
    assert p.readings[0][1].isVisible()
    p.choose(target="cam01")
    assert p.picker.windowTitle() == "机位 1 读数"
    p.picker.items["left_elbow_deg"][0].setCheckState(Qt.Checked)
    p.picker.accept_button.click()
    assert p.overlay_keys("cam01") == [right, "left_elbow_deg"]
    assert p.keys == [left, right] and p.graph.labels == initial
    p.choose(target="cam01")
    p.picker.basket[0].click()
    p.picker.basket[0].click()
    p.picker.accept_button.click()
    assert p.overlay_keys("cam01") == []
    restore = MetricPanel()
    restore.configure(ui.prefs)
    assert restore.overlay_keys("cam01") == []
    restore.deleteLater()
    p.choose(target="cam01")
    p.picker.link_button.click()
    assert "cam01" not in p.overrides and p.overlay_keys("cam01") == [left, right]
    p.remove_metric(left)
    assert p.overlay_keys("cam01") == [right]


def test_custom_chart_uses_same_units_and_keeps_readings_and_overlay(ui):
    p = ui.panel
    p.use_readings()
    original = list(p.keys)
    p.chart_button.click()
    picker = p.picker
    picker.items["left_elbow_deg_s"][0].setCheckState(Qt.Checked)
    assert "不同单位" in picker.hint.text()
    assert picker.keys == original
    for _ in original:
        picker.basket[0].click()
    picker.items["left_elbow_deg_s"][0].setCheckState(Qt.Checked)
    picker.accept_button.click()
    p.add(1.0, {"space": "2d", "metrics": {"left_elbow_deg_s": 10}}, "cam01")
    p.refresh()
    assert p.graph.samples == [(1.0, 10)]
    assert p.keys == p.overlay_keys("cam01") == original
    assert p.chart_legend.isVisible()
    p.remove_metric(original[1])
    assert p.chart_keys() == ["left_elbow_deg_s"]
    p.chart_button.click()
    p.picker.link_button.click()
    assert p.chart_keys() == [original[0]] and not p.chart_legend.isVisible()


def test_measured_range_freezes_until_reset_or_new_reference(ui):
    p = ui.panel
    key = p.keys[0]
    p.add(0.0, result(150), "cam01")
    p.measure.click()
    for t, value in ((0.1, 0.0), (0.2, 15.0), (0.3, 5.0)):
        p.add(t, result(value), "cam01")
    p.measure.click()
    p.add(0.4, result(95), "cam01")
    p.refresh()
    assert not p.measuring and p.measured[key].amplitude == 15.0
    assert "0.0° 至 15.0°" in p.extents[0].text()
    assert "15.00°" in p.details(key)
    assert p.readings[0][1].text() == "95.00°"
    p.measure.click()
    assert not p.measured and "150.0°" in p.extents[0].text()
    p.measure.click()
    p.set_reference("cam02")
    assert not p.measuring and not p.measured


def test_ranges_reset_on_missing_frames_and_dont_rewrite_the_source(ui):
    p = ui.panel
    key = p.keys[0]
    for t, value in ((0, 145), (.1, None), (.2, 12), (.3, 40)):
        p.add(t, result(value), "cam01")
    p.refresh()
    assert p.stats[key].amplitude == 28
    assert "3 / 4" in p.details(key)
    p.add(.9, result(90), "cam01")
    p.refresh()
    assert p.stats[key].count == 1 and p.stats[key].amplitude is None
    assert [v for _, v in p.graph.samples] == [145, None, 12, 40, None, 90]
    p.add(1, result(34), "cam01")
    p.refresh()
    assert p.stats[key].amplitude == 56


def test_heading_range_and_plot_unwrap_within_continuous_runs_only(ui):
    p = ui.panel
    key = "pelvis_yaw_deg"
    p.keys = [key]
    for i, value in enumerate((179, -179)):
        p.add(i / 10, {"space": "3d", "metrics": {key: value}}, "cam01")
    p.refresh()
    assert p.graph.samples == [(0, 179), (.1, 181)]
    assert p.stats[key].amplitude == 2
    assert p.stats[key].mean == 180
    assert p.primary[key] == p.rows[-1][1][key] == -179
    assert "2.00°" in p.details(key)
    p.add(1, {"space": "3d", "metrics": {key: -176}}, "cam01")
    p.refresh()
    assert p.stats[key].amplitude is None and p.graph.samples[-1][1] == -176


def test_knee_and_elbow_bending_magnitude_has_no_signed_axial_information():
    from pose2sim_pipeline_gui.live_geometry import _angles

    # Two opposite deflections, an arbitrary translated origin and identical bend magnitudes.
    for sign in (-1, 1):
        shift = np.array([127, -32, 85])
        values = [shift + x for x in ([0, 1, 0], [0, 0, 0], [sign, -1, 0])]
        joints = dict(zip(("LHip", "LKnee", "LAnkle", "RShoulder", "RElbow", "RWrist"), 2 * values))
        angles = dict(_angles(joints))
        assert angles["left_knee_deg"] == pytest.approx(45)
        assert angles["right_elbow_deg"] == pytest.approx(45)
