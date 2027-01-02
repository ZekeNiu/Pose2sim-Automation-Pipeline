"""Synthetic catalogue, actual keyboard/mouse selection and hover. No device input."""

import math
import os

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui.realtime_metrics import METRICS
from pose2sim_pipeline_gui.realtime_picker import MetricPicker, MetricTrace


@pytest.fixture
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def visible(dialog):
    return [key for key, (item, _, _) in dialog.items.items() if not item.isHidden()]


def test_search_keeps_legacy_joint_names_and_proper_velocity_types(app):
    dlg = MetricPicker(None, METRICS, ["left_knee_deg"], live=True)
    dlg.show()
    try:
        for query in ("左膝角变化率", "左膝角速度", "左膝关节角速度", "左膝 角速度", "左侧 膝 °/s"):
            dlg.search.setText(query)
            assert visible(dlg) == ["left_knee_deg_s"]
        dlg.search.setText("右肩关节角度")
        assert visible(dlg) == ["right_shoulder_deg"]
        dlg.search.setText("不可能匹配")
        assert dlg.empty.isVisible() and not visible(dlg)
        dlg.filter_joint("RShoulder")
        assert dlg.part.currentData() == "shoulder" and dlg.side.currentData() == "right"
        assert all(name.startswith("right_shoulder_") for name in visible(dlg))
        dlg.kind.setCurrentIndex(dlg.kind.findData("角速度"))
        assert visible(dlg) == ["right_shoulder_deg_s"]
        dlg.options.setFocus()
        QTest.keyClick(dlg.options, Qt.Key_Space)
        assert dlg.keys == ["left_knee_deg", "right_shoulder_deg_s"]
        dlg.clear_button.click()
        assert not dlg.clear_button.isEnabled() and len(visible(dlg)) == len(METRICS)
    finally:
        dlg.close()


def test_narrow_selection_wraps_and_never_overlaps(app):
    selected = ["ankle_index_diff_deg_s", "right_ankle_index_deg_s", "left_ankle_index_deg"]
    dlg = MetricPicker(None, METRICS, selected, live=False)
    dlg.resize(490, 450)
    dlg.show()
    try:
        app.processEvents()
        assert dlg.pick_button.isHidden()
        for i, chip in enumerate(dlg.basket):
            assert dlg.selected_row.rect().contains(chip.geometry())
            assert METRICS[selected[i]][0] in chip.text()
            assert not any(w.geometry().intersects(chip.geometry()) for w in dlg.basket[:i])
        dlg.items["left_hip_deg"][0].setCheckState(Qt.Checked)
        assert "最多" in dlg.hint.text() and dlg.keys == selected
        dlg.search.setText("右肩")
        assert not dlg.hint.text()
        for _ in range(3):
            dlg.basket[0].click()
        assert not dlg.accept_button.isEnabled() and dlg.selected_row.isHidden()
        assert len(selected) == 3
    finally:
        dlg.close()


def test_hover_only_compares_values_for_same_recorded_time(app):
    graph = MetricTrace()
    graph.resize(520, 135)
    graph.labels = [("左膝关节角度", "°"), ("右膝关节角度", "°")]
    graph.samples = [(0.0, 0.0), (1.0, 21.0)]
    graph.overlays = [[(0.0, 4.0), (0.9, 7.0)]]
    graph.hover = 56 + graph.span_pixels()
    assert graph.inspected() == (1.0, [21.0, None])
    graph.hover = 56
    assert graph.inspected() == (0.0, [0.0, 4.0])
    graph.close()


def test_graph_skips_empty_axes_until_any_curve_has_data(app, monkeypatch):
    from pose2sim_pipeline_gui.lab_canvas import Trace

    graph = MetricTrace()
    drawn = []
    monkeypatch.setattr(Trace, "paintEvent", lambda widget, event: drawn.append(widget))
    graph.paintEvent(None)
    graph.samples = [(0, None), (1, math.nan)]
    graph.paintEvent(None)
    assert not drawn
    graph.overlays = [[(0, None), (1, 0.0)]]
    graph.paintEvent(None)
    assert drawn == [graph]
    graph.close()
