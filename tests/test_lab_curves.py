"""Independent observation and comparison state, Qt popups and shared time axes."""

import math

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent, QObject, Qt
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton

from pose2sim_pipeline_gui.lab_canvas import curve_style, trace_path
from pose2sim_pipeline_gui.lab_metrics import Metric, point_catalog
from pose2sim_pipeline_gui.lab_observer import Observer, SelectionDialog
from pose2sim_pipeline_gui.lab_studio import Studio, trend_samples

KNEES = ("right_knee_deg", "left_knee_deg")
HIPS = ("right_hip_deg", "left_hip_deg")


@pytest.fixture
def gui():
    app = QApplication.instance() or QApplication([])
    yield app
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


@pytest.fixture
def observer(gui):
    w = Observer()
    yield w
    w.deleteLater()


def test_controls_are_never_shown_as_top_level_windows(gui):
    class Probe(QObject):
        def eventFilter(self, obj, event):
            if event.type() == QEvent.Show and isinstance(obj, (QCheckBox, QPushButton)) and obj.isWindow():
                flashes.append((type(obj).__name__, obj.text()))
            return False

    flashes = []
    probe = Probe()
    gui.installEventFilter(probe)
    try:
        w = Observer()
        w.setAttribute(Qt.WA_DontShowOnScreen)
        w.show()
        for unit in (None, "°", "m/s", None):
            dialog = SelectionDialog(w, point_catalog(), KNEES, KNEES[0], compare_unit=unit)
            dialog.setAttribute(Qt.WA_DontShowOnScreen)
            dialog.show()
            dialog.search.setText("膝")
            dialog.search.clear()
            gui.processEvents()
            assert all(not checkbox.isWindow() for checkbox in dialog.buttons.values())
            dialog.reject()
            dialog.deleteLater()
        w.pick("left_hip")
        w._remove("left_hip_deg")
        gui.processEvents()
        w.close()
        w.deleteLater()
        assert not flashes
    finally:
        gui.removeEventFilter(probe)


def test_single_follow_and_comparison_are_independent(observer):
    o = observer
    assert o.selected == KNEES
    o._buttons[KNEES[0]][0].click()
    assert o.plot_fields == (KNEES[0],)
    o.set_comparison(HIPS)
    assert o.selected == KNEES
    o._buttons[KNEES[1] + "_s"][0].click()
    o._remove(KNEES[0])
    assert o.field == KNEES[1] + "_s"
    assert o.plot_fields == HIPS
    title, labels = o.comparison_labels({HIPS[1]: 4.21})
    assert "角度" in title and [value for _, value in labels] == ["—", "4.2"]
    o.set_comparison(())
    assert o.plot_fields == (KNEES[1] + "_s",)
    assert o.selected == (KNEES[1],)


@pytest.mark.parametrize(
    "fields",
    [
        [KNEES[0]],
        [KNEES[0], KNEES[0]],
        [KNEES[0], HIPS[0] + "_s"],
        [KNEES[0], "pelvis_speed_m_s"],
        [KNEES[0], "missing"],
    ],
)
def test_invalid_comparison_preserves_plot(observer, fields):
    observer.set_comparison(KNEES)
    with pytest.raises(ValueError):
        observer.set_comparison(fields)
    assert observer.plot_fields == KNEES


def test_comparison_draft_units_search_order_and_cancel(observer):
    o = observer
    o.set_comparison(HIPS)
    dialog = SelectionDialog(o, point_catalog(), HIPS, HIPS[0], compare_unit="°")
    dialog.search.setText("膝")
    for k in KNEES:
        dialog.buttons[k].click()
    assert dialog.selected_fields() == [*HIPS, *KNEES]
    dialog.buttons["right_elbow_deg"].click()
    assert len(dialog.selected_fields()) == 5 and dialog.confirm.isEnabled()
    dialog.buttons["right_elbow_deg"].click()
    dialog.tags[0].click()
    assert dialog.buttons["right_elbow_deg"].isEnabled()
    dialog.groups.setCurrentIndex(dialog.groups.findData("°/s"))
    assert dialog.curve_fields() == [k + "_s" for k in [HIPS[1], *KNEES]]
    dialog.search.clear()
    dialog.groups.setCurrentIndex(dialog.groups.findData("m/s"))
    assert not dialog.confirm.isEnabled()
    assert dialog.buttons[KNEES[0]].isHidden()
    for k in ("pelvis_vx_m_s", "pelvis_vz_m_s"):
        dialog.buttons[k].click()
    assert dialog.confirm.isEnabled()
    assert dialog.curve_fields() == ["pelvis_vx_m_s", "pelvis_vz_m_s"]
    assert dialog.groups.findData("m") == -1  # Only one displacement channel.
    dialog.reject()
    dialog.deleteLater()
    assert o.plot_fields == HIPS


def test_remember_sources_and_do_not_plot_an_unrelated_metric(observer):
    o = observer
    o.set_comparison(HIPS)
    o.use_points({"RHip", "RKnee", "RAnkle"}, allow_space=False)
    assert not o.comparison and not o.can_compare
    o.use_points()
    assert o.comparison == HIPS
    catalogue = [Metric("下肢", name, name, "", name + "_deg", coordinate=name) for name in ("left", "right")]
    o.use_mot(None, prepared=(catalogue, []))
    assert not o.comparison
    o.set_comparison(["left_deg", "right_deg"])
    o.use_points()
    assert o.comparison == HIPS
    o.use_mot(None, prepared=(catalogue, []))
    assert o.comparison == ("left_deg", "right_deg")
    o.select_coordinate("right")
    assert o.plot_fields == ("right_deg",)  # Explicit report navigation restores follow mode.


def test_missing_values_and_gaps_are_not_bridged():
    points = [
        (0, {"a": 0, "b": 0}, True),
        (0.1, {"a": 1, "b": 1}, True),
        (0.2, {"b": 2}, True),
        (0.3, {"a": 3, "b": 3}, True),
        (0.4, {"a": 4, "b": 4}, True),
        (0.5, {"a": 5, "b": 5}, False),
        (0.6, {"a": 6, "b": 6}, False),
        (1.5, {"a": 7, "b": 7}, False),
        (1.6, {"a": 8, "b": 8}, False),
    ]
    a, b = trend_samples(points, ["a", "b"])
    assert [t for t, _ in a] == [t for t, _ in b]

    def starts(series):
        path = trace_path(series, float, float)
        return [path.elementAt(i).x for i in range(path.elementCount()) if path.elementAt(i).isMoveTo()]

    assert starts(a) == [0, 0.3, 0.5, 1.5]
    assert starts(b) == [0, 0.5, 1.5]
    b[2] = (0.2, math.nan)
    assert starts(b) == starts(a)


def test_four_colors_and_follow_button_with_live_missing_channel(gui):
    s = Studio(None)
    try:
        fields = (*KNEES, *HIPS)
        s.history = [
            (
                i / 30,
                {field: 10 * j + i if i != 4 or j != 2 else None for j, field in enumerate(fields)},
                True,
            )
            for i in range(5)
        ]
        s.observer.set_comparison(fields)
        assert len(s.graph.overlays) == 3
        assert s.legend.entries[2][1] == "—"
        s.graph.resize(690, 120)
        s.legend.resize(420, 27)
        assert not s.legend.grab().isNull()
        image = s.graph.grab().toImage()
        colors = {image.pixelColor(x, y).name() for y in range(image.height()) for x in range(image.width())}
        expected = [curve_style(m) for key in fields for m in point_catalog() if m.field == key]
        assert len({s.color for s in expected}) == 4
        assert {s.color for s in expected} <= colors
        assert tuple(expected) == s.graph.styles == s.legend.styles
        s.observer.set_comparison(fields[::-1])
        assert s.legend.styles == s.graph.styles == tuple(reversed(expected))
        s.observer.set_comparison(fields[1:])
        assert s.legend.styles == tuple(expected[1:])
        assert not hasattr(s, "follow_btn")
        s.observer.set_comparison(())
        assert not s.graph.overlays and not s.legend.entries
    finally:
        s.shutdown()
        s.deleteLater()


def test_styles_encode_joint_side_and_motion(gui):
    from pose2sim_pipeline_gui.lab_metrics import _axis

    def style_of(name):
        group, joint, title = _axis(name)
        return curve_style(Metric(group, joint, title, "", name + "_deg", coordinate=name))

    hips = [style_of("hip_" + axis + "_l") for axis in ("flexion", "adduction", "rotation")]
    assert len(set(hips)) == 3 and len({x.dash for x in hips}) == 3
    assert hips[0] == curve_style(next(m for m in point_catalog() if m.field == "left_hip_deg"))
    assert hips[0].color != style_of("hip_flexion_r").color
    assert hips[0].shape == style_of("hip_flexion_r").shape == 0
    fields = [m for m in point_catalog() if m.field.startswith("pelvis_") and m.unit == "m/s"]
    assert len({curve_style(m) for m in fields}) == 4
    assert len({curve_style(m) for m in point_catalog() if m.unit == "m/s"}) == sum(
        m.unit == "m/s" for m in point_catalog()
    )


def test_selector_symbols_survive_removal_and_unit_change(observer):
    dialog = SelectionDialog(observer, point_catalog(), [*HIPS, *KNEES], HIPS[0], compare_unit="°")
    try:
        tag = dialog.tags[1]
        original = tag.styleSheet(), tag.text()
        assert not tag.icon().isNull()
        dialog.tags[0].click()
        dialog.groups.setCurrentIndex(dialog.groups.findData("°/s"))
        assert (dialog.tags[0].styleSheet(), dialog.tags[0].text()) == original
    finally:
        dialog.deleteLater()


def test_four_curves_keep_joint_side_and_direction_when_narrow(gui):
    from PySide6.QtGui import QFont, QFontMetrics

    from pose2sim_pipeline_gui.lab_canvas import fit_curve_name

    font = QFont()
    font.setPixelSize(13)
    metrics = QFontMetrics(font)
    width = metrics.horizontalAdvance("左髋屈伸")
    assert fit_curve_name("左髋 · 内收 / 外展", metrics, width) == "左髋收展"
    assert fit_curve_name("右髋 · 内旋 / 外旋", metrics, width) == "右髋旋转"
    width = metrics.horizontalAdvance("左髋关节夹角")
    assert fit_curve_name("左髋关节躯干与大腿夹角", metrics, width) == "左髋关节夹角"
    assert fit_curve_name("右踝关节小腿与足轴夹角", metrics, width) == "右踝关节夹角"
    assert fit_curve_name("右腕关节前臂与手掌夹角", metrics, width) == "右腕关节夹角"
    assert fit_curve_name("右髋关节内旋与外旋", metrics, width) == "右髋关节旋转"
