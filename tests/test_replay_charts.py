"""Linked plots, surface controls and projection do not need a GPU or an OpenSim installation."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt, QPointF, QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui.lab_anatomy import group_units
from pose2sim_pipeline_gui.lab_metric_dialog import MetricDialog, KIN, LENGTH, FORCE
from pose2sim_pipeline_gui.lab_canvas import ModelView, Trace
from pose2sim_pipeline_gui.lab_studio import Studio


@pytest.fixture
def gui():
    app = QApplication.instance() or QApplication([])
    yield app
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_different_axes_share_x_but_keep_scale_and_actual_selection(gui):
    angle, length = Trace(), Trace()
    angle.samples = [(3., 0.), (4., 60.), (5., 118.)]
    length.samples = [(3., 451.), (4., 453.), (5., 472.)]
    angle.resize(712, 200)
    angle.secondary = length
    angle.cursor = length.cursor = 4.
    length.include_zero = False
    assert angle.time_at(356) == 4.
    assert angle.time_at(656) == 5.
    assert angle.limits(3., 5.) == (0., 118.)
    assert length.limits(3., 5.)[0] > 440
    angle.rangeChanged.connect(length.set_range)
    angle.zoom(.5, 4.)
    assert angle.bounds() == length.bounds() == (3.5, 4.5)
    assert 58 < angle.limits(*angle.bounds())[0] < 60
    assert angle.time_at(356) == 4.
    assert not angle.grab().isNull()
    angle.reveal(3.)
    assert length.window == (3., 4.)
    angle.reset_range()
    assert angle.window is length.window is None
    assert length.samples[-1][1] == 472.
    for w in (angle, length):
        w.deleteLater()


def test_curve_dialog_preserves_selection_order_across_filters(gui):
    units = (*group_units("臀中肌", "r"), *group_units("股直肌", "l"), *group_units("股直肌", "r"))
    assert len(units) == 5
    s = Studio(SimpleNamespace())
    s.model, s.anatomy.skin = {}, SimpleNamespace()
    s.anatomy.units, s.anatomy.curves = units, units[:3]
    dialog = MetricDialog(s, chart=LENGTH)
    try:
        assert [item.label.split(" · ")[1] for item in units[:3]] == ["前束", "中束", "后束"]
        dialog.query.setText("股直肌")
        assert dialog.items[LENGTH, units[0].key][0].isHidden()
        dialog.items[LENGTH, units[3].key][0].setCheckState(Qt.Checked)
        assert dialog.selected() == [(LENGTH, u.key) for u in units[:4]]
        dialog.items[LENGTH, units[4].key][0].setCheckState(Qt.Checked)
        assert len(dialog.selected()) == 5 and dialog.apply.isEnabled()
        dialog.clear.click()
        assert not dialog.selected() and not dialog.apply.isEnabled()
        dialog.items[LENGTH, units[4].key][0].setCheckState(Qt.Checked)
        assert dialog.apply.isEnabled()
        dialog.reject()
        assert s.anatomy.curves == units[:3]
    finally:
        dialog.deleteLater()
        s.deleteLater()


def test_cross_category_readouts_use_one_draft_and_the_first_metric(gui):
    s = Studio(SimpleNamespace())
    s.model, s.anatomy.skin = {}, SimpleNamespace()
    u = group_units("臀中肌", "r")[0]
    s.anatomy.units = (u,)
    s.anatomy.colors = SimpleNamespace(series=lambda *_: [123.])
    s.force_plot.data = SimpleNamespace()
    s.index = 0
    d = MetricDialog(s)
    try:
        assert d.kinds == [KIN, LENGTH, FORCE]
        d.clear.click()
        key = next(iter(s.observer._catalog))
        first = (FORCE, (1, 0))
        for kind, field in (first, (LENGTH, u.key), (KIN, key)):
            d.buttons[kind].click()
            assert all("·" not in item.text() for item, _ in d.items.values())
            d.items[kind, field][0].setCheckState(Qt.Checked)
        assert d.selected() == [first, (LENGTH, u.key), (KIN, key)]
        d.accept()
        d.commit()
        assert s.observer.extra_focus == ((1, 0), "N")
        assert not s.bones.draw_joints and not s.sticks.joints
        assert s.watch.muscles == (u,) and s.watch.forces == ((1, 0),)
        d.remove(d.chosen.item(0))
        d.commit()
        assert s.observer.extra_focus == (u.key, "mm")
        d.remove(d.chosen.item(0))
        d.commit()
        assert s.observer.extra_focus is None and s.observer.field == key
    finally:
        d.deleteLater()
        s.deleteLater()


def test_leaving_model_removes_unavailable_overlay_and_blocks_stale_actions(gui):
    s = Studio(SimpleNamespace())
    try:
        s.model = {}
        s.arrange()
        assert not s.overlay_buttons[KIN].isHidden()
        s.release_file()
        assert s.overlay_buttons[KIN].isHidden()
        assert not s.select_metrics(primary=KIN)
        assert not s.select_metrics(chart=LENGTH)
        s.observer.use_points(set())
        assert not s.select_metrics()
    finally:
        s.shutdown()
        s.deleteLater()


def test_replay_header_keeps_zoom_before_the_two_metric_actions(gui):
    s = Studio(SimpleNamespace())
    try:
        s.model = {}
        s.anatomy.curves = group_units("臀中肌", "r")
        s.force_plot.data = SimpleNamespace()
        s.muscle_toggle.setChecked(True)
        selectors = (s.compare_btn, s.anatomy.choose, s.force_choose)
        for primary, secondary in ((KIN, LENGTH), (LENGTH, FORCE), (FORCE, KIN)):
            s.set_overlay(primary, secondary)
            for i, header in enumerate(s.headers):
                row = header.layout()
                zoom = row.indexOf(s.zoomers[i])
                assert zoom >= 0 and row.indexOf(selectors[i]) == zoom + 1
                assert row.indexOf(s.overlay_buttons[i]) == zoom + 2
                assert s.zoomers[i].isHidden() == (i != primary)
                assert s.overlay_buttons[i].isHidden() == (i == secondary)
            s.toggle_overlay(primary)
    finally:
        s.shutdown()
        s.deleteLater()


@pytest.mark.parametrize("detailed,moving", [(True, True), (True, False), (False, False)])
def test_layer_visibility_preserves_available_bone_and_shoulder_detail(gui, detailed, moving):
    from pose2sim_pipeline_gui.lab_bone_atlas import BoneAtlas

    s = Studio(SimpleNamespace())
    try:
        poses = np.eye(3, 4, dtype="f4")[None, None]
        model = dict(vertices=np.eye(3, dtype="f4")[None], group=np.array([0]), poses=poses)
        registered = {**model, "vertices": model["vertices"] * 1.1}
        shoulder = poses.copy() if moving else None
        model["_bone_display"] = BoneAtlas(registered, shoulder, {}) if detailed else None
        s.bones.load(model)
        a = s.anatomy
        a.skin = SimpleNamespace(indices=lambda *args: ("muscle",))
        a.colors = SimpleNamespace()
        a.configure()
        for key, visible in (("bones", False), ("muscles", False), ("bones", True), ("muscles", True)):
            a.picker.switches[key].setChecked(visible)
            assert s.bones.draw_bones == a.picker.bones
            assert bool(s.bones.subsets) == a.picker.muscles
            assert s.bones._geometry["vertices"] is (registered if detailed else model)["vertices"]
            assert s.bones._geometry["poses"] is (shoulder if moving else poses)
            assert a.colors.shoulder_active is s.bones.shoulder_active is moving
    finally:
        s.shutdown()
        s.deleteLater()


def test_three_independent_rows_close_restore_and_sync_zoom(gui):
    s = Studio(SimpleNamespace())
    try:
        assert s.viewer.widget(1) == s.sidebar and s.sidebar.currentWidget() == s.observer
        assert s.anatomy.overlay.parentWidget() == s.deck.main
        s.anatomy.curves = group_units("臀中肌", "r")
        s.force_plot.data = SimpleNamespace()
        s.muscle_toggle.setChecked(True)
        assert s.arrangement == ((0, 1, 2), False)
        assert not hasattr(s, "dual") and all(not row.isHidden() for row in s.rows)
        # Keep room for all three plots in the minimum-height replay window.
        assert sum(t.minimumHeight() for t in s.traces) <= 126
        assert s.traces[-1].show_time
        for primary, secondary, single in ((0, 2, 1), (0, 1, 2), (1, 2, 0), (2, 1, 0), (2, 0, 1), (1, 0, 2)):
            s.set_overlay(primary, secondary)
            assert s.traces[primary].secondary is s.traces[secondary]
            assert s.traces[single].reserve_right and not s.rows[single].isHidden()
            assert s.headers[secondary].parentWidget() is s.rows[primary]
            assert s.traces[single].minimumHeight() == 82
        s.toggle_overlay(1)
        assert all(h.parentWidget() is r for h, r in zip(s.headers, s.rows))
        s.force_toggle.click()
        assert s.arrangement == ((0, 1), False)
        s.set_overlay(0, 1)
        assert s.graph.secondary == s.muscle_graph and s.muscle_graph.isHidden()
        s.kin_toggle.click()
        assert s.graph.secondary is None and not s.muscle_graph.isHidden()
        s.force_toggle.click()
        assert s.overlay_pair is None
        s.set_overlay(1, 2)
        assert s.muscle_graph.secondary == s.force_plot.trace
        s.muscle_graph.samples = [(0., 31.), (1., 42.)]
        s.muscle_graph.zoom(.5)
        assert all(t.window == (.25, .75) for t in s.traces)
        s.muscle_toggle.click()
        assert s.arrangement == ((2,), False)
        assert not s.force_plot.trace.isHidden()
        s.force_toggle.click()
        assert s.chart.isHidden()
        # Reopening just one row must not also turn the previous row back on.
        s.muscle_toggle.click()
        assert s.arrangement == ((1,), False)
        assert not s.kin_toggle.isChecked()
        s.muscle_toggle.click()
        s.kin_toggle.click()
        assert not s.chart.isHidden() and s.arrangement == ((0,), False)
        s.release_file()
        assert all(t.window is None and t.domain is None for t in s.traces)
        assert not s.anatomy.curves and s.anatomy.overlay.isHidden()
    finally:
        s.shutdown()
        s.deleteLater()


def test_overlay_insets_do_not_shift_camera_pivot_or_clip_later_frames(gui):
    view = ModelView()
    view.resize(624, 351)
    poses = np.tile(np.eye(3, 4, dtype="f4"), (2, 2, 1, 1))
    poses[1, 1, 1, 3] = 2.
    poses[1, :, 0, 3] = 5.
    verts = np.array([[[-.1, 0, 0], [.1, 0, 0], [0., .1, 0]]]*2, np.float32)
    view.load(dict(vertices=verts, group=np.arange(2), poses=poses))
    try:
        center = view._view_center()
        assert view.span > 2.1 and view.breadth < 1.
        view.set_insets(320, 50)
        np.testing.assert_allclose(view._offset(QPointF(152, 150.5)), 0)
        view.index = 1
        np.testing.assert_allclose(view._view_center() - center, [5., 0., 0.])
        view.set_insets(0, 0)
        np.testing.assert_allclose(view._offset(QPointF(312, 175.5)), 0)
    finally:
        view.deleteLater()


def test_missing_or_changed_model_prevents_pairing(tmp_path, monkeypatch):
    from threading import Event
    from pose2sim_pipeline_gui import lab_replay
    motion = tmp_path / "trial.mot"
    motion.write_bytes(b"old-motion")
    model = motion.with_suffix(".osim")
    model.write_bytes(b"old-model")
    monkeypatch.setattr(lab_replay, "paired_model", lambda path: model if model.is_file() else None)
    source = lab_replay.model_identity(motion)
    times = np.arange(2)
    def replace(*args, **kwargs):
        model.write_bytes(b"new-model")
        return dict(times=times)
    monkeypatch.setattr(lab_replay, "_export_model", replace)
    with pytest.raises(ValueError):
        lab_replay.anatomy_tracks(motion, Event(), source, times)
    with pytest.raises(ValueError):
        lab_replay.anatomy_tracks(motion, Event(), source, times)


def test_rigid_or_incomplete_skeleton_never_acquires_muscle_data():
    from threading import Event
    from pose2sim_pipeline_gui.lab_atlas import register
    assert register(dict(times=np.arange(4)), Event()) is None
