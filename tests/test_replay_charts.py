"""Linked plots, surface controls and projection do not need a GPU or an OpenSim installation."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt, QPointF, QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui.lab_anatomy import group_units
from pose2sim_pipeline_gui.lab_anatomy_view import MuscleChooser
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
    dialog = MuscleChooser(None, units, units[:3])
    try:
        assert [item.label.split(" · ")[1] for item in units[:3]] == ["前束", "中束", "后束"]
        dialog.search.setText("股直肌")
        assert dialog.items[units[0].key].isHidden()
        dialog.items[units[3].key].setCheckState(Qt.Checked)
        assert dialog.keys == [u.key for u in units[:4]]
        dialog.items[units[4].key].setCheckState(Qt.Checked)
        assert len(dialog.keys) == 5 and dialog.apply.isEnabled()
        dialog.clear()
        assert not dialog.keys and not dialog.apply.isEnabled()
        dialog.items[units[4].key].setCheckState(Qt.Checked)
        assert dialog.apply.isEnabled()
    finally:
        dialog.deleteLater()


def test_three_independent_rows_close_restore_and_sync_zoom(gui):
    s = Studio(SimpleNamespace())
    try:
        assert s.viewer.widget(1) == s.observer
        assert s.anatomy.overlay.parentWidget() == s.deck.main
        s.anatomy.curves = group_units("臀中肌", "r")
        s.force_plot.data = SimpleNamespace()
        s.muscle_toggle.setChecked(True)
        assert s.arrangement == ((0, 1, 2), False)
        assert s.dual.isEnabled() and all(not row.isHidden() for row in s.rows)
        s.dual.click()
        for i, (primary, secondary, single) in enumerate(((0, 2, 1), (0, 1, 2), (1, 2, 0))):
            s.pair.setCurrentIndex(i)
            assert s.traces[primary].secondary is s.traces[secondary]
            assert s.traces[single].reserve_right and not s.rows[single].isHidden()
            assert s.headers[secondary].parentWidget() is s.rows[primary]
        s.dual.click()
        assert all(h.parentWidget() is r for h, r in zip(s.headers, s.rows))
        s.force_toggle.click()
        assert s.arrangement == ((0, 1), False)
        s.dual.click()
        assert s.graph.secondary == s.muscle_graph and s.muscle_graph.isHidden()
        s.kin_toggle.click()
        assert s.graph.secondary is None and not s.muscle_graph.isHidden()
        s.force_toggle.click()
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
