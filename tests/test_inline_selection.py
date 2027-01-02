"""Verify embedded controls, guarded navigation and non-modal completion."""

import os
import time
from types import SimpleNamespace

import test_inline_calibration
import test_pose_editor
import test_trial_desktop
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QImage
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QWidget

from pose2sim_pipeline_gui import desktop
from pose2sim_pipeline_gui import pose_editor_ui as editor_ui
from pose2sim_pipeline_gui.lab_studio import Studio
from pose2sim_pipeline_gui.realtime_views import MetricPanel

trial, dashboard = test_pose_editor.trial, test_trial_desktop.dashboard


def test_project_panel_publish_and_cancel_do_not_overwrite_source(dashboard, monkeypatch):
    w = dashboard
    w.placement.continue_button.click()
    project = w.workspace.project_dir
    _, original = test_inline_calibration.fixture_files(project)
    source = original.read_bytes()
    w.reload_project()
    w.go(desktop.Page.CALIBRATION)
    w.calibrate()
    panel = w.project_panel
    test_inline_calibration.spin(panel)
    assert panel.isVisible() and not panel.isWindow()
    panel._place((111.0, 152.0))
    monkeypatch.setattr("pose2sim_pipeline_gui.project_calibration.confirm", lambda *a: False)
    w.go(desktop.Page.PROJECT)
    assert w.project_panel is panel and w.pages.currentIndex() == desktop.Page.CALIBRATION
    monkeypatch.setattr("pose2sim_pipeline_gui.project_calibration.confirm", lambda *a: True)
    w.go(desktop.Page.PROJECT)
    assert not w.project_panel and not list(original.parent.glob("Calib_MotionLab_*.toml"))
    w.go(desktop.Page.CALIBRATION)
    w.calibrate()
    panel = w.project_panel
    test_inline_calibration.spin(panel)
    panel.buttons[1].click()
    panel.use_all.click()
    test_inline_calibration.spin(panel)
    panel.confirmed.setChecked(True)
    panel.apply_btn.click()
    assert not w.project_panel, panel.message.text()
    assert original.read_bytes() == source
    assert len(list(original.parent.glob("Calib_MotionLab_*.toml"))) == 1
    assert len(list((project / "source" / "calibration_reviews").glob("*.json"))) == 1


def test_marking_is_guarded_until_dismissal(dashboard, trial, monkeypatch):
    w = dashboard
    w.placement.continue_button.click()
    w.choose_name(trial.name)
    frame = QImage(100, 100, QImage.Format_RGB32)
    frame.fill(Qt.black)
    monkeypatch.setattr(editor_ui.Editor, "_frame", lambda *args: frame)
    monkeypatch.setattr(editor_ui, "confirm", lambda *args: False)
    monkeypatch.setattr(QDialog, "exec", lambda *_: (_ for _ in ()).throw(AssertionError("modal")))
    editor_ui.open_editor(w)
    stop = time.monotonic() + 10
    while not getattr(w, "point_editor", None):
        QApplication.processEvents()
        assert time.monotonic() < stop
        time.sleep(0.005)
    editor = w.point_editor
    assert w.busy and editor.isVisible() and not editor.isWindow()
    editor.place(2, 42, 43)
    assert editor.session.edits
    index = w.pages.currentIndex()
    w.go(desktop.Page.PROJECT)
    w.choose_name("other")
    assert w.pages.currentIndex() == index and w.workspace.name == trial.name
    assert not w.close()
    assert w.isVisible() and editor.isVisible() and editor.session.edits
    monkeypatch.setattr(editor_ui, "confirm", lambda *args: True)
    editor.reject()
    assert not w.busy and w.point_editor is None
    w.go(desktop.Page.PROJECT)
    assert w.pages.currentIndex() == desktop.Page.PROJECT
    assert w.close()


def test_source_choice_closes_with_host(dashboard):
    w = dashboard
    editor_ui.choose_source(w, w.trial)
    assert w.busy and not w.point_editor.isWindow()
    assert w.close() and not w.busy


def test_toolbar_and_comparison_editors_never_create_windows(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    host = QWidget()
    host.setAttribute(Qt.WA_DontShowOnScreen)
    host.resize(820, 570)
    host.show()
    monkeypatch.setattr(QDialog, "exec", lambda *_: (_ for _ in ()).throw(AssertionError("modal")))
    p = MetricPanel()
    p.setParent(host)
    p.show()
    p.choose()
    app.processEvents()
    assert not p.picker.isWindow() and p.picker.isVisible()
    assert p.picker.pick_button.isHidden()
    p.picker.reject()
    assert p.picker is None
    studio = Studio(SimpleNamespace())
    studio.setAttribute(Qt.WA_DontShowOnScreen)
    studio.resize(1050, 650)
    studio.show()
    app.processEvents()
    try:
        assert studio.select_metrics(chart=0)
        selector = studio.metric_editor
        assert selector.isVisible() and not selector.isWindow()
        app.processEvents()
        row = selector.list.item(0)
        selected = row.checkState()
        QTest.mouseClick(
            selector.list.viewport(), Qt.LeftButton, pos=selector.list.visualItemRect(row).center()
        )
        assert row.checkState() != selected
        selector.reject()
        assert studio.metric_editor is None
        assert studio.select_metrics()
        studio.release_file()
        assert studio.metric_editor is None
    finally:
        studio.shutdown()
        studio.close()
        studio.deleteLater()
        host.close()
        host.deleteLater()
        app.sendPostedEvents(None, QEvent.DeferredDelete)
