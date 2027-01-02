"""Native force inspection and the optional step of the recording workflow."""
from dataclasses import replace
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui import (
    desktop, forcepose_bridge, forcepose_report, lab_force, lab_projects, lab_readiness, lab_results, paths, workspace,
)
from pose2sim_pipeline_gui.forcepose_bridge import ForcePoseResult, ForcePoseSettings
from pose2sim_pipeline_gui.lab_force import ForceSeries
from pose2sim_pipeline_gui.lab_force_view import ForcePanel, ForcePlot


@pytest.fixture
def ui():
    app = QApplication.instance() or QApplication([])
    widgets = []

    def register(widget):
        widget.setAttribute(Qt.WA_DontShowOnScreen)
        widgets.append(widget)
        return widget

    yield register
    for widget in reversed(widgets):
        widget.close()
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


@pytest.fixture
def series(tmp_path):
    # The largest signed Y values on the two sides and their sum occur at
    # different times. Out-of-motion samples must not win a linked peak.
    t = np.array([1., 1.02, 1.04, 1.06, 1.08, 2., 2.02, 2.04, 2.06])
    n = np.zeros((len(t), 6))
    n[:, 1] = [900, 650, 525, 400, 200, 300, 190, 250, 220]
    n[:, 4] = [110, 200, 525, 300, 140, 280, 700, 500, 850]
    n[:, 0], n[:, 3] = -np.arange(1, 10), 5.
    n[:, 2], n[:, 5] = 2., -7.
    return ForceSeries(
        ForcePoseResult(tmp_path, tmp_path / "report.html", tmp_path / "metadata.json", len(t)),
        ForcePoseSettings("cam02.mp4", 50.), t, n, n / 50,
        np.array([1] * 5 + [2] * 4), np.array([True] + [False] * 7 + [True]), t * 60,
        current=True, intervals=((1.02, 1.06), (2., 2.04)),
    )


def test_watch_list_preserves_force_and_length_when_plots_are_closed(ui, series):
    from pose2sim_pipeline_gui.lab_anatomy import group_units
    from pose2sim_pipeline_gui.lab_studio import Studio

    s = ui(Studio(SimpleNamespace()))
    try:
        times = np.array([1.02, 1.04, 1.50, 2.04])
        s.record = SimpleNamespace(times=times)
        s.history = [(t, {}, True) for t in times]
        s.set_force(series)
        s.force_toggle.click()
        s.kin_toggle.click()
        assert s.chart.isHidden()
        unit = group_units("股直肌", "r")[0]
        s.anatomy.colors = SimpleNamespace(series=lambda key, mode: times * (10 if mode == "natural" else 1))
        s.watch.muscles = (unit,)
        s.watch.forces = ((1, 0), (1, 1), (1, 2))
        s.watch.rebuild()
        o = s.observer
        for key in o.selected:
            o._remove(key)
        assert not o.selected
        buttons = s.watch.buttons
        buttons[((1, 2), "N")][0].click()
        assert o.value.text() == "850.0"
        s.index = 1
        s.replot()
        assert o.value.text() == "1050.0"
        assert buttons[((1, 0), "N/kg")][0].text() == "10.500 N/kg"
        assert buttons[(unit.key, "mm")][0].text() == "10.4 mm"
        s.index = 2
        s.replot()
        assert o.value.text() == "—"
        assert buttons[(unit.key, "%")][0].text() == "1.5 %"
        s.set_force(None)
        assert not s.watch.forces and s.watch.muscles == (unit,)
        s.release_file()
        assert not buttons and o.selected and o.extra_focus is None
    finally:
        s.shutdown()


def test_standalone_side_peaks_table_and_replay_require_a_verified_sample(ui, series):
    viewed = []
    panel = ui(ForcePanel(viewed.append))
    panel.bind(series, "试次", can_preview=True)
    assert panel.samples.rowCount() == 9 and panel.index == 0
    assert "cam02.mp4" in panel.info.text() and "50 kg" in panel.info.text()
    assert panel.plot.axis.buttons[1].isChecked() and panel.plot.detail.buttons[False].isChecked()
    assert panel.plot.unit.buttons["N"].isChecked()
    assert panel.plot.legend.entries == [("左侧估算", "900.0"), ("右侧估算", "110.0")]
    assert len(panel.plot.trace.overlays) == 1
    assert panel.peak_indices == [0, 8] and "补帧" in panel.peaks[0].toolTip()
    panel.peaks[1].click()
    assert panel.index == 8 and not panel.view.isEnabled()
    panel.table.clicked.emit(panel.samples.index(2, 3))
    assert panel.index == 2 and panel.view.isEnabled()
    panel.view.click()
    assert viewed == [1.04]
    panel.plot.unit.buttons["N/kg"].click()
    assert panel.samples.index(2, 2).data() == "10.500"
    assert panel.samples.index(2, 5).data() == "10.500"
    assert panel.samples.index(2, 8).data() == "62.40"
    assert panel.plot.trace.marker_time == 1.04
    assert panel.table.selectionModel().selectedRows()[0].row() == 2
    panel.plot.trace.selected.emit(1.5)
    assert panel.index is None and not panel.view.isEnabled()
    assert not panel.plot.clock.text() and not panel.table.selectionModel().selectedRows()
    assert all(value == "—" for _, value in panel.plot.legend.entries)


def test_linked_rows_and_total_peak_use_original_samples_inside_each_span(ui, series):
    panel = ui(ForcePanel(lambda _: None, linked=True))
    panel.bind(series, can_preview=True)
    assert list(panel.rows) == [1, 2, 3, 5, 6, 7]
    assert panel.peak_indices == [1, 6] and panel.samples.rowCount() == 6
    assert panel.samples.index(3, 0).data() == "2.000"
    assert panel.samples.index(3, 7).data() == "2"
    panel.plot.trace.zoom(.25)
    panel.peaks[1].click()
    left, right = panel.plot.trace.bounds()
    assert left <= 2.02 <= right and right - left < 1.
    assert panel.table.selectionModel().selectedRows()[0].row() == 4
    panel.plot.detail.buttons[True].click()
    assert panel.peak_indices == [2] and panel.peaks[1].isHidden()
    assert "1050.00 N" in panel.peaks[0].text() and "1.040 s" in panel.peaks[0].text()
    panel.peaks[0].click()
    assert panel.plot.legend.entries == [("总力", "1050.0")]
    assert not panel.plot.trace.overlays
    panel.plot.axis.buttons[0].click()
    assert panel.plot.legend.entries == [("总力", "2.0")]
    panel.plot.axis.buttons[2].click()
    assert panel.plot.legend.entries == [("总力", "-5.0")]
    panel.plot.unit.buttons["N/kg"].click()
    assert panel.plot.legend.entries == [("总力", "-0.100")]
    panel.plot.detail.buttons[False].click()
    assert not panel.peaks[1].isHidden() and len(panel.plot.trace.overlays) == 1
    panel.seek(1.08)
    assert panel.index is None and panel.plot.trace.marker_time is None


def test_plot_respects_motion_gaps_sample_clock_and_ctrl_axis_selection(ui, series):
    plot = ui(ForcePlot())
    plot.bind(series)
    plot.move_cursor(1.033333, (0., 3.), sample_time=1.04)
    assert plot.trace.bounds() == (0., 3.)
    assert plot.trace.cursor == 1.033333 and plot.trace.marker_time == 1.04
    assert plot.clock.text() == "1.040 s"
    assert [t for t, v in plot.trace.samples if v is not None] == [1.02, 1.04, 1.06, 2., 2.02, 2.04]
    assert (2., None) in plot.trace.samples
    for axis in (0, 2):
        QTest.mouseClick(plot.axis.buttons[axis], Qt.LeftButton, Qt.ControlModifier)
    assert len(plot.trace.overlays) == 5 and len(plot.trace.styles) == 6
    assert [v for _, v in plot.legend.entries] == ["525.0", "525.0", "-3.0", "5.0", "2.0", "-7.0"]
    plot.detail.buttons[True].click()
    assert [v for _, v in plot.legend.entries] == ["1050.0", "2.0", "-5.0"]
    QTest.mouseClick(plot.axis.buttons[1], Qt.LeftButton, Qt.NoModifier)
    assert not plot.trace.overlays and plot.trace.marker_time == 1.04
    plot.move_cursor(1.5)
    assert plot.trace.marker_time is None and not plot.clock.text()
    plot.trace.zoom(.5)
    plot.bind(None)
    assert plot.trace.window is None and not plot.trace.samples and not plot.legend.entries


def test_history_and_empty_trial_cannot_reuse_previous_navigation(ui, series):
    historical = replace(series, current=False, intervals=(), source_frames=np.full(len(series.times), np.nan))
    standalone = ui(ForcePanel(lambda _: None))
    for button in [standalone.view, *standalone.peaks]:
        assert not button.isEnabled()
    standalone.plot.axis.buttons[2].click()
    assert not standalone.samples.rowCount() and not standalone.plot.trace.samples
    standalone.bind(historical, can_preview=True)
    assert "历史" in standalone.title.text() and standalone.view.isHidden()
    assert standalone.samples.index(1, 8).data() == "—"
    linked = ui(ForcePanel(lambda _: None, linked=True))
    linked.bind(series, can_preview=True)
    linked.bind(historical, can_preview=True)
    standalone.bind(None)
    for panel in (standalone, linked):
        assert panel.data is None and panel.index is None and not panel.info.text()
        assert "历史" not in panel.title.text() and not panel.view.isEnabled()
        assert not panel.samples.rowCount() and not panel.plot.trace.samples
        assert all(not b.isEnabled() and not b.text() and not b.toolTip() for b in panel.peaks)


def _wait_until(ready):
    deadline = time.monotonic() + 8
    while not ready():
        QApplication.processEvents()
        time.sleep(.005)
        assert time.monotonic() < deadline, "MotionLab did not finish the test task"


def _wait_idle(window):
    _wait_until(lambda: not window.busy)


@pytest.fixture
def workflow(ui, tmp_path, monkeypatch):
    """Exercise the real desktop callbacks and Qt task queue without decoding or inference."""
    import cv2

    for module in (paths, lab_projects, workspace, forcepose_bridge, desktop):
        for name, folder in (("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
                             ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards")):
            if hasattr(module, name):
                monkeypatch.setattr(module, name, tmp_path / folder)
    monkeypatch.setattr(desktop.LabWindow, "accelerator", lambda self: None)
    monkeypatch.setattr(lab_readiness.ReadinessPage, "refresh", lambda self: None)
    monkeypatch.setattr(desktop, "recover_analysis", lambda project: None)
    monkeypatch.setattr(desktop, "confirm", lambda *args: True)
    monkeypatch.setattr(cv2, "VideoCapture", lambda path: SimpleNamespace(read=lambda: (False, None), release=lambda: None))
    monkeypatch.setattr(lab_results, "WEIGHTS_PATH", tmp_path / "missing-model")
    w = workspace.ProjectWorkspace("可选受力")
    w.create()
    # Exercise force scheduling after the calibration gate. No pipeline is run here.
    (w.project_dir / "calibration/calib.toml").write_text("[metadata]\n", encoding="utf-8")
    (w.project_dir / "Config.toml").write_text("[project]\n", encoding="utf-8")
    for camera in ("cam01.mp4", "cam02.mp4"):
        (w.project_dir / "videos" / camera).touch()
    state = SimpleNamespace(committed=True, error=None, calls=[], alerts=[])

    def analyze(project, runner, log, **kwargs):
        state.calls.append(("motion", project.project_dir, kwargs["calibration_only"]))
        return state.committed

    def estimate(trial, settings, job, log):
        state.calls.append(("force", trial, settings))
        if state.error:
            raise state.error
        return SimpleNamespace(sample_count=471)

    monkeypatch.setattr(desktop, "run_analysis", analyze)
    monkeypatch.setattr(lab_results, "run_forcepose", estimate)
    window = ui(desktop.LabWindow())
    monkeypatch.setattr(window, "alert", state.alerts.append)
    window.choose_name(w.name)
    window.go(desktop.Page.ANALYSIS)
    window.section(0)
    state.window = window
    yield state
    _wait_idle(window)


@pytest.mark.parametrize("existing", [False, True])
def test_processing_captures_selected_camera_and_settings_before_project_reload(workflow, existing):
    w = workflow.window
    assert not w.estimate_force.isChecked() and w.optional_force.fields.isHidden()
    w.estimate_force.click()
    assert not w.optional_force.fields.isHidden()
    form = w.optional_force
    form.camera.setCurrentIndex(form.camera.findData("cam02.mp4"))
    form.mass.setText("63.5")
    form.start.setText("1.25")
    form.end.setText("7")
    expected = ForcePoseSettings("cam02.mp4", 63.5, 1.25, 7.)
    (w.original_btn if existing else w.compute_btn).click()
    _wait_idle(w)
    assert not workflow.alerts
    assert workflow.calls == [("motion", w.trial, False), ("force", w.trial, expected)]
    assert w.force.settings() == expected and w.analysis.currentIndex() == 1
    assert not w.estimate_force.isChecked() and w.optional_force.fields.isHidden()
    assert "471" in w.status.text()


@pytest.mark.parametrize("case", ["disabled", "calibration", "cancelled", "invalid"])
def test_processing_does_not_start_unrequested_or_invalid_estimation(workflow, case):
    w = workflow.window
    if case != "disabled":
        w.estimate_force.click()
    if case == "invalid":
        with pytest.raises(ValueError):
            w.analyze(existing=True)
        assert not workflow.calls and not w.busy
        return
    if case == "cancelled":
        w.optional_force.mass.setText("70")
        workflow.committed = False
    w.analyze(existing=True, calibration_only=case == "calibration")
    _wait_idle(w)
    assert not workflow.alerts
    assert workflow.calls == [("motion", w.trial, case == "calibration")]
    assert w.analysis.currentIndex() != 1


def test_force_failure_preserves_successful_motion_and_allows_standalone_retry(workflow):
    w = workflow.window
    w.estimate_force.click()
    w.optional_force.mass.setText("72.5")
    workflow.error = ValueError("测试组件缺失")
    w.analyze(existing=True)
    _wait_idle(w)
    assert [call[0] for call in workflow.calls] == ["motion", "force"]
    assert len(workflow.alerts) == 1 and "运动学已保存" in workflow.alerts[0]
    assert "测试组件缺失" in workflow.alerts[0]
    workflow.error = None
    w.force.ready = True
    w.force.update_actions()
    w.force.runbtn.click()
    _wait_idle(w)
    assert workflow.calls[-1] == workflow.calls[-2]
    assert len(workflow.calls) == 3 and "471" in w.status.text()


def test_unavailable_camera_after_analysis_never_substitutes_a_different_video(workflow, monkeypatch):
    w = workflow.window
    w.estimate_force.click()
    w.optional_force.fill(ForcePoseSettings("cam02.mp4", 68.))
    monkeypatch.setattr(lab_results, "trial_videos", lambda trial: [trial / "videos/cam01.mp4"])
    w.analyze(existing=True)
    _wait_idle(w)
    assert workflow.calls == [("motion", w.trial, False)]
    assert "重新选择机位" in w.status.text()


def test_missing_weights_still_allows_history_and_switching_camera_clears_it(workflow, series, monkeypatch):
    w = workflow.window
    history = replace(series, current=False, intervals=())
    forcepose_bridge.save_settings(w.trial, history.settings)
    folder = forcepose_bridge.result_root(w.trial, history.settings.camera)
    folder.mkdir(parents=True)
    (folder / "latest.json").write_text('{"run":"saved"}', encoding="utf-8")
    monkeypatch.setattr(lab_force, "load_force", lambda *args, **kwargs: history)
    w.reload_project()
    w.section(2)
    force = w.force
    _wait_until(lambda: force.data is history)
    assert not force.runbtn.isEnabled() and not force.exportbtn.isEnabled()
    assert force.showbtn.isEnabled() and not force.panel.isHidden()
    assert force.settings() == history.settings and w.optional_force.settings() == history.settings
    assert w.reports.force_panel.data is None and w.studio.force_plot.data is None
    opened = []
    new_report = folder / "独立报告" / "new.html"
    monkeypatch.setattr(forcepose_report, "export_saved_reports", lambda data: new_report if data is history else None)
    monkeypatch.setattr(w, "open_path", opened.append)
    force.showbtn.click()
    _wait_idle(w)
    assert opened == [new_report] and not history.result.report_path.exists()
    force.camera.setCurrentIndex(force.camera.findData("cam01.mp4"))
    assert not force.mass.text() and not force.showbtn.isEnabled()
    assert force.data is None and force.panel.isHidden() and not force.panel.samples.rowCount()
    assert not workflow.calls
