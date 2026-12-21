"""Muscle measurements stay paired with one model, motion and clock."""

from concurrent.futures import Future
from contextlib import closing
import json
import re
from threading import Event, get_ident
import time
from types import SimpleNamespace

import numpy as np
from openpyxl import load_workbook
import pytest

from pose2sim_pipeline_gui import lab_anatomy, lab_replay, paths, report
from pose2sim_pipeline_gui.report_muscles import export_payload, load_muscles, muscle_source


@pytest.fixture
def case(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    trial = tmp_path / "test"
    folder = trial / "kinematics"
    folder.mkdir(parents=True)
    motion = folder / "a.mot"
    motion.write_text("inDegrees=yes\nendheader\ntime knee_angle_r\n1 10\n1.1 20\n1.2 30\n2 15\n2.1 18\n")
    model = motion.with_suffix(".osim")
    model.write_text('<model><Coordinate name="knee_angle_r"/><GeometryPath/></model>')
    source = muscle_source(motion)
    times = np.array([1, 1.1, 1.2, 2, 2.1])
    tracks = dict(
        times=times, anatomy_version=lab_anatomy._VERSION, anatomy_source=np.array(["test", *source]),
        anatomy_keys=np.array(["glmed1_r", "glmed1_l", "glmed2_r", "ext_BRA_l", "Ps_L1_VB_l", "glmed3_r"]),
        anatomy_wrap_disagreement_m=np.array([0., 0., 0., 0., 0., 1.]),
        anatomy_length_mm=np.array([
            [100, 90, np.nan, 120, 120], [90, 110, 100, 90, 70], [10, 0, -2, 20, np.inf],
            [135, 151, 148, 160, 153], [1, 2, 3, 4, 5], [4, 5, 6, 7, 8],
        ]),
        anatomy_neutral_length_mm=np.array([100., 80., np.nan, 140., 0., 1.]),
    )
    calls = []

    def read(path, stop, identity, timestamps):
        assert path == motion and identity == source and np.array_equal(timestamps, times)
        calls.append(get_ident())
        return tracks

    monkeypatch.setattr(lab_replay, "anatomy_tracks", read)
    return SimpleNamespace(path=motion, trial=trial, out=tmp_path / "out", model=model, source=source,
                           times=times, tracks=tracks, calls=calls)


def _read(page):
    text = page.read_text(encoding="utf-8")
    return json.loads(re.search(r'id="records">(.*?)</script>', text).group(1))


def test_units_are_independent_per_bundle_and_use_their_own_neutral(case):
    data = load_muscles(case.path, Event(), case.source, case.times, case.tracks)
    assert not case.calls and data.tracks is case.tracks
    assert "glmed3_r" not in data.bundles
    right, left = data.bundles["glmed1_r"], data.bundles["glmed1_l"]
    assert right.opposite == left.unit.key and "前束" in left.unit.label
    assert right.excursion == 30 and (right.low, right.high, right.count) == (1, 3, 4)
    np.testing.assert_allclose(right.values("neutral"), [0, -10, np.nan, 20, 20])
    np.testing.assert_allclose(left.values("neutral"), [12.5, 37.5, 25, 12.5, -12.5])
    missing = data.bundles["glmed2_r"]
    assert missing.payload()["mm"] == [10, None, None, 20, None] and missing.count == 2
    assert missing.neutral is None and data.bundles["Ps_L1_VB_l"].neutral is None
    with pytest.raises(ValueError):
        missing.values("neutral")
    assert case.tracks["anatomy_length_mm"][2, 2] == -2


def test_excel_web_and_pending_native_export_use_one_measurement(case):
    saved = Future()
    saved.set_result(load_muscles(case.path, Event(), case.source, case.times))
    focus = ("glmed1_r", "neutral", True)
    web, book = report.generate_reports(case.trial, case.out, selected=case.path,
                                        muscle_data=saved, muscle_focus=focus)
    assert len(case.calls) == 1
    item, = _read(web)
    assert item["muscles"]["focus"] == list(focus)
    assert item["gaps"] == [3] and "force" not in item
    records = {b["key"]: b for b in item["muscles"]["bundles"]}
    assert records["glmed1_r"]["mm"] == [100, 90, None, 120, 120]
    assert records["glmed1_r"]["high"] == 3
    assert records["ext_BRA_l"]["region"] == "上肢"
    with closing(load_workbook(book, read_only=True)) as workbook:
        summary = list(workbook["肌肉长度摘要"].values)
        values = {row[1]: dict(zip(summary[0], row)) for row in summary[1:]}
        assert values["glmed1_r"]["最长时刻 (s)"] == 2
        assert values["glmed1_r"]["最短时刻 (s)"] == 1.1
        assert values["glmed1_r"]["长度范围 (mm)"] == 30
        assert values["ext_BRA_l"]["来源"] == "辅助路径"
        for sheet, mode in (("逐帧肌肉长度(mm)", "natural"), ("相对中立位变化(%)", "neutral")):
            rows = iter(workbook[sheet].values)
            headers = next(rows)
            samples = np.asarray(list(rows), dtype=float)
            assert np.array_equal(samples[:, 0], case.times)
            for b in saved.result().bundles.values():
                if mode == "neutral" and b.neutral is None:
                    assert b.unit.label not in headers
                else:
                    np.testing.assert_allclose(samples[:, headers.index(b.unit.label)], b.values(mode))


def test_default_and_missing_models_skip_optional_workers_and_keep_other_motion_records(case):
    b = case.path.with_name("b.mot")
    b.write_bytes(case.path.read_bytes())
    b.with_suffix(".osim").write_text("<model/>")
    baseline, _ = report.generate_reports(case.trial, case.out)
    first, second = _read(baseline)
    assert not case.calls and "muscles" not in first and "muscles" not in second
    web, book = report.generate_reports(case.trial, case.out, muscle_data=True)
    assert len(case.calls) == 1
    added, other = _read(web)
    assert len(added.pop("muscles")["bundles"]) == 5
    assert added == first and other == second
    with closing(load_workbook(book, read_only=True)) as workbook:
        assert "01_肌肉长度摘要" in workbook.sheetnames and "02_肌肉长度摘要" not in workbook.sheetnames
        assert "02_统计摘要" in workbook.sheetnames
    case.model.unlink()
    assert muscle_source(case.path) is None


@pytest.mark.parametrize("input_name", ["motion", "model", "times", "failed", "cancelled"])
def test_stale_or_interrupted_data_is_not_exported_as_current(case, input_name):
    data = load_muscles(case.path, Event(), case.source, case.times)
    times = case.times.copy()
    if input_name == "motion":
        case.path.write_text(case.path.read_text().replace("1 10", "1 15"))
    elif input_name == "model":
        case.model.write_text("<model><GeometryPath name='other'/></model>")
    elif input_name == "times":
        times[1] += .01
    elif input_name == "failed":
        data = Future()
        data.set_exception(RuntimeError("worker unavailable"))
    else:
        data = Future()
        data.cancel()
    assert export_payload(case.path, times, data, None) is None


@pytest.fixture
def native(case):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent, Qt
    from PySide6.QtWidgets import QApplication
    from pose2sim_pipeline_gui.lab_results import Results

    app = QApplication.instance() or QApplication([])
    calls = []
    host = SimpleNamespace(studio=SimpleNamespace(focus_muscle=lambda *args: calls.append(args)),
                           preview=calls.append, message=calls.append)
    window = Results(host)
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.refresh(case.trial)
    yield window, calls
    window.muscle_panel.clear()
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def wait_until(ready):
    from PySide6.QtWidgets import QApplication
    end = time.monotonic() + 5
    while not ready():
        QApplication.processEvents()
        time.sleep(.01)
        assert time.monotonic() < end


def test_native_lazy_matching_pair_time_and_replay(case, native):
    window, calls = native
    panel = window.muscle_panel
    assert not window.buttons[5].isHidden() and not case.calls
    assert panel.export() == (None, None)
    window.buttons[5].click()
    assert panel.job and isinstance(panel.export()[0], Future)
    wait_until(lambda: panel.job is None)
    assert len(case.calls) == 1 and case.calls[0] != get_ident()
    assert len(panel.items) == 5 and panel.active.unit.key == "glmed1_l"
    assert len(panel.trace.overlays) == 1 and (2., None) in panel.trace.samples
    assert all(style.shape == 0 and not style.dash for style in panel.trace.styles)
    panel.search.setText("glmed1_r")
    panel.mode.setCurrentIndex(1)
    panel.events[1].click()
    assert window.slider.value() == window.spatial_slider.value() == panel.slider.value() == 3
    assert panel.time.text() == "2.000 s" and panel.legend.entries[1] == ("右", "+20.0 %")
    assert panel.export()[1] == ("glmed1_r", "neutral", True)
    panel.preview.click()
    assert calls[0] == "osim" and calls[1][:3] == ("glmed1_r", "neutral", case.source)
    assert calls[1][-1] is case.tracks
    window.slider.setValue(2)
    assert panel.legend.entries[1] == ("右", "—") and not panel.preview.isEnabled()
    panel.trace.selected.emit(1.11)
    assert window.slider.value() == 1
    panel.compare.click()
    assert not panel.trace.overlays
    panel.search.setText("中束")
    assert panel.mode.currentData() == "natural" and not panel.mode.model().item(1).isEnabled()
    panel.search.clear()
    panel.region.setCurrentIndex(panel.region.findData("上肢"))
    assert panel.active.unit.key == "ext_BRA_l"
    panel.include.click()
    assert panel.export() == (None, None)
    window.buttons[0].click()
    window.buttons[5].click()
    assert len(case.calls) == 1
    case.model.write_text("<model/>")
    panel.preview.click()
    assert "重新载入" in calls[-1]


def test_switching_motion_cancels_pending_read_and_never_restores_old_labels(case, native, monkeypatch):
    window, _ = native
    started, cancelled = Event(), Event()

    def slow(path, stop, source, times):
        started.set()
        if stop.wait(timeout=4):
            cancelled.set()
        return case.tracks

    monkeypatch.setattr(lab_replay, "anatomy_tracks", slow)
    panel = window.muscle_panel
    window.buttons[5].click()
    wait_until(started.is_set)
    folder = case.trial / "other/kinematics"
    folder.mkdir(parents=True)
    (folder / "b.mot").write_bytes(case.path.read_bytes())
    window.refresh(folder.parent)
    wait_until(cancelled.is_set)
    assert panel.data is None and panel.job is None and panel.active is None
    assert not panel.trace.samples and not panel.table.rowCount()
    assert window.buttons[5].isHidden() and window.panels.currentIndex() == 0
    assert window.summary and window.web.isEnabled() and window.xls.isEnabled()


def test_replay_tracks_can_be_reused_without_atlas_registration(case, native):
    window, _ = native
    window.host.studio.anatomy = SimpleNamespace(skin=SimpleNamespace(tracks=case.tracks))
    window.buttons[5].click()
    wait_until(lambda: window.muscle_panel.data is not None)
    assert not case.calls and window.muscle_panel.data.tracks is case.tracks


def test_native_export_preserves_force_and_kinematic_selection_when_muscles_are_toggled(case, native, monkeypatch):
    window, _ = native
    host, panel = window.host, window.muscle_panel
    force = object()
    generated, opened = [], []

    def generate(trial, destination, **kwargs):
        assert trial == case.trial and destination == case.out
        generated.append(kwargs)
        return "web", "excel"

    host.need = lambda: SimpleNamespace(project_dir=case.trial, output_dir=case.out)
    host.force = SimpleNamespace(settings=lambda: force)
    host.open_path = opened.append
    host.run_task = lambda work, done: done(work(None))
    monkeypatch.setattr(report, "generate_reports", generate)
    window.export(0)
    assert not case.calls and generated[0]["muscle_data"] is None
    window.buttons[5].click()
    wait_until(lambda: panel.data is not None)
    panel.search.setText("glmed1_r")
    panel.mode.setCurrentIndex(1)
    panel.events[1].click()
    window.export(1)
    panel.include.click()
    window.export(0)
    assert opened == ["web", "excel", "web"]
    assert generated[1]["muscle_data"] is panel.data
    assert generated[1]["muscle_focus"] == ("glmed1_r", "neutral", True)
    assert generated[2]["muscle_data"] is generated[2]["muscle_focus"] is None
    assert generated[1]["focus"] == generated[2]["focus"] == ("knee_angle_r", "angle", 3)
    assert all(request["force_settings"] is force and request["selected"] == case.path for request in generated)


def test_worker_failure_keeps_motion_report_and_retry_usable(case, native, monkeypatch):
    window, _ = native
    panel = window.muscle_panel
    read = lab_replay.anatomy_tracks

    def unavailable(*_):
        raise RuntimeError("Missing geometry")

    monkeypatch.setattr(lab_replay, "anatomy_tracks", unavailable)
    window.buttons[5].click()
    wait_until(lambda: panel.job is None)
    assert panel.data is None and not panel.retry.isHidden()
    assert window.summary and window.web.isEnabled() and window.xls.isEnabled()
    monkeypatch.setattr(lab_replay, "anatomy_tracks", read)
    panel.retry.click()
    wait_until(lambda: panel.data is not None)
    assert panel.active.unit.key in panel.data.bundles


def test_force_and_muscle_tabs_keep_original_times_without_extrapolating(case, native):
    from pose2sim_pipeline_gui.forcepose_bridge import ForcePoseResult, ForcePoseSettings
    from pose2sim_pipeline_gui.lab_force import ForceSeries

    window, calls = native
    force, muscle = window.force_panel, window.muscle_panel
    stamps = np.array([1.06, 1.08, 1.10, 1.12, 1.14, 1.16, 1.18, 2., 2.02])
    values = np.arange(6 * len(stamps), dtype=float).reshape(len(stamps), 6)
    series = ForceSeries(
        ForcePoseResult(case.out, case.out / "report.html", case.out / "metadata.json", len(stamps)),
        ForcePoseSettings("cam02.mp4", 50.), stamps, values, values / 50,
        np.array([1] * 7 + [2] * 2), np.zeros(len(stamps), dtype=bool), stamps * 60,
        current=True, intervals=((1.06, 1.18), (2., 2.02)),
    )
    selected = []
    force.selected.connect(selected.append)
    window.set_force(series)
    assert force.index is None and not force.plot.clock.text()
    window.buttons[4].click()
    force.plot.trace.selected.emit(1.139)
    assert selected == [1.14] and window.slider.value() == 1
    assert force.plot.clock.text() == "1.140 s" and force.view.isEnabled()
    force.plot.unit.choose("N/kg")
    window.buttons[0].click()
    window.buttons[5].click()
    wait_until(lambda: muscle.data is not None)
    assert force.index == 4 and muscle.time.text() == "1.100 s" and selected == [1.14]
    muscle.search.setText("glmed1_r")
    muscle.events[1].click()
    assert force.plot.clock.text() == "2.000 s" and selected == [1.14]
    window.slider.setValue(2)
    assert force.index is None and not force.view.isEnabled() and not force.plot.clock.text()
    assert not force.table.selectionModel().selectedRows()
    assert all(value == "—" for _, value in force.plot.legend.entries)
    window.buttons[4].click()
    force.peaks[0].click()
    assert force.index == 8 and selected == [1.14, 2.02] and window.slider.value() == 3
    force.table.clicked.emit(force.samples.index(2, 0))
    assert force.index == 2 and selected[-1] == 1.10 and muscle.slider.value() == 1
    window.host.studio.chart = SimpleNamespace(show=lambda: None)
    window.host.studio.focus_sample = lambda *args: calls.append(args)
    window.preview_force(2.02)
    assert calls == ["osim", (2.02, series)]
    assert force.plot.clock.text() == "2.020 s" and selected == [1.14, 2.02, 1.1]
    window.set_force(None)
    assert window.panels.currentIndex() == 0 and window.slider.value() == 3


def test_isolated_force_sample_without_motion_does_not_seek_or_enable_replay(case, native):
    from pose2sim_pipeline_gui.forcepose_bridge import ForcePoseResult, ForcePoseSettings
    from pose2sim_pipeline_gui.lab_force import ForceSeries

    window, calls = native
    stamps = np.array([1.02, 1.04])
    values = np.ones((2, 6))
    series = ForceSeries(
        ForcePoseResult(case.out, case.out / "report.html", case.out / "metadata.json", len(stamps)),
        ForcePoseSettings("cam02.mp4", 50.), stamps, values, values / 50,
        np.array([1, 1]), np.array([False, False]), stamps * 60,
        current=True, intervals=((1.02, 1.04),),
    )
    window.slider.setValue(2)
    window.set_force(series)
    force = window.force_panel
    force.seek(1.02)
    assert force.index == 0 and not force.view.isEnabled() and window.slider.value() == 2
    window.preview_force(1.02)
    assert not calls
