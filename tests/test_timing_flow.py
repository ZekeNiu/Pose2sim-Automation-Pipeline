"""Exercise the shared timing flow on isolated VFR recordings, without opening a camera."""
import os
from pathlib import Path
import time

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication, QWidget

from pose2sim_pipeline_gui import analysis_time, lab_ui
from pose2sim_pipeline_gui.analysis_flow import TimingPanel
from pose2sim_pipeline_gui.capture_store import CaptureStore, _folder
from pose2sim_pipeline_gui.inline_panel import present_inline
from pose2sim_pipeline_gui.realtime_alignment import AlignmentDialog, OriginalFrames, load_capture
from pose2sim_pipeline_gui.realtime_capture import Frame, LocalClip, finish_clip, new_measurement
from pose2sim_pipeline_gui.workspace import ProjectWorkspace
from test_capture_store import CAPTURE, CAMERAS, take, videos
from test_project_folders import isolated


def clips():
    import cv2

    pytest.importorskip("av")
    w = new_measurement(["正面", "侧面"])
    store = CaptureStore()
    store.begin(w, CAPTURE, CAMERAS, local=CAMERAS)
    for device, n in CAMERAS.items():
        image = np.zeros((240, 384, 3), np.uint8)
        clip = LocalClip(_folder(CAPTURE, device), CAPTURE, device, image, 30)
        for i in range(65):
            image[:] = (62, 58, 52)
            for x in range(0, 385, 32):
                cv2.line(image, (x, 0), (x, 240), (79, 75, 69), 1)
            for y in range(0, 241, 32):
                cv2.line(image, (0, y), (384, y), (79, 75, 69), 1)
            offset = min(100, abs(((i - n - 9 + 15) % 30) - 15)*8)
            for sign, color in ((-1, (165, 220, 254)), (1, (210, 201, 126))):
                cv2.circle(image, (192+sign*(27+offset), 120), 27, color, -1, cv2.LINE_AA)
            image[:16, :20] = i*3
            ns = 5_000_000_000 + round(i * 1e9 / 30) + (i % 3)*2_000_000
            clip.write(Frame(device, 30+i, ns/1e9, ns/1e9, "local", image,
                             {"timeSource": "host_receive", "host_ns": ns}))
        finish_clip(clip, store)
    return w


def wait(ready):
    limit = time.monotonic()+12
    while not ready() and time.monotonic() < limit:
        QApplication.processEvents()
        time.sleep(.008)
    assert ready()
    QApplication.processEvents()


def snapshot(widget, name):
    if path := os.getenv("MOTIONLAB_TIMING_QA"):
        QApplication.processEvents()
        assert widget.grab().save(str(Path(path)/f"{name}.png"))


class Host(QWidget):
    def __init__(self, workspace):
        super().__init__()
        self.workspace = workspace
        self.chosen = None

    def run_task(self, work, done, cancel):
        done(work(lambda message: None))

    def choose_name(self, name):
        self.chosen = ProjectWorkspace(name)

    def go(self, page):
        pass

    def message(self, text):
        self.status = text


def test_exact_original_pts_forward_backward_and_modified_file(isolated):
    workspace = clips()
    originals = load_capture(workspace, analysis_time.capture_record(workspace.project_dir))
    reader = OriginalFrames()
    try:
        for track in originals:
            assert np.ptp(np.diff(track.pts)) > 1.
            for n in (1, 2, 64, 10, 9, 65, 40, 41, 42, 40):
                frame = reader.read(track, n)
                assert abs(frame.pixelColor(4, 4).red() - (n-1)*3) < 5
        with pytest.raises(ValueError, match="范围"):
            reader.read(track, 0)
        reader.close()
        track.first_tick += 1
        with pytest.raises(ValueError, match="时间表"):
            reader.read(track, 6)
        with track.source.open("ab") as out:
            out.write(b"changed")
        with pytest.raises(ValueError, match="原片已改变"):
            reader.read(track, 6)
    finally:
        reader.close()


def test_guided_calibration_and_holdout_publish_separate_trial(isolated):
    app = QApplication.instance() or QApplication([])
    if os.getenv("MOTIONLAB_TIMING_QA"):
        from PySide6.QtGui import QFontDatabase
        if os.name == "nt":
            for font in ("msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "segoeuib.ttf"):
                QFontDatabase.addApplicationFont(str(Path(os.environ["WINDIR"]) / "Fonts" / font))
        lab_ui.style(app)
    workspace = clips()
    host = Host(workspace)
    host.resize(728, 500)
    host.show()
    panel = TimingPanel(host, workspace, analysis_time.capture_record(workspace.project_dir))
    surface = present_inline(host, panel)
    p = panel.picker
    try:
        wait(lambda: not panel.timer.isActive())
        assert panel.stack.currentWidget() is p and p.role == "fit", panel.issue.text()
        assert not panel.sensor_ok and not p.sensor.isVisible()
        sources = {t.source: t.source.read_bytes() for t in panel.tracks}
        wait(lambda: p.displayed == (0, 1))
        p.timeline.setValue(49)
        p.timeline.setValue(12)
        assert not p.mark.isEnabled()
        wait(lambda: p.displayed == (0, 12))
        p.back.click()
        wait(lambda: p.displayed == (0, 11))
        snapshot(panel, "01-reference")
        p.mark.click()
        wait(lambda: p.displayed == (1, 11))
        assert p.left.isVisible() and not p.reference.image.isNull()
        p.forward.click()
        wait(lambda: p.displayed == (1, 12))
        snapshot(panel, "02-pair")
        p.mark.click()
        wait(lambda: p.role == "held" and p.displayed == (0, 33))
        assert panel.fit.toPlainText() == "11  12"
        p.timeline.setValue(11)
        wait(lambda: p.displayed == (0, 11))
        p.mark.click()
        assert "重复" in panel.issue.text()
        p.timeline.setValue(41)
        wait(lambda: p.displayed == (0, 41))
        snapshot(panel, "03-holdout")
        p.mark.click()
        wait(lambda: p.displayed == (1, 41))
        p.timeline.setValue(42)
        wait(lambda: p.displayed == (1, 42))
        p.mark.click()
        assert panel.stack.currentWidget() is panel.overview, panel.issue.text()
        assert panel.start.isEnabled(), panel.outcome.text()
        assert "11  12" in panel.fit.toPlainText() and "41  42" in panel.held.toPlainText()
        snapshot(panel, "04-result")
        assert surface.verticalScrollBar().maximum() == surface.horizontalScrollBar().maximum() == 0
        assert panel.brief.horizontalScrollBar().maximum() == 0
        assert "调整后" in panel.brief.toPlainText() and "共同事件复核通过" in panel.recap.text()
        panel.show_details.click()
        app.processEvents()
        assert panel.stack.currentWidget() is panel.details
        assert "复核偏差" in panel.report.toPlainText() and "时间来源" in panel.report.toPlainText()
        assert panel.report.horizontalScrollBar().maximum() == 0
        snapshot(panel, "06-details")
        panel.close_details.click()
        assert panel.stack.currentWidget() is panel.overview
        panel.modify.click()
        assert panel.stack.currentWidget() is panel.editor
        snapshot(panel, "05-manual")
        panel.held.setPlainText("41，55")
        panel.run.click()
        assert not panel.start.isEnabled() and "一帧" in panel.outcome.text()
        panel.modify.click()
        panel.held.setPlainText("41，42")
        panel.run.click()
        panel.start.click()
        wait(lambda: host.chosen is not None)
        assert host.status == "已打开同步试次。"
        saved = analysis_time.verify_timeline(host.chosen.project_dir)
        assert saved["method"] == "event_offset"
        assert [r["role"] for r in saved["alignment"]["events"]] == ["fit", "held"]
        assert all(file.read_bytes() == data for file, data in sources.items())
        assert len(analysis_time.revisions(workspace.project_dir, analysis_time.capture_record(workspace.project_dir))) == 1
    finally:
        host.close()
        app.processEvents()


def test_return_closes_one_inline_page_and_releases_preview(isolated):
    app = QApplication.instance() or QApplication([])
    host = Host(clips())
    host.resize(610, 440)
    host.show()
    panel = AlignmentDialog(host, host.workspace)
    surface = present_inline(host, panel)
    try:
        wait(lambda: panel.picker.displayed == (0, 1))
        panel.picker.play.click()
        wait(lambda: panel.picker.timeline.value() > 2)
        panel.picker.play.click()
        assert not panel.picker.clock.isActive()
        panel.picker.manual.click()
        assert panel.stack.currentWidget() is panel.editor
        assert surface.verticalScrollBar().maximum() == surface.horizontalScrollBar().maximum() == 0
        panel.exit.click()
        assert not surface.isVisible() and host.isVisible()
    finally:
        host.close()
        app.processEvents()


def test_sensor_shortcut_and_previous_revision_are_distinct(take, videos, tmp_path):
    import json
    from test_capture_store import digest, export

    app = QApplication.instance() or QApplication([])
    w, store = take
    for device in CAMERAS:
        folder = tmp_path / device
        manifest = export(folder, device, videos[device])
        times = [6_000_000_000 + round(i*1e9/60) for i in range(10)]
        rows = []
        for i, stamp in enumerate(times):
            rows.append(dict(kind="sensor", frame=i, sensor_ns=stamp))
            rows.append(dict(kind="sample", pts_us=round(i*1e6/60), encoder_us=stamp//1000))
        (folder/"frames.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
        (folder/"meta.json").write_text(json.dumps(dict(
            capture=CAPTURE, device=device, frames=10, timeSource="sensor_realtime",
            firstNs=times[0], lastNs=times[-1])))
        for item in manifest:
            raw = (folder/item["name"]).read_bytes()
            item.update(size=len(raw), sha256=digest(raw))
        (folder/"manifest.json").write_text(json.dumps(dict(files=manifest, capture=CAPTURE, device=device)))
        for j, event in enumerate(("start", "stop")):
            store.event(CAPTURE, device, host_ns=5_000_000_000 + j*200_000_000, kind=event,
                        segment="first", clock=dict(offset=1_000_000_000, uncertainty=500000))
        store.import_files(CAPTURE, device, folder)
    host = Host(w)
    host.resize(700, 502)
    host.show()
    record = analysis_time.capture_record(w.project_dir)
    panel = TimingPanel(host, w, record)
    present_inline(host, panel)
    try:
        wait(lambda: not panel.timer.isActive())
        assert panel.sensor_ok and panel.stack.currentWidget() is panel.overview, panel.issue.text()
        assert panel.start.isEnabled() and panel.use_sensor
        assert "无需手动选帧" in panel.brief.toPlainText()
        assert "时钟不确定度" in panel.report.toPlainText()
        assert panel.check_light.isVisible()
        panel.check_light.click()
        wait(lambda: not panel.timer.isActive())
        assert panel.start.isEnabled() and panel.use_sensor
        assert "未找到足够的共同明暗标记" in panel.issue.text()
        panel._new()
        assert panel.picker.sensor.isVisible()
        panel.picker.manual.click()
        panel.fit.setPlainText("2 2")
        panel.held.setPlainText("7 7")
        panel.run.click()
        panel.save.click()
        wait(lambda: not panel.timer.isActive())
        panel._restore(1)
        assert panel.revision in analysis_time.revisions(w.project_dir, record)
        assert panel.start.isEnabled() and panel.previous.currentIndex() == 1
        panel._new()
        panel.picker.sensor.click()
        assert panel.start.isEnabled() and not panel.save.isVisible()
        panel.start.click()
        assert analysis_time.verify_timeline(host.chosen.project_dir)["method"] == "mapped_sensor"
        assert len(analysis_time.revisions(w.project_dir, record)) == 1
    finally:
        host.close()
        app.processEvents()


def test_automatic_suggestion_does_not_label_manual_edits_as_confirmed(isolated, monkeypatch):
    from pose2sim_pipeline_gui import timing_estimator
    from pose2sim_pipeline_gui.realtime_alignment import compare

    app = QApplication.instance() or QApplication([])
    w = clips()
    host = Host(w)
    host.resize(610, 440)
    host.show()
    record = analysis_time.capture_record(w.project_dir)
    evidence = compare(load_capture(w, record), [[11, 12]], [[41, 42]], source="自动识别 · 明暗变化")
    evidence["time_evidence"] = dict(channels=["明暗变化"], held_count=1)
    monkeypatch.setattr(timing_estimator, "recommend", lambda *args: (False, evidence, ""))
    panel = TimingPanel(host, w, record)
    present_inline(host, panel)
    try:
        wait(lambda: not panel.timer.isActive())
        assert panel.stack.currentWidget() is panel.overview
        assert panel._show_report()["time_evidence"] == evidence["time_evidence"]
        panel.modify.click()
        panel.held.setPlainText("42 43")
        panel.run.click()
        revised = panel._show_report()
        assert "time_evidence" not in revised and revised["source"] == "人工修订"
        panel._new()
        assert panel.picker.sensor.isVisible()
        panel.picker.sensor.click()
        assert panel._show_report()["time_evidence"] == evidence["time_evidence"]
        assert "41  42" == panel.held.toPlainText()
    finally:
        panel.reject()
        host.close()
        app.processEvents()


def test_report_long_camera_names_and_user_text_remain_plain(isolated):
    from pose2sim_pipeline_gui.realtime_alignment import compare
    from pose2sim_pipeline_gui.timing_report import ReportView, report_html

    app = QApplication.instance() or QApplication([])
    w = clips()
    rows = load_capture(w, analysis_time.capture_record(w.project_dir))
    report = compare(rows, [[11, 12]], [[41, 42]], source="<b>共同事件</b>")
    report["cameras"][0]["name"] = "测试相机" * 35
    view = ReportView("时间核对")
    view.resize(530, 320)
    view.show()
    try:
        view.show_report(report_html(report))
        app.processEvents()
        assert "<b>共同事件</b>" in view.toPlainText()
        assert view.horizontalScrollBar().maximum() == 0
        assert view.verticalScrollBar().maximum() > 0
    finally:
        view.close()
