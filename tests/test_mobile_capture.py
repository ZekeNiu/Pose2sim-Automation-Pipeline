"""Control failures, continuity and interaction. Camera status here is synthetic."""
import os
from pathlib import Path
from queue import SimpleQueue
import time
from uuid import uuid4

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDialog, QLabel, QMenu, QPlainTextEdit
from pose2sim_pipeline_gui import capture_control, capture_store, capture_timing, desktop, lab_capture
from pose2sim_pipeline_gui import trial_recordings as recordings
from test_trial_desktop import dashboard, settle
from test_project_folders import isolated
from test_capture_store import export, videos


class Phones:
    def __init__(self):
        self.commands = []
        self.events = SimpleQueue()
        self.images = {}
        self.error = ""
        self.peers = {str(i)*32: dict(name=f"模拟手机 {i}", os="Android") for i in range(1, 5)}
        self.ids = list(self.peers)

    def open(self):
        pass

    def close(self):
        pass

    def devices(self):
        return self.peers.copy()

    def send(self, d, **cmd):
        self.commands.append((d, cmd))

    def receive(self, d, state, capture="", fps=60, message="", **extra):
        mode = dict(width=1920, height=1080, fps=fps, lens="0", name="后置")
        status = dict(state=state, capture=capture, caps=[mode], config=mode, message=message,
                      battery=78, free=32000000000, _host=time.perf_counter_ns())
        status.update(extra)
        self.events.put(("status", d, status))


def view(w, name):
    dest = os.getenv("MOTIONLAB_QA_SCREEN")
    if dest:
        QApplication.processEvents()
        QApplication.processEvents()
        w.grab().save(str(Path(dest) / (name + ".png")))


@pytest.fixture(scope="module", autouse=True)
def style_for_snapshots():
    if os.getenv("MOTIONLAB_QA_SCREEN"):
        app = QApplication.instance() or QApplication([])
        desktop.style(app)
        yield
        app.setStyleSheet("")
    else:
        yield


def init(w, count=2):
    if os.getenv("MOTIONLAB_QA_SCREEN"):
        w.resize(1060, 705)
    page = w.mobile
    ctl = page.control
    net = ctl.link = Phones()
    for _ in range(count - 2):
        w.placement.plus.click()
    w.placement.continue_button.click()
    w.devices_btn.click()
    assert page.isVisible() and w.cameras.currentIndex() == 2
    assert w.monitor.embedded and w.monitor.assign.isVisible()
    w.monitor.assign.click()
    assert page.organizer.isVisible()
    for d in net.ids:
        net.receive(d, "idle")
    if os.getenv("MOTIONLAB_QA_SCREEN"):
        import cv2
        import numpy as np
        for i, d in enumerate(net.ids):
            im = np.full((360, 640, 3), [219, 215, 208], dtype=np.uint8)
            im[242:] = [156, 174, 185]
            cv2.putText(im, "TEST   0" + str(i+1), (18, 34), 0, .7, (90, 88, 82), 2, cv2.LINE_AA)
            x = 285 + i * 22
            cv2.circle(im, (x, 87), 22, (63, 55, 50), -1, cv2.LINE_AA)
            for dx, dy in ((-70, 183), (70, 116), (0, 205), (-40, 284), (50, 292)):
                cv2.line(im, (x, 203 if dy > 220 else 115), (x+dx, dy), (68, 65, 50), 17, cv2.LINE_AA)
            net.images[d] = (time.monotonic(), cv2.imencode(".jpg", im)[1].tobytes())
    page.tick()
    for index, tile in enumerate(page.tiles):
        tile.picker.setCurrentIndex(index + 1)
    assert page.main.isEnabled(), page.summary.text()
    return page, ctl, net


def launch(w, count=2):
    page, ctl, net = init(w, count)
    page.main.click()
    assert ctl.active, ctl.warning
    session = ctl.active["id"]
    assert not page.main.isEnabled()
    for d in net.ids[:count]:
        net.receive(d, "ready", session)
    page.tick()
    assert page.main.isEnabled() and page.main.text() == "开始全部录像"
    view(w, "ready")
    page.main.click()
    assert ctl.started, ctl.warning
    assert sum(c["type"] == "start" for d, c in net.commands) == count
    return page, ctl, net, session


def test_preview_page_and_recording_are_independent(dashboard):
    w = dashboard
    page, ctl, net, session = launch(w)
    for d in net.ids[:2]:
        net.receive(d, "recording", session)
    page.tick()
    assert "可以做动作" in page.summary.text()
    assert not page.tiles[0].image.pix.isNull() or not os.getenv("MOTIONLAB_QA_SCREEN")
    view(w, "filming")
    page.preview.click()
    page.tick()
    w.go(desktop.Page.CALIBRATION)
    assert page.global_bar.isVisible() and ctl.started and not ctl.preview
    assert not any(msg["type"] == "stop" for d, msg in net.commands)
    w.set_busy(True)
    assert page.stop.isEnabled()
    page.stop.click()
    w.set_busy(False)
    assert sum(msg["type"] == "stop" for d, msg in net.commands) == 2
    for d in net.ids[:2]:
        net.receive(d, "saved", session)
    page.tick()
    assert not ctl.active
    w.go(desktop.Page.VIDEO)
    assert page.organizer.isVisible() and page.main.isVisible()
    original = w.workspace
    page.main.click()
    settle(w)
    assert w.workspace.name != original.name and page.isVisible()
    assert page.organizer.isVisible() and page.main.isVisible()
    assert page.assignments[1] == net.ids[0]
    assert not page.record
    page.main.click()
    assert ctl.active and ctl.active["id"] != session
    page.secondary.click()
    assert not ctl.active


def test_assignments_return_to_embedded_monitor_in_planned_order(dashboard):
    w = dashboard
    page, ctl, net = init(w)
    a, b = net.ids[:2]
    page.assign(1, b)
    page.assign(2, a)
    page.live.click()
    monitor = w.monitor
    assert monitor.embedded and monitor.isVisible() and not page.organizer.isVisible()
    assert monitor.desired == {1: b, 2: a}
    monitor.discover()
    assert [v.device for v in monitor.session.views.values()] == [b, a]
    assert monitor.session.project is w.workspace
    assert not ctl.active
    w.change_trial()
    monitor.assign.click()
    assert page.assignments == {1: b, 2: a}
    assert page.organizer.isVisible() and page.main.isVisible()


def test_four_devices_late_stop_failed_start_and_early_finish(dashboard):
    w = dashboard
    page, ctl, net, key = launch(w, 4)
    a, b, c, d = net.ids
    net.receive(a, "error", key, message="相机不可用")
    for device in (b, c, d):
        net.receive(device, "recording", key)
    page.tick()
    net.receive(b, "saved", key)
    net.events.put(("offline", c, {}))
    page.tick()
    assert "可以做动作" not in page.summary.text()
    assert ctl.active["terminal"] == {a: "error", b: "saved"}
    assert not any(cmd["type"] == "stop" for _, cmd in net.commands)
    view(w, "offline")
    page.main.click()
    net.receive(d, "saved", key)
    page.tick()
    assert ctl.active["stop"]
    assert "停录待确认" in page.summary.text()
    ctl.archive.shutdown(wait=True)
    recovered = capture_control.Coordinator(ctl.store, net)
    page.control = recovered
    assert recovered.started
    net.receive(c, "recording", uuid4().hex)
    page.tick()
    before = len(net.commands)
    net.receive(c, "recording", key)
    page.tick()
    assert len(net.commands) == before + 1 and net.commands[-1][1]["capture"] == key
    net.receive(c, "saved", key)
    page.tick()
    assert not recovered.active
    recovered.archive.shutdown(wait=True)
    record = recovered.store.status(key)
    assert any(r.get("early") for r in record["devices"][b]["events"])
    assert not any(r.get("early") for r in record["devices"][c]["events"])
    assert len(record["plan"]) == 4
    assert "相机不可用" in capture_timing.timing_report(record)


def test_explicit_change_replaces_plan_preserves_chosen_positions(dashboard, monkeypatch):
    w = dashboard
    page, ctl, net = init(w, 4)
    initial = w.placement.value()["cameras"]
    page.assign(1, "")
    page.assign(3, "")
    assert not page.main.isEnabled()
    monkeypatch.setattr(lab_capture, "confirm", lambda *a: True)
    page.secondary.click()
    assert w.placement.value()["cameras"] == [initial[1], initial[3]]
    assert recordings.read_sheet(w.trial).plan == tuple(c["name"] for c in initial[1::2])
    assert page.assignments == {1: net.ids[1], 2: net.ids[3]}
    page.main.click()
    assert ctl.active["cameras"] == {net.ids[1]: 1, net.ids[3]: 2}
    assert not w.placement.plus.isEnabled()
    page.secondary.click()
    assert w.placement.plus.isEnabled()


def test_profile_mismatch_does_not_enable_start(dashboard):
    page, ctl, net = init(dashboard)
    page.main.click()
    for d in net.ids[:2]:
        net.receive(d, "ready", ctl.active["id"], fps=30)
    page.tick()
    assert not page.main.isEnabled() and "不符" in page.tiles[0].status.text()
    page.secondary.click()
    assert not ctl.active


def test_paused_phone_resume_requires_explicit_idle_action(dashboard, monkeypatch):
    page, ctl, net = init(dashboard)
    a, b = net.ids[:2]
    tile = page.tiles[0]
    tile.image.pix = QPixmap(20, 20)
    net.images[a] = net.images[b] = (time.monotonic(), b"")
    net.receive(a, "idle", paused=True)
    page.tick()
    assert a not in net.images and b in net.images and tile.image.pix.isNull()
    assert tile.picker.currentData() == a and page.assignments[1] == a
    assert not page.main.isEnabled() and not page.missing()
    assert "恢复相机" in tile.status.text() and "暂停" in tile.image.caption
    with pytest.raises(ValueError, match="恢复相机"):
        ctl.prepare(dashboard.workspace, {a: 1, b: 2}, page.configs)
    assert not any(cmd["type"] == "resumeCamera" for _, cmd in net.commands)

    class ResumeMenu(QMenu):
        def exec(self, *_):
            action, = [v for v in self.actions() if v.text() == "恢复相机"]
            action.trigger()
    monkeypatch.setattr(lab_capture, "QMenu", ResumeMenu)
    tile.menu()
    assert net.commands[-1] == (a, {"type": "resumeCamera"})
    net.receive(a, "idle", paused=False, cameraOpening=True)
    page.tick()
    assert not page.main.isEnabled() and not ctl.can_resume(a)
    assert "打开" in tile.status.text()
    net.images[a] = (time.monotonic(), b"late preview")
    net.receive(a, "idle")
    page.tick()
    assert a not in net.images and page.main.isEnabled()
    page.main.click()
    session = ctl.active["id"]
    net.receive(a, "ready", session, paused=True)
    net.receive(b, "ready", session)
    page.tick()
    assert not page.main.isEnabled() and "取消准备" in tile.status.text()
    n = len(net.commands)
    ctl.resume_camera(a)
    assert len(net.commands) == n
    page.secondary.click()


def test_required_locks_and_focus_progress_block_start(dashboard):
    page, ctl, net = init(dashboard)
    a, b = net.ids[:2]
    mode = dict(ctl.phone(a).status["caps"][0], lockFocus=True, lockExposure=True)
    net.receive(a, "idle", caps=[mode])
    page.tick()
    assert page.configs[a]["lockFocus"] and page.configs[a]["lockExposure"]
    assert not page.configs[b]["lockFocus"] and not page.configs[b]["lockExposure"]
    assert "锁定对焦" not in page.tiles[0].mode.toolTip()
    page.main.click()
    session = ctl.active["id"]
    net.receive(b, "ready", session)
    for extra, hint in (
        (dict(config=dict(mode, lockFocus=False)), "对焦"),
        (dict(config=dict(mode, lockExposure=1)), "曝光"),
        (dict(config=mode, focusState="seeking"), "正在对焦"),
        (dict(config=dict(mode, focusState="seeking")), "正在对焦"),
        (dict(config=mode, cameraOpening=True), "打开"),
    ):
        net.receive(a, "ready", session, caps=[mode], **extra)
        page.tick()
        assert not page.main.isEnabled() and not ctl.ready(a)
        assert hint in page.tiles[0].status.text()
        with pytest.raises(ValueError, match=hint):
            ctl.start(dashboard.workspace)
    assert not any(c["type"] == "start" for _, c in net.commands)
    net.receive(a, "ready", session, caps=[mode], config=mode, focusState="locked")
    page.tick()
    assert page.main.isEnabled() and ctl.ready(a)
    net.receive(b, "ready", session, focusState="seeking")
    page.tick()
    assert not page.main.isEnabled()
    page.secondary.click()


def test_lock_defaults_respect_capabilities_and_explicit_opt_out(dashboard, monkeypatch):
    page, ctl, net = init(dashboard)
    a = net.ids[0]
    capable = dict(ctl.phone(a).status["caps"][0], lockFocus=True, lockExposure=True)
    fixed = dict(capable, lens="2", lockFocus=False, lockExposure=False)
    net.receive(a, "idle", caps=[capable, fixed])
    page.tick()

    def select(dlg):
        picker = dlg.findChild(QComboBox)
        boxes = [v for v in dlg.findChildren(QCheckBox) if v.text() in ("锁定对焦", "锁定曝光")]
        assert len(boxes) == 2 and all(v.isChecked() for v in boxes)
        picker.setCurrentIndex(1)
        assert all(not v.isChecked() and not v.isEnabled() for v in boxes)
        picker.setCurrentIndex(0)
        assert all(v.isChecked() and v.isEnabled() for v in boxes)
        for v in boxes:
            v.setChecked(False)
        return QDialog.Accepted

    monkeypatch.setattr(QDialog, "exec", select)
    page.settings(a)
    page.remember()
    page.set_project()
    page.tick()
    assert a in page.chosen and not page.configs[a]["lockFocus"] and not page.configs[a]["lockExposure"]


def test_mode_choices_follow_reported_lens_size_and_rate(dashboard, monkeypatch):
    page, ctl, net = init(dashboard)
    a = net.ids[0]
    full = dict(ctl.phone(a).status["caps"][0], fpsMin=60, lockExposure=True, lockFocus=True)
    other = dict(full, width=2560, height=1440, fps=48, fpsMin=15, stabilize=True)
    fixed = dict(full, lens="4", width=1280, height=960, fps=30, fpsMin=30, lockFocus=False)
    net.receive(a, "idle", caps=[full, dict(full, fps=30, fpsMin=30), other, fixed])
    page.tick()

    def select(dlg):
        dlg.setAttribute(Qt.WA_DontShowOnScreen)
        dlg.show()
        QApplication.processEvents()
        lens, size, rate = dlg.findChildren(QComboBox)
        assert [p.accessibleName() for p in (lens, size, rate)] == ["镜头", "分辨率", "帧率"]
        assert lens.count() == 2 and lens.itemText(0) != lens.itemText(1)
        assert size.count() == 2 and size.currentText() == "1920 × 1080"
        assert rate.count() == 2 and rate.currentText() == "60 帧/秒"
        rate.setCurrentIndex(1)
        assert rate.currentText() == "30 帧/秒"
        lens.setCurrentIndex(1)
        assert size.count() == 1 and size.currentText() == "1280 × 960"
        assert rate.count() == 1 and rate.currentText() == "30 帧/秒"
        lens.setCurrentIndex(0)
        assert size.currentText() == "1920 × 1080" and rate.currentText() == "30 帧/秒"
        size.setCurrentIndex(size.findText("2560 × 1440"))
        assert rate.count() == 1 and "15–48" in rate.currentText()
        assert next(c for c in dlg.findChildren(QCheckBox) if c.text() == "视频防抖").isEnabled()
        view(dlg, "mode-variable")
        dlg.accept()
        return QDialog.Accepted

    monkeypatch.setattr(QDialog, "exec", select)
    page.settings(a)
    assert page.configs[a] == capture_control.config(other)
    assert a in page.chosen

    def cancel(dlg):
        lens, size, rate = dlg.findChildren(QComboBox)
        assert size.currentText() == "2560 × 1440" and "15–48" in rate.currentText()
        lens.setCurrentIndex(1)
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", cancel)
    page.settings(a)
    assert page.configs[a] == capture_control.config(other)


def test_recommendation_does_not_force_slow_or_tiny_shared_modes():
    full = dict(width=1920, height=1080, fps=60, lens="0", name="后置")
    low = dict(full, fps=15)
    tiny = dict(full, width=320, height=240)
    hd = dict(full, width=1280, height=720)
    common = [low, tiny]
    selected = capture_control.recommend([dict(caps=common + [full]), dict(caps=common + [hd])])
    assert selected == [full, hd]
    assert capture_control.recommend([dict(caps=[low, full])]) == [full]
    assert capture_control.recommend([dict(caps=[low])]) == [low]
    assert capture_control.recommend([dict(caps=[tiny])]) == [tiny]
    assert capture_control.recommend([dict(caps=[tiny, dict(full, lens="1")])])[0]["lens"] == "1"


def test_recorded_preview_and_range_disclosure_for_old_and_new_phones():
    params = dict(width=1920, height=1080, fps=60, previewWidth=640, previewHeight=480)
    report = lab_capture.parameters(params, detailed=True)
    assert "与录像宽高比不同" in report and "下限未确认" in report
    report = lab_capture.parameters(dict(params, fpsMin=15, previewHeight=360), detailed=True)
    assert "15–60" in report and "实际裁切未核实" in report
    report = lab_capture.parameters(dict(params, fpsMin=60, previewHeight=0, previewWidth=0), detailed=True)
    assert "固定帧率" in report and "没有实时预览" in report
    assert "下限未确认" in lab_capture.parameters(dict(params, fpsMin=True), detailed=True)


def test_optical_snapshot_comes_only_from_the_selected_take(dashboard):
    page, ctl, net = init(dashboard)
    a = net.ids[0]
    page.main.click()
    session = ctl.active["id"]
    actual = dict(page.configs[a], physicalLens="3", focalLength=4.2,
                  optics=dict(cameraId="0", intrinsicSpace="preCorrectionPx",
                              frame=dict(physicalId="3", focalMm=4.2, intrinsicsPx=[1000, 1001, 512, 510, 0])))
    net.receive(a, "ready", session, config=actual)
    page.tick()

    def details():
        page.parameters(a)
        dlg = next(d for d in page.findChildren(QDialog) if d.isVisible() and d.accessibleName() == "录像参数")
        body = dlg.findChild(QPlainTextEdit)
        assert body.isReadOnly() and dlg.height() <= 520
        text = body.toPlainText()
        dlg.close()
        return text

    text = details()
    assert "主点 512 / 510" in text and text.count("4.2 mm") == text.count("物理镜头") == 1
    slot = dict(meta={}, media={}, events=[], message="")
    record = dict(devices={a: slot}, data={}, cameras={a: 1}, created_ns=time.time_ns(),
                  capture=uuid4().hex, plan=["左"])
    page.record = record
    assert "尚未收到参数" in details()
    slot["meta"] = {"config": dict(actual, optics=dict(actual["optics"], frame=dict(focalMm=2.7)))}
    text = details()
    assert "2.7 mm" in text and "4.2 mm" not in text
    assert "2.7 mm" in capture_timing.timing_report(record)
    assert "4.2 mm" in lab_capture.parameters(dict(focalLength=4.2), detailed=True)
    page.record = None
    page.secondary.click()


def test_lock_loss_overrides_ready_for_motion_and_survives_final_snapshot(dashboard):
    page, ctl, net, session = launch(dashboard)
    a, b = net.ids[:2]
    actual = dict(page.configs[a], lockExposure=True, exposureLockLost=True)
    net.receive(a, "recording", session, config=actual)
    net.receive(b, "recording", session)
    page.tick()
    assert "锁定曾中断" in page.summary.text() and "可以做动作" not in page.summary.text()
    assert "曝光锁定曾中断" in lab_capture.parameters(actual)
    assert page.main.isEnabled() and page.main.text() == "结束全部录像"
    page.main.click()
    for d in (a, b):
        net.receive(d, "saved", session)
    page.tick()


def test_lost_start_does_not_block_later_takes(dashboard):
    page, ctl, net, session = launch(dashboard)
    a, b = net.ids[:2]
    dashboard.remove_item(dashboard.current_project, False)
    assert dashboard.workspace is not None and not dashboard.busy
    net.receive(a, "recording", session)
    net.receive(b, "idle")
    page.tick()
    assert "未能确认" in page.tiles[1].status.text()
    page.main.click()
    net.receive(a, "saved", session)
    page.tick()
    assert ctl.needs_confirmation(b) and not ctl.needs_confirmation(a)
    ctl.manual(b, uuid4().hex)
    assert ctl.started
    ctl.manual(b, session)
    page.tick()
    assert not ctl.active and dashboard.video.isEnabled() and page.pending_files()
    assert page.main.text() == "拍下一次"


def test_last_upload_during_background_work_refreshes_afterwards(dashboard, tmp_path, videos):
    w = dashboard
    page, ctl, net, session = launch(w)
    page.main.click()
    for d in net.ids[:2]:
        net.receive(d, "saved", session)
    page.tick()
    ctl.archive.shutdown(wait=True)
    w.set_busy(True)
    for d in net.ids[:2]:
        folder = tmp_path / d
        export(folder, d, videos[d], capture=session)
        ctl.store.import_files(session, d, folder)
        net.events.put(("received", d, session))
    page.tick()
    assert not w.has_recordings and not page.pending_files()
    w.set_busy(False)
    QApplication.processEvents()
    page.tick()
    assert w.has_recordings and w.recordings_ready
    assert page.summary.text() == "已核收 2/2 路" and not ctl.preview
    assert all(tile.image.source and not tile.image.pix.isNull() for tile in page.tiles)
    view(w, "received")


def test_second_phone_updates_recommendation_and_preserves_manual_selection(dashboard):
    page, ctl, net = init(dashboard)
    a, b = net.ids[:2]
    full = ctl.phone(a).status["caps"][0]
    common = dict(full, fps=30)
    ctl.phone(a).status["caps"].append(common)
    ctl.phone(b).status["caps"] = [common]
    page.tick()
    assert page.configs[a]["fps"] == page.configs[b]["fps"] == 30
    page.chosen.add(a)
    page.configs[a] = capture_control.config(full)
    page.tick()
    assert page.configs[a]["fps"] == 60


def test_two_complete_actions_and_reopen_in_reverse_order(dashboard, tmp_path, videos):
    import shutil
    import subprocess

    w = dashboard
    page, ctl, net, capture = launch(w)
    sessions = {}
    for i in range(2):
        if i:
            page.main.click()
            settle(w)
            assert page.isVisible() and not page.record
            assert page.organizer.isVisible() and page.main.isVisible()
            page.main.click()
            capture = ctl.active["id"]
            for d in net.ids[:2]:
                net.receive(d, "ready", capture)
            page.tick()
            page.main.click()
        assert ctl.started
        for d in net.ids[:2]:
            net.receive(d, "recording", capture)
        page.tick()
        assert "可以做动作" in page.summary.text()
        page.main.click()
        for d in net.ids[:2]:
            net.receive(d, "saved", capture)
        page.tick()
        assert not ctl.active
        sessions[w.workspace.name] = capture
        for d in net.ids[:2]:
            folder = tmp_path / (d + capture)
            data = videos[d]
            if i:
                # A genuine second, distinct test clip, subject to normal duplicate checks.
                path = folder.with_suffix(".mp4")
                subprocess.run([shutil.which("ffmpeg"), "-v", "error", "-f", "lavfi", "-i",
                                f"color=c={'red' if d == net.ids[0] else 'blue'}:s=128x96:r=60",
                                "-frames:v", "10", "-c:v", "libx264", "-bf", "0", str(path)], check=True)
                data = path.read_bytes()
            export(folder, d, data, capture=capture)
            ctl.store.import_files(capture, d, folder)
            net.events.put(("received", d, capture))
        page.tick()
        QApplication.processEvents()
        assert w.recordings_ready
    assert len(set(sessions.values())) == len(sessions) == 2
    ctl.archive.shutdown(wait=True)
    for name, key in reversed(sessions.items()):
        w.choose_name(name)
        w.video_mode(2)
        assert page.record["capture"] == key
        assert page.record["cameras"] == {net.ids[0]: 1, net.ids[1]: 2}
        for slot in page.record["devices"].values():
            assert slot["state"] == "published"
            assert {"start", "recording", "stop", "saved"} <= {e["kind"] for e in slot["events"]}


def test_clock_segments_and_independent_timestamps():
    c = capture_control.Clock()
    t = time.perf_counter_ns()
    for i in range(4):
        start = t + i * 10000000
        c.add(start, start+6000000, start+6010000, start+2010000)
    estimate = c.estimate(t + 40000000)
    assert estimate["offset"] == 5000000 and estimate["rtt"] == 2000000
    slot = dict(meta=dict(firstNs=t+6000000, timeSource="sensor_realtime"),
                media=dict(clock_verified=True), events=[dict(kind="start", clock=estimate, segment="1", host_ns=t)])
    assert capture_timing.estimate(slot, "firstNs") == (t+1000000, 1000000)
    slot["media"]["clock_verified"] = False
    assert capture_timing.estimate(slot, "firstNs") is None
    c.add(t+50000000, t+95000000, t+96000000, t+53000000)
    assert not c.estimate(t+54000000)


def test_estimated_edge_report_needs_comparable_evidence_at_each_end():
    base = time.perf_counter_ns()
    rows = {}
    for index, d in enumerate(("a", "b")):
        offset = 1_000_000_000 * index
        meta = dict(firstNs=base+offset+index*4_000_000, lastNs=base+offset+200_000_000+index*7_000_000,
                    timeSource="sensor_realtime")
        clock = dict(offset=offset, uncertainty=1_500_000)
        events = [dict(kind=k, segment=d, host_ns=base, clock=clock) for k in ("start", "recording", "saved")]
        rows[d] = dict(meta=meta, media=dict(clock_verified=True), events=events, message="")
    data = dict(devices=rows, data={}, cameras=dict(a=1, b=2), created_ns=time.time_ns(),
                capture="demo", plan=["左", "右"])
    report = capture_timing.timing_report(data)
    assert "首帧时差估计  4.00 ms" in report and "末帧时差估计  7.00 ms" in report
    assert "首帧比最早机位晚 4.00 ms" in report and "最高 3.00 ms" in report
    rows["b"]["events"][-1]["segment"] = "reconnected"
    assert "末帧时差  缺少" in capture_timing.timing_report(data)


def test_dialogs_and_disposable_pairing_code(dashboard, monkeypatch):
    pytest.importorskip("segno")
    page, ctl, net = init(dashboard)
    monkeypatch.setattr(lab_capture, "_networks", lambda: [("示例网络", "192.0.2.1")])
    net.loop = True
    net.pair = ""
    net.expiry = time.monotonic() + 120

    def invite(address):
        net.pair = "1" * 32
        return dict(v=1, host=address, port=49382, pin="0"*64, pair=net.pair)

    net.invite = invite
    net.cancel_pairing = lambda: setattr(net, "pair", "")
    inspected = []

    def inspect(dlg):
        dlg.setAttribute(Qt.WA_DontShowOnScreen)
        dlg.show()
        QApplication.processEvents()
        name = dlg.accessibleName()
        if name == "添加手机":
            assert net.pair and any(not label.pixmap().isNull() for label in dlg.findChildren(QLabel))
        inspected.append(name)
        assert dlg.width() < 880
        view(dlg, {"添加手机": "pair-synthetic", "录像参数": "mode", "设备管理": "devices"}[name])
        dlg.reject()
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", inspect)
    lab_capture.pair_dialog(page)
    assert not net.pair
    page.settings(net.ids[0])
    page.devices()
    assert inspected == ["添加手机", "录像参数", "设备管理"]


def test_temporary_invites_are_scoped_and_manual_fallback_excludes_credentials(dashboard, monkeypatch):
    import json
    from PySide6.QtWidgets import QPushButton
    from pose2sim_pipeline_gui.capture_hotspot import Access

    segno = pytest.importorskip("segno")
    page, ctl, net = init(dashboard)
    access = Access("192.168.52.1", "MotionLab-TEST", "example-for-test")
    hotspot = ctl.hotspot
    monkeypatch.setattr(hotspot, "_status", ("ready", access, ""))
    monkeypatch.setattr(lab_capture, "_networks", lambda: [("原网络", "192.168.3.10"), ("虚拟网络", access.host)])
    net.loop, net.pair, net.transfers = True, "", {}
    codes = []
    generate = segno.make

    def make(payload, **options):
        codes.append(json.loads(payload))
        return generate(payload, **options)

    def invite(address):
        net.pair = uuid4().hex
        net.expiry = time.monotonic() + 120
        return dict(v=1, host=address, port=49382, pin="0"*64, pair=net.pair)

    net.invite = invite
    net.cancel_pairing = lambda: setattr(net, "pair", "")
    monkeypatch.setattr(segno, "make", make)

    def inspect(dlg):
        dlg.setAttribute(Qt.WA_DontShowOnScreen)
        dlg.show()
        QApplication.processEvents()
        box = dlg.findChild(QComboBox)
        assert box.count() == 2
        assert codes[-1]["host"] == access.host
        assert codes[-1]["wifi"] == dict(ssid=access.ssid, passphrase=access.passphrase)
        assert not any(access.passphrase in v.text() for v in dlg.findChildren(QLabel))
        view(dlg, "temporary-pair-synthetic")
        old = net.pair
        dlg.findChild(QCheckBox).click()
        assert codes[-1]["host"] == access.host and "wifi" not in codes[-1] and net.pair != old
        assert any(access.passphrase in v.text() for v in dlg.findChildren(QLabel))
        box.setCurrentIndex(0)
        assert not any(access.passphrase in v.text() for v in dlg.findChildren(QLabel))
        assert codes[-1]["host"] == "192.168.3.10" and "wifi" not in codes[-1]
        box.setCurrentIndex(1)
        net.transfers = {"pending": object()}
        monkeypatch.setattr(lab_capture, "confirm", lambda *a: True)
        next(b for b in dlg.findChildren(QPushButton) if b.text() == "关闭网络").click()
        assert hotspot.access == access
        dlg.reject()
        return QDialog.Rejected

    monkeypatch.setattr(QDialog, "exec", inspect)
    lab_capture.pair_dialog(page)
    assert not net.pair and hotspot.access == access
    net.transfers.clear()
    assert lab_capture._stop_hotspot(page, ctl)


def test_no_router_can_open_network_or_recover_after_error(dashboard, monkeypatch):
    from PySide6.QtWidgets import QPushButton
    from pose2sim_pipeline_gui.capture_hotspot import Access

    pytest.importorskip("segno")
    page, ctl, net = init(dashboard)
    monkeypatch.setattr(lab_capture, "_networks", lambda: [])
    net.loop, net.pair, net.expiry = True, "", time.monotonic() + 120
    net.cancel_pairing = lambda: setattr(net, "pair", "")
    access = Access("192.168.52.1", "MotionLab-TEST", "example-for-test")
    attempts = iter([("error", None, "无法建网"), ("ready", access, "")])
    monkeypatch.setattr(ctl.hotspot, "start", lambda: setattr(ctl.hotspot, "_status", next(attempts)))

    def invite(address):
        assert address == access.host
        net.pair = uuid4().hex
        return dict(v=1, host=address, port=49382, pin="0"*64, pair=net.pair)

    def inspect(dlg):
        dlg.setAttribute(Qt.WA_DontShowOnScreen)
        dlg.show()
        create = next(b for b in dlg.findChildren(QPushButton) if b.text() == "创建采集网络")
        assert not net.pair and create.isVisible()
        create.click()
        assert not net.pair and any(v.text() == "无法建网" for v in dlg.findChildren(QLabel))
        create.click()
        assert net.pair and not create.isVisible()
        dlg.reject()
        return QDialog.Rejected

    net.invite = invite
    monkeypatch.setattr(QDialog, "exec", inspect)
    lab_capture.pair_dialog(page)
    assert not net.pair
