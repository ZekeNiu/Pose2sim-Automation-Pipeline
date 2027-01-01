"""Control failures, continuity and interaction. Camera status here is synthetic."""
import os
from pathlib import Path
from queue import SimpleQueue
import time
from uuid import uuid4

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QLabel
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

    def receive(self, d, state, capture="", fps=60, message=""):
        mode = dict(width=1920, height=1080, fps=fps, lens="0", name="后置")
        self.events.put(("status", d, dict(state=state, capture=capture, caps=[mode], config=mode, message=message,
                                          battery=78, free=32000000000, _host=time.perf_counter_ns())))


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
    original = w.workspace
    page.main.click()
    settle(w)
    assert w.workspace.name != original.name and page.isVisible()
    assert page.assignments[1] == net.ids[0]
    assert not page.record
    page.main.click()
    assert ctl.active and ctl.active["id"] != session
    page.secondary.click()
    assert not ctl.active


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
