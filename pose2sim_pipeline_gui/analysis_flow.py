"""Desktop handoff for calibration, time alignment and interactive synchronization."""
from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QDialog, QVBoxLayout

from .inline_panel import present_inline
from .lab_ui import box, btn, combo, label


class SyncBridge(QObject):
    requested = Signal(object)

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.requested.connect(self.open)
        self.panel = None

    def attach(self, runner):
        def ask(request):
            event, output = threading.Event(), []
            self.requested.emit((runner, request, event, output))
            while not event.wait(0.2):
                if runner.cancelled:
                    return None
            return output[0] if output else None

        runner.sync_request = ask

    @Slot(object)
    def open(self, payload):
        runner, request, event, output = payload
        if runner.cancelled:
            event.set()
            return
        try:
            from .manual_sync import SyncPanel
            panel = self.panel = SyncPanel(self.host.pages, request)

            def finish(status):
                if status == QDialog.Accepted:
                    output.append(panel.result_data)
                self.panel = None
                event.set()

            panel.finished.connect(finish)
            self.host.console.hide()
            present_inline(self.host.pages, panel)
        except Exception as exc:
            self.host.message(f"同步选点未能打开。{exc}")
            self.panel = None
            event.set()

    def close(self):
        if self.panel is not None:
            self.panel.reject()


class TimingPanel(QDialog):
    def __init__(self, host, workspace, record):
        super().__init__(host)
        self.host, self.workspace, self.record = host, workspace, record
        self.choice = combo([])
        self.start = btn("生成对时副本", self.prepare, primary=True)
        self.issue = label("", "status", True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.addWidget(box(label("原片对时" if record else "统一帧率", "heading"),
                             None, btn("返回", self.reject, kind="flat")))
        layout.addStretch()
        self.sources = box(None, label("时间依据"), self.choice, btn("核对共同事件", self.review), None)
        layout.addWidget(self.sources)
        layout.addWidget(box(None, self.issue, None))
        layout.addWidget(box(None, self.start, None))
        layout.addStretch()
        if record:
            self.refresh()
        else:
            self.sources.hide()
            self.start.setText("生成等帧率副本")
            self.issue.setText("按各路播放时间统一帧率，截取共同长度。新试次仍需动作同步。")

    def refresh(self):
        from .analysis_time import revisions
        self.choice.clear()
        for file in revisions(self.workspace.project_dir, self.record):
            self.choice.addItem(f"共同事件　{file.stem[:15]}", file)
        if all(s.get("meta", {}).get("timeSource") == "sensor_realtime"
               for s in self.record["devices"].values() if s["state"] == "published"):
            self.choice.addItem("传感器时间", None)
        ready = self.choice.count() > 0
        if not ready:
            self.choice.addItem("未核对", None)
        self.choice.setEnabled(ready)
        self.start.setEnabled(ready)
        self.issue.setText("另建试次，保留原片。" if ready else "电脑相机记录的是收帧时间，请先核对共同事件。")

    def review(self):
        from .realtime_alignment import AlignmentDialog
        panel = AlignmentDialog(self, self.workspace)
        panel.finished.connect(self.refresh)
        present_inline(self, panel)

    def prepare(self):
        from .analysis_time import prepare_trial
        from .lab_trial_view import Page
        if self.workspace is not self.host.workspace:
            self.reject()
            return
        selection = self.choice.currentData()
        stop = threading.Event()
        self.accept()
        host, workspace = self.host, self.workspace

        def done(w):
            if w:
                host.choose_name(w.name)
                host.go(Page.ANALYSIS)
                host.message("已打开对时副本。")

        def work(log):
            try:
                return prepare_trial(workspace, selection, log, stop.is_set)
            except InterruptedError:
                return None

        host.run_task(work, done, cancel=stop.set)
