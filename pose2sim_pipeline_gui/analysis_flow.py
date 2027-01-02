"""Desktop handoff for calibration, time alignment and interactive synchronization."""
from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QDialog

from .inline_panel import present_inline
from .realtime_alignment import AlignmentDialog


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


class TimingPanel(AlignmentDialog):
    def __init__(self, host, workspace, record):
        super().__init__(host, workspace, analysis=True, record=record)
        self.host = host

    def prepare(self, selection):
        from .analysis_time import prepare_trial
        from .lab_trial_view import Page
        if self.workspace is not self.host.workspace:
            self.reject()
            return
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
