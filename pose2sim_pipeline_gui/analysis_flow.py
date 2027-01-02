"""Desktop handoff for calibration, time alignment and interactive synchronization."""
from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QDialog, QVBoxLayout

from .inline_panel import present_inline
from .realtime_alignment import AlignmentDialog


def selected_alignment(host):
    control = getattr(host.setup, "alignment", None)
    if control is not None and control.isEnabled() and not control.isHidden():
        return control.currentData() or "original"
    return "original"


def run_aligned(host, workspace, strategy, force=None):
    """Align only after detection and association, without rerunning the detector."""
    from .runner import PipelineRunner
    from .subframe import NoAdjustment
    from .subframe_trial import run_trial

    run = PipelineRunner()
    host.sync_bridge.attach(run)
    host.console.show()

    def work(log):
        try:
            return run_trial(workspace, run, log, strategy), ""
        except NoAdjustment as exc:
            return workspace, str(exc)
        except InterruptedError:
            return None

    def done(result):
        if not result:
            host.message("已停止对齐，原分析保持不变。")
            return
        target, note = result
        if host.workspace is not workspace:
            return
        host.console.hide()
        if target is not workspace:
            host.choose_name(target.name)
            if not host.workspace or host.workspace.name != target.name:
                return
        if force and host.force.camera.findData(force.camera) >= 0:
            host.section(2)
            host.force.fill(force)
            host.force.run(after_motion=True)
        else:
            host.section(3)
            host.message("请在「估算受力」重新选择机位。" if force else note or "分析完成，已更新报告。")

    host.run_task(work, done, cancel=run.cancel)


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
    def __init__(self, host, workspace, record, *, review_issue=""):
        super().__init__(host, workspace, analysis=True, record=record, review_issue=review_issue)
        self.host = host

    def auto_action(self):
        self._motion(False)

    def manual_action(self):
        self._motion(True)

    def _motion(self, manual):
        from .lab_trial_view import Page
        if self.host.workspace is not self.workspace:
            self.reject()
            return
        self.accept()
        self.host.setup.skip.setChecked(False)
        self.host.setup.manual.setChecked(manual)
        self.host.go(Page.ANALYSIS)
        self.host.message("完成识别后，可逐路选择同步动作。" if manual else "完成识别后将按动作自动同步。")

    def prepare(self, selection):
        from .analysis_time import prepare_trial
        from .lab_trial_view import Page
        if self.workspace is not self.host.workspace:
            self.reject()
            return
        if hasattr(self.host, "allow_trial_switch") and not self.host.allow_trial_switch():
            return
        stop = threading.Event()
        reuse = not self.separate.isChecked()
        self.accept()
        host, workspace = self.host, self.workspace

        def done(w):
            if w:
                host.choose_name(w.name)
                host.go(Page.ANALYSIS)
                host.message("已打开同步试次。" if self.record else "已统一帧率，分析时将按动作同步。")

        def work(log):
            try:
                return prepare_trial(workspace, selection, log, stop.is_set, reuse=reuse)
            except InterruptedError:
                return None

        host.run_task(work, done, cancel=stop.set)


class TimingRecordPanel(QDialog):
    """Show the exact mapping that produced this trial, not a fresh estimate."""

    def __init__(self, host, workspace):
        from .analysis_time import MAP, _json
        from .lab_ui import box, btn, label, line, note
        from .timing_report import ReportView, help_button, report_html

        super().__init__(host)
        self.host, self.workspace = host, workspace
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(8)
        layout.addWidget(box(btn("返回", self.reject, "prev", kind="flat"),
                             label("视频同步", "heading"), help_button(self), None))
        layout.addWidget(line())
        names = {"event_offset": "已按共同事件同步", "mapped_sensor": "已按设备时间同步",
                 "playback": "已按播放时间统一帧率"}
        try:
            data = self.timeline = _json(workspace.project_dir / MAP)
            method = data["method"]
            if method not in names or (method == "event_offset" and not data.get("alignment")):
                raise ValueError
            html = report_html(data.get("alignment"), grid=data, sensor=method == "mapped_sensor", saved=True)
        except (ValueError, OSError, TypeError, KeyError, AttributeError, ArithmeticError, IndexError):
            layout.addWidget(label("无法读取同步记录", "heading"))
            layout.addWidget(note("请从项目列表打开原试次，核对各路原片后重新同步。当前录像和已有结果仍保留。"))
            layout.addStretch()
            return
        layout.addWidget(label(names[method], "heading"))
        layout.addWidget(note("这里仅记录工作视频的选帧。动作同步由分析页的设置决定。" if method == "playback" else
                              "分析将沿用本次同步记录。要重新同步，请打开原试次。"))
        self.report = ReportView("分析时间轴")
        self.report.show_report(html)
        layout.addWidget(self.report, 1)
        self.issue = label("", "status", True)
        layout.addWidget(self.issue)
        layout.addWidget(line())
        layout.addWidget(box(btn("打开原试次", self.open_source), None, btn("前往分析", self.analysis, "next", True)))

    def analysis(self):
        from .lab_trial_view import Page

        if self.workspace is not self.host.workspace:
            self.reject()
            return
        self.accept()
        self.host.go(Page.ANALYSIS)

    def open_source(self):
        from .analysis_time import capture_record
        from .lab_trial_view import Page
        from .workspace import ProjectWorkspace
        from . import paths

        data = self.timeline
        try:
            if self.host.workspace is not self.workspace or not paths.project_dir(data["source"]).is_dir():
                raise ValueError("未找到原试次，请从项目列表核对。")
            source = ProjectWorkspace(data["source"])
            if source.name == self.workspace.name:
                raise ValueError("原试次信息有误，请从项目列表核对。")
            record = capture_record(source.project_dir)
            if data.get("capture") and (not record or record["capture"] != data["capture"]
                                        or record["trial_id"] != data["trial"]):
                raise ValueError("原试次的录像已更换，请核对项目。")
            if not self.host.allow_trial_switch():
                return
            self.accept()
            self.host.choose_name(source.name)
            self.host.go(Page.VIDEO)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            self.issue.setText(str(exc))


def before_analysis(host, workspace, record, existing):
    """Check clocks in a worker. Starting analysis is the trigger for rendering.

    Reuse the exact existing trial when possible. A changed frame range or
    linked force-video choice must be reviewed on the new grid before use.
    """
    from .analysis_time import capture_record, prepare_trial, regular_rate
    from .lab_projects import videos
    from .project_calibration_data import _spec
    from .realtime_alignment import load_capture
    from .timing_estimator import recommend

    cancel = threading.Event()
    force = host.estimate_force.isChecked()
    specified = bool(host.setup.frame_start.text().strip() or host.setup.frame_end.text().strip())
    hardware = not record and host.setup.skip.isChecked()

    def work(log):
        try:
            log("正在核对视频同步…")
            if capture_record(workspace.project_dir) != record:
                raise ValueError("机位或采集记录已改变，请重新打开项目。")
            candidate = None
            if record:
                tracks = load_capture(workspace, record)
                log("正在核对设备时间与共同事件…")
                sensor, candidate, issue = recommend(workspace, record, tracks, cancel.is_set)
                if not sensor and candidate is None:
                    return issue
            else:
                files = videos(workspace.project_dir)
                # The normal analysis validation owns missing/undecodable
                # inputs. Do not create a derived project for bad media.
                try:
                    regular = regular_rate(files)
                    rates = [_spec(file)[1] for file in files]
                except (OSError, ValueError):
                    return workspace
                if max(rates) - min(rates) <= .01 and regular:
                    return workspace
                if hardware:
                    raise ValueError("已选择硬件同步，但机位帧率不同或不稳定。请在「视频同步」核对录像。")
            return prepare_trial(workspace, None, log, cancel.is_set, automatic=candidate)
        except InterruptedError:
            return None

    def done(target):
        if cancel.is_set() or not target or workspace is not host.workspace:
            host.message("已停止视频同步，原片和已保存的结果均保留。")
            return
        if isinstance(target, str):
            host.align_originals(review_issue=target)
            return
        if target is not workspace:
            host.choose_name(target.name, keep_fields=True)
            if not host.workspace or host.workspace.name != target.name:
                return
            if force or specified:
                host.message("已同步。请按新的工作视频核对分析帧范围和估力设置，再开始分析。")
                return
        try:
            host.analyze(existing=existing, timing_checked=True)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            host.alert(str(exc))

    host.run_task(work, done, cancel=cancel.set)
