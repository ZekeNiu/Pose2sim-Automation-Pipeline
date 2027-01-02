"""MotionLab Windows entry point. Run with pythonw -m pose2sim_pipeline_gui.desktop."""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from datetime import datetime
import sys
import traceback

from PySide6.QtCore import QEvent, Qt, QUrl, QTimer, QSize, QSettings
from PySide6.QtGui import QDesktopServices, QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QInputDialog,
    QListWidget,
    QAbstractItemView,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QTextBrowser,
    QStackedWidget,
    QVBoxLayout,
)
from .lab_ui import (
    Task,
    box,
    btn,
    check,
    col,
    combo,
    confirm,
    edit,
    icon,
    label,
    line,
    note,
    scroll,
    style,
    tabs,
)
from .lab_forms import Setup, numbers
from .lab_metrics import paired_model
from .analysis_run import recover_analysis, run_analysis
from .lab_projects import (
    videos,
)
from .lab_layout import LayoutPage
from .lab_trial_view import TrialFlow, Page
from .lab_video_page import VideoPage
from .lab_capture import CapturePage
from . import trial_group as group
from .trial_recordings import view_names, view_name
from .lab_results import Results, ForceControls, ForceInputs
from .lab_studio import Studio
from .paths import WORKSPACE_ROOT, CODE_ROOT, PROJECTS_DIR as PROJECTS_DIR, SPORTS3D_PYTHON, ensure_workspace
from .workspace import ProjectWorkspace, list_projects
from .config_adapter import load_config, settings_from_config
from .acceleration import HOME, enable_cuda
from .runner import PipelineRunner
from .models import PipelineSettings
from .environment import update_pose2sim, repair_caliscope_gui
from .caliscope_bridge import launch_caliscope_for_project


def ordered_inputs(parent, paths, plan=()):
    dialog = QDialog(parent)
    dialog.setWindowTitle("确认机位顺序")
    dialog.resize(620, 390)
    layout = QVBoxLayout(dialog)
    if plan and len(plan) != len(paths):
        raise ValueError(f"已计划 {len(plan)} 个机位，当前选择了 {len(paths)} 份资料。请为每个机位选择一份。")
    layout.addWidget(note("拖动文件，按拍摄机位的顺序排列。"))
    positions = QListWidget()
    positions.setFocusPolicy(Qt.NoFocus)
    positions.setSelectionMode(QAbstractItemView.NoSelection)
    positions.addItems([view_name(plan, i + 1) for i in range(len(paths))])
    positions.setFixedWidth(172)
    items = QListWidget()
    items.setDragDropMode(QAbstractItemView.InternalMove)
    items.addItems(paths)
    positions.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    items.verticalScrollBar().valueChanged.connect(positions.verticalScrollBar().setValue)
    positions.verticalScrollBar().valueChanged.connect(items.verticalScrollBar().setValue)
    layout.addWidget(box(positions, (items, 1)))
    layout.addWidget(box(None, btn("取消", dialog.reject), btn("按此顺序导入", dialog.accept, "folder", True)))
    return [Path(items.item(i).text()) for i in range(items.count())] if dialog.exec() else []


def text_dialog(parent, title, text):
    tab = QDialog(parent)
    tab.resize(780, 540)
    tab.setWindowTitle(title)
    field = QPlainTextEdit()
    field.setReadOnly(True)
    field.setPlainText(text)
    layout = QVBoxLayout(tab)
    layout.addWidget(field)
    layout.addWidget(box(None, btn("关闭", tab.accept)))
    tab.exec()


class LabWindow(TrialFlow, QMainWindow):
    titles = ["环境", "项目", "机位", "视频", "校准", "分析", "结果"]
    headings = ["环境管理", "项目", "机位布置", "视频", "相机校准", "动作分析", "分析结果"]

    def __init__(self):
        super().__init__()
        from .analysis_flow import SyncBridge
        self.sync_bridge = SyncBridge(self)
        self.project_panel = None
        self.capture_record = None
        ensure_workspace()
        self.setWindowTitle("MotionLab")
        self.setWindowIcon(icon("mark", size=32))
        self.resize(1400, 900)
        self.setMinimumSize(1060, 705)
        self.workspace = None
        self.trial = None
        self.calibration_hint = ""
        self.batch = False
        self.confirmed_calibration = None
        self.recordings_ready = False
        self.layout_dirty = False
        self.new_layout = False
        self.can_move = False
        self.has_recordings = self.report_available = False
        self.current_project = ""
        self.busy = False
        self.task = None
        self.callback = None
        self.cancel_fn = None
        self.gpu_status = "待检查"
        self.monitor = None
        self.quick_active = False
        self.prefs = QSettings(str(WORKSPACE_ROOT / ".lab/settings.ini"), QSettings.IniFormat)
        self.nav = []
        for i, (title, sym) in enumerate(
            zip(self.titles, ("machine", "folder", "layout", "cam", "cal", "pulse", "bars"))
        ):
            n = btn("   " + title, lambda index=i: self.go(index), sym, kind="nav")
            n.setCheckable(True)
            n.setAutoExclusive(True)
            n.setIconSize(QSize(20, 20))
            self.nav.append(n)
            # Preserve the seven original application shortcuts.
            key = (1, 2, 8, 4, 3, 6, 7)[i]
            QShortcut(QKeySequence(f"Ctrl+{key}"), self, activated=lambda i=i: self.go(i))
        QShortcut(QKeySequence("Ctrl+5"), self, activated=lambda: self.section(0))
        logo = label("")
        logo.setPixmap(icon("mark", "#21211f", 30).pixmap(30, 30))
        self.quick_button = btn("实时监控", self.open_quick, "cam", True)
        rail = col(
            box(logo, label("MotionLab", "brand"), None, gap=5),
            12,
            self.quick_button,
            7,
            *self.nav,
            None,
            btn("   使用指南", self.guide, "book", kind="nav"),
            btn("   工作目录", lambda: self.open_path(WORKSPACE_ROOT), "folder", kind="nav"),
            gap=5,
            margins=(16, 19, 14, 20),
            name="rail",
        )
        rail.setFixedWidth(196)
        self.breadcrumb = label("本机工作区", "status")
        self.trials = combo([])
        self.trials.setFixedWidth(205)
        self.trials.currentIndexChanged.connect(self.change_trial)
        self.prev = btn("", lambda: self.advance(-1), "prev", kind="flat")
        self.next = btn("", lambda: self.advance(1), "next", kind="flat")
        self.prev.setToolTip("上一步")
        self.next.setToolTip("下一步")
        self.open_folder = btn("结果目录", self.open_results, "open", kind="flat")
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(2200)
        self.console.setMaximumHeight(150)
        self.console.hide()
        self.status = label("就绪", "muted")
        self.stop_btn = btn("取消任务", self.cancel, "stop", kind="flat")
        self.stop_btn.hide()
        self.save_button = btn("保存设置", self.save_settings, "save", kind="flat")
        bar = box(
            self.prev,
            self.next,
            9,
            self.breadcrumb,
            None,
            self.trials,
            self.save_button,
            self.open_folder,
            margins=(3, 9, 4, 8),
            gap=4,
            name="bar",
        )
        self.title = label("项目", "title")
        self.pages = QStackedWidget()
        self.setup = Setup(self)
        self.analysis = QStackedWidget()
        self.studio = Studio(self)
        self.reports = Results(self)
        self.force = ForceControls(self)
        self.result_views = QStackedWidget()
        self.actions, analysis = tabs(["处理录像", "估算受力"], lambda i: self.section(i * 2))
        self.result_actions, results = tabs(["查看运动", "查看报告"], lambda i: self.section(i * 2 + 1))
        self.sections = [analysis[0], results[0], analysis[1], results[1]]
        self.analysis.addWidget(self.offline_page())
        self.analysis.addWidget(self.force.widget)
        self.result_views.addWidget(self.studio)
        self.placement = LayoutPage()
        self.placement.proceed.connect(self.continue_layout)
        self.placement.changed.connect(self.layout_edited)
        self.video_tabs, self.video_buttons = tabs(["现场采集", "导入录像"], lambda i: self.video_mode(0 if i else 2))
        self.devices_btn = self.video_buttons[0]
        self.to_video = btn("添加录像", self.after_calibration, "next", True)
        self.cal_order = label("", "status")
        self.cal_order.hide()
        self.change_setup = btn("机位有变动", self.changed_setup, kind="flat")
        self.saved_report = btn("打开已存报告", lambda: self.open_report(".html"), "open")
        self.saved_only = col(None, box(None, self.saved_report, None), None)
        self.report_pages = QStackedWidget()
        self.report_pages.addWidget(self.reports)
        self.report_pages.addWidget(self.saved_only)
        self.result_views.addWidget(self.report_pages)
        for page in (
            self.environment_page(),
            self.project_page(),
            self.placement,
            self.video_page(),
            col((self.setup.calibration, 1), line(),
                box((self.setup.summary, 1), self.setup.calibrate_btn, self.to_video)),
            self.analysis,
            self.result_views,
        ):
            self.pages.addWidget(page)
        self.setup.cal_pages.currentChanged.connect(self.update_controls)
        self.edit_top = btn("关键点校对", self.edit_points, "edit", kind="flat")
        self.live_notice = label("", "status")
        self.live_notice.setSizePolicy(self.status.sizePolicy())
        self.live_stop = btn("结束全部录像", self.end_live, "stop", True)
        self.live_bar = box((self.live_notice,1), btn("返回实时监控",self.open_quick,"cam"),self.live_stop)
        self.live_bar.hide()
        self.live_review = btn("实时数据", self.open_live_review, "pulse", kind="flat")
        self.live_review.hide()
        sheet = col(
            box(self.title, self.cal_order, None, self.change_setup,
                self.video_tabs, self.edit_top, self.live_review,self.actions, self.result_actions),
            self.live_bar,
            self.mobile.global_bar,
            (self.pages, 1),
            self.console,
            margins=(28, 21, 28, 21),
            gap=17,
            name="sheet",
        )
        footer = box(
            (self.status, 1),
            self.stop_btn,
            btn("运行日志", self.toggle_log, "bars", kind="flat"),
            margins=(12, 0, 8, 0),
        )
        self.quick_detached = col(None, box(None, btn("收回实时监控", self.open_quick, "cam"), None), None)
        self.quick_area = col(self.quick_detached, gap=0)
        self.workspace_views = QStackedWidget()
        self.workspace_views.setObjectName("workspace")
        self.workspace_views.addWidget(col(bar, (sheet, 1), footer, gap=1, margins=(0, 0, 14, 3)))
        self.workspace_views.addWidget(col(
            box(btn("返回", self.leave_quick, "prev", kind="flat"), None,
                margins=(0, 9, 4, 8)),
            (col(label("实时监控", "title"), (self.quick_area, 1), name="sheet",
                 margins=(22, 18, 22, 18), gap=12), 1),
            gap=1, margins=(0, 0, 14, 14),
        ))
        self.setCentralWidget(box(rail, (self.workspace_views, 1), gap=0, name="shell"))
        name = self.watch_projects()
        if name and name in list_projects():
            try:
                self.choose_name(name)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.prefs.remove("recent")
                self.workspace = None
                self.message(f"上次项目未能载入，请核对配置或选择其他项目。{exc}")
        self.go(Page.PROJECT)
        QTimer.singleShot(30, self.accelerator)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.ActivationChange and self.isActiveWindow() and hasattr(self, "project_timer"):
            self.schedule_sync()

    def accelerator(self):
        self.gpu_status = enable_cuda()
        self.readiness.update_gpu()

    def go(self, i):
        if not 0 <= i < len(self.nav):
            return
        old = self.pages.currentIndex()
        if i != old and self.project_panel is not None and not self.project_panel.close():
            self.nav[old].setChecked(True)
            return
        if self.busy or (i >= Page.LAYOUT and not self.nav[i].isEnabled()):
            self.nav[old].setChecked(True)
            return
        if old == Page.VIDEO and i != old and not self.video.allow_leave():
            self.nav[old].setChecked(True)
            return
        if old == Page.LAYOUT and i != old:
            self.nav[old].setChecked(True)
            if not self.commit_layout(i):
                return
        if self.quick_active:
            self.leave_quick()
        self.pages.setCurrentIndex(i)
        self.nav[i].setChecked(True)
        self.title.setText(self.headings[i])
        self.actions.setVisible(i == Page.ANALYSIS)
        self.result_actions.setVisible(i == Page.RESULTS)
        self.edit_top.setVisible(i == Page.ANALYSIS or (i == Page.RESULTS and bool(self.trial and videos(self.trial))))
        self.video_tabs.setVisible(i == Page.VIDEO)
        self.devices_btn.setEnabled(not self.batch)
        self.mobile.tick()
        self.update_controls()
        if i == Page.CALIBRATION and self.setup.cal_pages.currentIndex() == 2 and self.setup.kineo is not None:
            self.setup.kineo.set_project(self.workspace.project_dir)

    def required(self, w, enabled, hint):
        w.setEnabled(bool(enabled) and not self.busy)
        w.setToolTip("" if enabled else hint)
        w.setCursor(Qt.PointingHandCursor if w.isEnabled() else Qt.ArrowCursor)

    def update_controls(self):
        if not hasattr(self, "pages") or self.pages.count() != len(self.nav):
            return
        i = self.pages.currentIndex()
        selected = bool(self.workspace and self.trial)
        trial = self.trial
        paths = videos(trial) if selected else []
        has_trc = bool(selected and next((trial / "pose-3d").glob("*.trc"), None))
        mot = bool(selected and next((trial / "kinematics").glob("*.mot"), None))
        replayable = has_trc or (mot and any(paired_model(p) for p in (trial / "kinematics").glob("*.mot")))
        has_capture = bool(self.addresses.toPlainText().strip())
        device_option = self.studio.mode.model().item(self.studio.mode.findData("camera"))
        device_option.setEnabled(has_capture)
        device_option.setToolTip("" if has_capture else "请先在视频页添加设备")
        has_project_video = bool(paths or has_capture)
        has_data = bool(has_trc or mot or has_project_video)
        has_live = bool(selected and (trial / "source/realtime").is_dir())
        self.live_review.setVisible(has_live and i in (Page.VIDEO,Page.RESULTS))
        project = self.current_project if selected else ""
        self.breadcrumb.setText(
            (self.breadcrumb.fontMetrics().elidedText(project, Qt.ElideLeft, 290) if selected and i >= Page.LAYOUT else "本机工作区")
            + "    /    " + self.titles[i]
        )
        self.trials.setVisible(selected and self.batch and i >= Page.VIDEO and self.trials.count() > 1)
        self.save_button.setVisible(i in (Page.CALIBRATION, Page.ANALYSIS))
        self.open_folder.setVisible(i in (Page.ANALYSIS, Page.RESULTS))
        self.trials.setEnabled(selected and not self.busy)
        self.change_setup.setVisible(i == Page.CALIBRATION and not self.batch and self.can_move)
        self.title.setToolTip(self.device_order.toolTip() if i == Page.CALIBRATION else "")
        self.report_pages.setCurrentIndex(int(self.report_available and not mot))
        self.breadcrumb.setToolTip(project)
        if selected and i in (Page.LAYOUT, Page.CALIBRATION) and self.trials.count() > 1:
            name = self.trials.currentText()
            brief = self.breadcrumb.fontMetrics().elidedText(name, Qt.ElideRight, 155)
            self.breadcrumb.setText(f"{project[:16]}    /    {brief}    /    {self.titles[i]}")
            self.breadcrumb.setToolTip(f"{project} / {name}")
        for j, b in enumerate(self.nav):
            permitted = j < Page.LAYOUT or (selected and (j < Page.ANALYSIS or has_data or
                         (j == Page.RESULTS and (self.report_available or has_live))))
            self.required(
                b, permitted and not (self.batch and j == Page.LAYOUT),
                "请先选择项目" if not selected else "批处理保留原有机位" if self.batch and j == Page.LAYOUT
                else "请先导入录像、选择设备或打开已有分析",
            )
        self.prev.setEnabled(not self.busy and i > 0)
        self.next.setVisible(i == Page.ENVIRONMENT)
        self.next.setEnabled(not self.busy and i + 1 < len(self.nav) and self.nav[i + 1].isEnabled())
        comparison = bool(selected and (trial / "source/subframe.json").is_file())
        self.required(self.save_button, selected and not self.batch and not comparison,
                      "请在原分析试次调整设置" if comparison else "请先选单个项目")
        self.required(self.setup.cal_choices[2], selected and not self.batch, "请先选择单次项目")
        self.required(self.open_folder, selected, "请先选择项目")
        self.required(self.edit_top, paths and not comparison,
                      "请在原分析试次中校对关键点" if comparison else "请先导入录像")
        self.edit_top.setVisible(not comparison and (i == Page.ANALYSIS or (i == Page.RESULTS and bool(paths))))
        self.required(self.preview_camera, has_capture, "请先添加设备或填写地址")
        for j, valid in enumerate([True, replayable or has_project_video, paths, mot or self.report_available]):
            self.required(
                self.sections[j],
                valid,
                ["", "请先添加视频或设备", "请先导入单人录像", "请先完成逆运动学分析"][j],
            )
        for button, hint in zip(self.sections, (
            "分析多机位录像，或根据已有运动文件生成报告",
            "实时预览设备、查看录像或回放关键点与 OpenSim 运动",
            "根据单人录像和实测体重估算受力",
            "查看运动学、肌肉长度、受力和双侧对照，导出报告",
        )):
            button.setAccessibleDescription(hint)
            if button.isEnabled():
                button.setToolTip(hint)
        if not self.busy:
            for column, stack in enumerate((self.analysis, self.result_views)):
                if not self.sections[2 * stack.currentIndex() + column].isEnabled():
                    index = int(not self.sections[column].isEnabled() and self.sections[2 + column].isEnabled())
                    stack.setCurrentIndex(index)
                    self.sections[2 * index + column].setChecked(True)
        has_config = selected and (self.workspace.project_dir / "Config.toml").is_file()
        ready = selected and (len(paths) >= 2 or mot)
        reason = "请至少导入两路录像，或使用已有运动文件"
        if selected and not self.recordings_ready and not mot:
            ready = False
            reason = "请在视频页核对录像与机位"
        pending_cal = bool(selected and self.recordings_ready and self.needs_calibration())
        required_cal = pending_cal and not mot and not self.workspace.status().has_calibration_source
        timing = bool(selected and self.capture_record and not mot)
        self.compute_btn.setText("核对标定" if required_cal else "开始分析")
        self.full_run.setVisible(bool(selected and not comparison and (mot or has_trc or (trial / "pose").is_dir())))
        self.recompute_help.setVisible(not self.full_run.isHidden())
        multiple = bool(selected and not self.batch and len(paths) > 1)
        may_sync = (multiple and self.recordings_ready and
                    ((trial / "source/analysis_time.json").exists() or
                     not (trial / "source/pose_editor.json").exists()))
        self.time_btn.setVisible(bool(may_sync))
        self.time_btn.setEnabled(bool(may_sync and not self.busy))
        self.video.timing.setVisible(bool(may_sync))
        self.video.timing.setEnabled(bool(may_sync and not self.busy))
        self.video.timing_state.setVisible(multiple)
        if multiple:
            summary = (
                "沿用已匹配帧" if self.setup._associated else
                "已同步，可查看记录" if self.setup._synchronized else
                "开始分析时自动同步" if self.capture_record else
                "沿用硬件同步" if self.setup.skip.isChecked() else
                "识别后手动选择动作" if self.setup.manual.isChecked() else
                "识别后自动同步动作"
            )
            self.video.timing_state.setText(summary)
            self.video.timing_state.setToolTip(summary)
        self.original_btn.setVisible(not comparison and not required_cal and not timing)
        self.to_video.setVisible(not pending_cal)
        self.required(self.to_video, selected and not pending_cal, "请先完成校准")
        self.required(self.original_btn, ready and has_config, reason if not ready else "请先保存设置")
        self.required(self.compute_btn, ready, reason)
        self.required(self.reload_all, len(paths) >= 2, "重新计算至少需要两路原片")
        self.required(self.config_btn, selected and not self.batch and not comparison,
                      "请在原分析试次调整设置" if comparison else "批处理使用原配置")
        self.required(
            self.history_btn, selected and (WORKSPACE_ROOT / ".lab/history" / self.workspace.name).exists(), "暂无历史结果"
        )
        self.required(
            self.setup.history_btn,
            selected and next((self.workspace.project_dir / "calibration").rglob("*.toml"), None),
            "尚无可用校准",
        )
        if selected and self.setup.history_btn.isEnabled():
            self.setup.history_btn.setToolTip(self.calibration_hint)
        self.setup.calibrate_btn.setVisible(self.setup.cal_pages.currentIndex() != 2)
        self.setup.calibrate_btn.setText("核对标定")
        self.required(
            self.setup.calibrate_btn,
            selected and not self.batch and (bool(paths) or any(
                f.is_file() for f in (self.workspace.project_dir / "calibration").rglob("*"))),
            "批处理使用原配置" if self.batch else "请先添加录像或标定资料",
        )

    def edit_points(self):
        from .pose_editor_ui import open_editor

        if not self.busy and self.trial and videos(self.trial):
            if self.capture_record:
                if confirm(self, "先同步各机位录像", "本次拍摄还没有共同时间轴。完成视频同步后，可逐帧校对并保留原片帧号。",
                           "视频同步"):
                    self.align_originals()
                return
            self.studio.pause_playback()
            self.studio.stop_stream()
            open_editor(self)

    def section(self, n):
        index, group = divmod(n, 2)
        stack = (self.analysis, self.result_views)[group]
        if self.busy or not self.sections[n].isEnabled():
            self.sections[2 * stack.currentIndex() + group].setChecked(True)
            return
        self.sections[n].setChecked(True)
        stack.setCurrentIndex(index)
        self.go(Page.ANALYSIS + group)
        if n == 2:
            self.force.read_result()

    def open_quick(self):
        if self.busy or (self.project_panel is not None and not self.project_panel.close()):
            return
        self.open_monitor(embedded=True, quick=True)
        if self.monitor and self.monitor.quick:
            self.quick_active = True
            self.workspace_views.setCurrentIndex(1)
            current = self.nav[self.pages.currentIndex()]
            current.setAutoExclusive(False)
            current.setChecked(False)
            current.setAutoExclusive(True)
            self.monitor.refresh()

    def leave_quick(self):
        if not self.quick_active:
            return
        self.quick_active = False
        if self.monitor.quick and self.monitor.embedded:
            if self.pages.currentIndex() == Page.VIDEO and self.cameras.currentWidget() is self.mobile:
                # Return the same active source to the project without releasing its camera.
                self.monitor.present(True, quick=False)
            else:
                self.monitor.suspend_page()
        self.workspace_views.setCurrentIndex(0)
        self.nav[self.pages.currentIndex()].setChecked(True)

    def open_monitor(self, *, project=False, sources=(), with_data=False, embedded=False, quick=False):
        try:
            if self.mobile.control is None:
                raise ValueError("采集设置未能读取，请检查工作区中的采集记录。")
            if self.monitor is None:
                from .realtime_monitor import Monitor
                self.monitor = Monitor(self)
            self.monitor.enter(project, sources, with_data, embedded=embedded, quick=quick)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            self.alert(str(exc))

    def end_live(self):
        if self.monitor and self.monitor.session.busy:
            if self.monitor.session.armed:
                self.monitor.run(self.monitor.cancel_preparation)
            else:
                self.monitor.run(self.monitor.action)

    def open_live_review(self):
        from .realtime_monitor import open_review
        try:
            open_review(self,self.workspace)
        except (OSError,ValueError,KeyError,ImportError) as exc:
            self.message(exc)

    def preview(self, mode="trc"):
        if mode == "camera":
            self.open_monitor(project=True, sources=self.device_picker.capture_sources())
            return
        path = stamp = coordinate = None
        if mode == "osim":
            path = self.reports.motion.currentData()
            if self.reports.data is not None and len(self.reports.data.frame):
                stamp = float(self.reports.data.frame.time.iloc[self.reports.slider.value()])
                if self.reports.panels.currentIndex() == 1:
                    field = self.reports.spatial_field.currentData()
                    coordinate = ("origin_speed_m_s" if field == "speed" else "origin_displacement_m", False)
                else:
                    coordinate = (self.reports.joint.currentData(), self.reports.measure.currentData() == "speed")
        self.studio.open_mode(mode, path, stamp, coordinate)
        self.section(1)

    def message(self, text):
        text = str(text)
        self.status.setText(text.replace("\n", " ")[:72])
        self.status.setToolTip(text)
        self.console.appendPlainText(text)

    def toggle_log(self):
        self.console.setVisible(self.console.isHidden())

    def alert(self, text):
        self.message(text)
        error = QMessageBox(QMessageBox.Warning, "MotionLab", str(text)[:1800], parent=self)
        error.setTextFormat(Qt.PlainText)
        error.addButton("知道了", QMessageBox.AcceptRole)
        error.exec()

    def open_path(self, path):
        path = Path(path)
        if not path.exists() or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))):
            raise ValueError(f"无法打开 {path}")

    def open_results(self):
        path = self.workspace.output_dir if self.workspace else WORKSPACE_ROOT / "outputs"
        path.mkdir(exist_ok=True, parents=True)
        self.open_path(path)

    def set_busy(self, state):
        self.busy = state
        for w in [
            self.trials,
            self.save_button,
            *self.nav,
            self.prev,
            self.next,
            *self.sections,
            *self.setup.cal_choices,
        ]:
            w.setEnabled(not state)
        for page in [
            self.analysis.widget(0),
            self.force.widget,
            self.reports,
            self.pages.widget(Page.PROJECT),
            self.pages.widget(Page.VIDEO),
            self.pages.widget(Page.ENVIRONMENT),
            self.placement, self.video_tabs, self.to_video, self.change_setup,
        ]:
            page.setEnabled(not state)
        for i in (0, 1):
            self.setup.cal_pages.widget(i).setEnabled(not state)
        self.stop_btn.setVisible(state and self.cancel_fn is not None)
        self.update_controls()
        self.mobile.tick()

    def run_task(self, fn, then=None, finally_=None, cancel=None):
        if self.busy:
            return
        self.cancel_fn = cancel
        self.pending = then
        self.finally_ = finally_
        self.result_value = None
        self.failure = ""
        self.set_busy(True)
        self.message("正在处理…")
        self.task = Task(self, fn)
        self.task.log.connect(self.message)
        self.task.result.connect(self.task_result)
        self.task.error.connect(self.task_error)
        self.task.finished.connect(self.task_done)
        self.task.start()

    def task_result(self, result):
        self.result_value = result

    def task_error(self, text):
        self.failure = text

    def task_done(self):
        self.sync_bridge.close()
        after, finish, error, result = self.pending, self.finally_, self.failure, self.result_value
        self.set_busy(False)
        self.task.deleteLater()
        self.task = self.cancel_fn = self.pending = self.result_value = self.finally_ = None
        try:
            if error:
                self.alert(error)
            elif after:
                after(result)
            else:
                self.message("已完成")
        finally:
            if finish:
                finish()
            self.schedule_sync()

    def cancel(self):
        if self.cancel_fn:
            self.cancel_fn()
            self.sync_bridge.close()

    def closeEvent(self, event):
        if self.project_panel is not None and not self.project_panel.close():
            event.ignore()
            return
        if self.monitor and self.monitor.session.busy:
            self.message("实时采集尚未结束，请先停录或取消准备。")
            self.open_monitor()
            event.ignore()
            return
        if self.busy:
            self.message("请先等待处理完成或取消任务。")
            event.ignore()
            return
        if not self.video.allow_leave():
            event.ignore()
            return
        if self.layout_dirty and not self.commit_layout(Page.PROJECT, closing=True):
            event.ignore()
            return
        ctl = self.mobile.control
        if ctl and ctl.started:
            if not confirm(self, "仍有手机未确认停录", "退出后手机可能继续录像。请先在手机上停止，或重新打开软件连接后核对。", "仍然退出"):
                event.ignore()
                return
        elif ctl and ctl.hotspot.access and getattr(ctl.link, "transfers", {}):
            if not confirm(self, "仍在回传手机原片", "退出会关闭临时采集网络并中断回传。重新建网并扫码后可以续传。", "仍然退出"):
                event.ignore()
                return
        if self.monitor:
            self.monitor.shutdown()
        if ctl:
            ctl.shutdown()
        self.mobile.timer.stop()
        self.studio.shutdown()
        self.force.reader.clear()
        self.reports.muscle_panel.cancel()
        super().closeEvent(event)

    def environment_page(self):
        from .lab_readiness import ReadinessPage

        self.readiness = ReadinessPage(self)
        self.readiness.component_changed.connect(self.component_changed)
        return self.readiness

    def component_changed(self, key, result):
        """Do not keep authorizing analyses with a removed or replaced runtime."""
        if key == "force":
            self.force.checked(result)
        elif key == "kineo" and self.setup.kineo is not None and self.workspace and not self.batch:
            self.setup.kineo.refresh()

    def check(self):
        self.readiness.refresh()

    def get_models(self):
        import threading
        from .live import ensure_live_models

        stop = threading.Event()
        self.run_task(
            lambda log: ensure_live_models(download=True, on_log=log, stop_event=stop),
            lambda result: self.check(),
            cancel=stop.set,
        )

    def cpu_changed(self, enabled):
        HOME.mkdir(exist_ok=True, parents=True)
        if enabled:
            (HOME / "cpu-only").touch()
        else:
            (HOME / "cpu-only").unlink(missing_ok=True)
        self.message("已保存计算偏好。请重启应用。")

    def configure_cuda(self):
        from .acceleration import setup_cuda, DLL_FILE

        if not confirm(
            self,
            "配置 NVIDIA 加速",
            "请先准备姿态模型。选择可信的 CUDA 12 与 cuDNN 9 库目录，例如已安装的 PyTorch 下的 torch/lib。首次需下载约 245 MB 的 ONNX Runtime 扩展，试算成功后才会保存。",
        ):
            return
        initial = DLL_FILE.read_text(encoding="utf-8-sig").strip() if DLL_FILE.is_file() else ""
        folder = QFileDialog.getExistingDirectory(self, "选择 CUDA 和 cuDNN 所在目录", initial)
        if not folder:
            return

        def verified(_):
            self.cpu_only.setChecked(False)
            self.cpu_changed(False)
            self.readiness.update_gpu(verified=True)
            self.message("CUDA 试算通过，请重启应用使用新配置。")

        self.run_task(lambda log: setup_cuda(Path(folder), log), verified)

    def install(self, caliscope):
        from .environment import VERIFIED_POSE2SIM_VERSION

        purpose = "修复 Caliscope" if caliscope else "更新 Pose2Sim"
        compatibility = (
            "将重新安装相机校准界面依赖。"
            if caliscope
            else f"本版已验证 Pose2Sim {VERIFIED_POSE2SIM_VERSION}。更新可能连带改变依赖、标定和分析结果，"
            "请保留原安装包和工作区备份。更新后请重启并用示例复核。"
        )
        if not confirm(
            self, purpose, f"{compatibility}\n\n将修改这个解释器的依赖版本\n{SPORTS3D_PYTHON}\n\n是否继续？"
        ):
            return

        def work(log):
            p = (repair_caliscope_gui if caliscope else update_pose2sim)(SPORTS3D_PYTHON)
            for text in p.stdout:
                log(text.rstrip())
            if p.wait() != 0:
                raise ValueError("更新失败，请查看运行日志。")

        self.run_task(work, lambda _: self.message(f"{purpose}完成，请重启应用。"), finally_=self.check)

    def choose_name(self, name, *, keep_fields=False):
        if not name or self.busy:
            return
        if self.project_panel is not None and not self.project_panel.close():
            return
        incoming = ProjectWorkspace(name)
        if not incoming.project_dir.is_dir():
            raise FileNotFoundError("项目目录不存在。")
        recover_analysis(incoming)
        previous = self.workspace
        if previous and self.current_project != incoming.name:
            self.confirmed_calibration = None
        self.workspace = incoming
        try:
            self.reload_project(keep_fields=keep_fields)
        except Exception:
            self.workspace = previous
            if previous is not None and previous.name != name:
                self.reload_project()
            else:
                self.list.setCurrentRow(-1)
                self.update_controls()
            raise

    def reload_kineo(self):
        """The file uses Pose2Sim's 'convert' protocol, but the user is still reviewing Kineo."""
        self.reload_project()
        self.setup.cal_choices[2].click()
        self.confirmed_calibration = self.calibration_key()
        self.message("相机参数已更改，请重新分析后再使用三维结果。")

    def show_calibration_source(self, status):
        root = self.workspace.project_dir / "calibration"
        current = max(
            (p for p in root.glob("*.toml") if p.is_file()), default=None, key=lambda p: p.stat().st_mtime_ns
        )
        caption = "校准历史"
        self.calibration_hint = "查看或启用历史相机参数"
        if status.calibration_pending:
            self.calibration_hint = "新导入的标定资料尚未计算，旧参数可能已不适用。"
            summary = "标定资料已更新，等待计算"
        elif current is not None:
            from .kineo_bridge import NAME

            if current.name == NAME:
                caption = "当前 Kineo　·　校准历史"
            summary = f"当前参数　{current.name}"
            self.calibration_hint = f"{summary}\n按修改时间选择。点击可查看或启用其他相机参数。"
        else:
            summary = "试次已有校准" if status.has_calibration_toml else "尚未生成校准"
        if group.info(self.workspace).calibration_changed:
            summary = self.calibration_hint = "机位已变动，请重新校准后再进行三维分析。"
        self.setup.history_btn.setText(caption)
        self.setup.summary.setText(summary)
        self.to_video.setToolTip(summary)
        self.setup.summary.setToolTip(self.calibration_hint)

    def reload_project(self, *, keep_fields=False):
        w = self.workspace
        method = self.setup.alignment.currentData() if keep_fields else None
        self.folder = w.name.rpartition("/")[0]
        self.refresh_picker()
        status = w.status()
        self.batch = status.is_batch
        if keep_fields:
            from dataclasses import replace
            self.setup.settings = replace(self.setup.settings, project_name=w.name)
            if self.setup.initial:
                self.setup.initial = replace(self.setup.initial, project_name=w.name)
        else:
            self.setup.load(
                settings_from_config(w.name, load_config(w.project_dir / "Config.toml"))
                if status.has_config
                else PipelineSettings(w.name)
            )
        self.load_members()
        self.show_calibration_source(status)
        self.analysis_status.setText(status.summary_lines()[0])
        self.analysis_status.setToolTip("\n".join(status.summary_lines()))
        if not keep_fields:
            self.addresses.clear()
            self.cam_sync.setChecked(False)
            self.offsets.clear()
            self.record.setChecked(False)
            self.full_run.setChecked(False)
        self.change_trial()
        if method and self.setup.alignment.isEnabled():
            self.setup.alignment.setCurrentIndex(self.setup.alignment.findData(method))
        self.prefs.setValue("recent", w.name)
        self.prefs.sync()
        self.message("")

    def change_trial(self):
        if not self.trials.currentData():
            return
        target = Path(self.trials.currentData())
        self.trial = target
        self.reset_sync()
        files = videos(self.trial)
        self.refresh_analysis_context(files)
        self.show_member()
        self.mobile.set_project()
        self.force.refresh(self.trial)
        self.estimate_force.setChecked(False)
        self.estimate_force.setEnabled(bool(files))
        self.optional_force.refresh(self.trial)
        self.reports.refresh(self.trial)
        self.edit_top.setText("关键点校对")
        self.edit_top.setProperty("has_review", False)
        proof = self.trial / "kinematics/motionlab_quality.json"
        if proof.exists():
            from .analysis_quality import _hashes
            try:
                report = json.loads(proof.read_text(encoding="utf-8"))
                review = report.get("review") or {}
                if review.get("intervals") and report["files"] == _hashes(self.trial):
                    self.edit_top.setProperty("has_review", True)
                    self.edit_top.setText("关键点校对 · 有提示")
            except (AttributeError, OSError, KeyError, TypeError, ValueError):
                pass  # Older reports can still be inspected in the editor.
        self.studio.trial = self.trial
        self.studio.cache.clear()
        self.studio.reload()
        self.update_controls()
        index = self.pages.currentIndex()
        if index >= Page.ANALYSIS and not self.nav[index].isEnabled():
            self.open_video()

    def need(self):
        if not self.workspace:
            raise ValueError("请先选择项目。")
        return self.workspace

    def video_page(self):
        self.video = VideoPage()
        self.video.timing.clicked.connect(self.align_originals)
        self.video.switch.connect(self.switch_member)
        self.video.note_changed.connect(self.update_note)
        self.video.save_requested.connect(self.save_recordings)
        self.video.preview_video.connect(self.preview_video)
        self.video.continue_analysis.connect(self.after_recordings)
        self.addresses = QPlainTextEdit()
        self.addresses.setPlaceholderText("0\n1\n或每行一条 rtsp:// 局域网视频地址")
        self.addresses.setMaximumHeight(125)
        self.cam_sync = check("已核实同步或下方每机位时间偏移")
        self.offsets = edit("", "每台相机一个秒数，逗号分隔")
        # These controls move into the sync dialog on demand. Keep them
        # owned by this window even if the dialog is never opened.
        for control in (self.cam_sync, self.offsets):
            control.setParent(self)
            control.hide()
        self.record = check("在电脑保存视频流和主机收帧时间")
        from .lab_devices import DevicePicker

        self.device_picker = DevicePicker(self, self.addresses)
        self.preview_camera = btn("进入现场采集", lambda: self.preview("camera"), "cam", True)
        self.cameras = QStackedWidget()
        self.cameras.addWidget(self.video)
        self.device_order = label("", "status", True)
        self.cameras.addWidget(
            scroll(
                col(
                    box(btn("返回现场采集", lambda: self.video_mode(2), "prev", kind="flat"), None),
                    note("关闭独立窗口后仍可在主窗口停录。"),
                    self.device_picker,
                    self.device_order,
                    self.addresses,
                    self.record,
                    btn("同步与时间偏移", self.sync_options, kind="flat"),
                    box(
                        self.preview_camera,
                        btn("录制目录", self.open_captures, "folder"),
                        None,
                    ),
                    None,
                    gap=14,
                )
            )
        )
        self.mobile = CapturePage(self)
        self.cameras.addWidget(self.mobile)
        self.video_buttons[1].setChecked(True)
        self.cameras.currentChanged.connect(self.reset_sync)
        self.addresses.textChanged.connect(self.reset_sync)
        self.addresses.textChanged.connect(self.update_controls)
        self.offsets.textChanged.connect(lambda: self.cam_sync.setChecked(False))
        return self.cameras

    def reset_sync(self):
        self.cam_sync.setChecked(False)
        self.offsets.clear()

    def open_captures(self):
        root = self.need().output_dir / "captures"
        root.mkdir(exist_ok=True, parents=True)
        self.open_path(root)

    def preview_options(self, mode, trial, source, save):
        from .live import LiveOptions

        w = self.need()
        paths = tuple(str(p) for p in videos(trial))
        if mode == "camera":
            paths = self.device_picker.capture_sources()
        cal = list((trial / "calibration").glob("*.toml")) or list(
            (w.project_dir / "calibration").glob("*.toml")
        )
        matched = mode in ("camera", "video") and self.cameras.currentIndex() == int(mode == "camera")
        offsets = tuple(numbers(self.offsets.text())) if matched else ()
        synced = matched and self.cam_sync.isChecked()
        if offsets and not synced:
            raise ValueError("使用手动偏移前请在视频页确认同步依据。")
        if (w.status().calibration_pending or group.info(w).calibration_changed) and mode != "trc":
            cal = []
        options = LiveOptions(
            mode=mode,
            sources=paths,
            trc_path=Path(source) if mode == "trc" and source else None,
            calib_path=max(cal, key=lambda p: p.stat().st_mtime_ns) if cal else None,
            offsets_s=offsets,
            synchronized=synced,
            record_dir=w.output_dir / "captures" if mode == "camera" and self.record.isChecked() else None,
            metrics_dir=w.output_dir / "metrics" / trial.name if save else None,
            device="cpu" if self.cpu_only.isChecked() else "auto",
        )
        options.validate()
        return options

    def media(self, kind):
        w = self.need()
        if w.status().is_batch:
            raise ValueError("批处理试次保留原目录结构。请单独导入需要编辑的试次。")
        masks = {
            "videos": "视频 (*.mp4 *.mov *.m4v *.avi *.mkv *.webm *.wmv)",
            "external": "相机参数 (*.toml *.txt *.xcp *.yml *.yaml *.xml *.pkl *.pickle *.calib)",
        }
        files = QFileDialog.getOpenFileNames(
            self,
            "选择同一次动作的录像" if kind == "videos" else "选择全部机位文件",
            "",
            masks.get(kind, "资料 (*.mp4 *.mov *.avi *.mkv *.png *.jpg *.jpeg *.tiff)"),
        )[0]
        if not files:
            return
        if kind == "videos":
            self.video.add_files([Path(p) for p in files])
            return
        paths = ordered_inputs(self, files, () if kind == "external" else view_names(w.project_dir))
        if not paths:
            return
        if kind == "external" and any((w.project_dir / "calibration" / p.name).exists() for p in paths):
            raise ValueError("存在同名校准文件，请先更名或使用新试次。")
        importer = {
            "intrinsics": w.import_intrinsics,
            "extrinsics": w.import_extrinsics,
            "external": w.import_external_calibration,
        }[kind]

        def finish(result):
            self.change_trial()
            self.show_calibration_source(w.status())
            self.message(f"已导入 {len(result)} 份资料，原始文件已保留。")

        self.confirmed_calibration = None
        self.run_task(lambda log: importer(paths), finish)

    def caliscope_open(self):
        w = self.need()

        def work(log):
            w.prepare_caliscope_workspace()
            launch_caliscope_for_project(w.project_dir)

        self.run_task(work, lambda _: self.message("已启动 Caliscope。完成后回到校准页接收结果。"))

    def caliscope_take(self):
        w = self.need()
        if confirm(self, "接收 Caliscope 结果", "将备份原配置并切换为外部校准。"):
            w.import_caliscope_calibration(self.setup.read())
            self.confirmed_calibration = None
            self.reload_project()

    def cal_history(self):
        w = self.need()
        root = w.project_dir / "calibration"
        files = [p for p in root.rglob("*.toml") if p.is_file()]
        if not files:
            raise ValueError("尚未生成校准结果。")
        keys = {
            p.relative_to(root).as_posix(): p
            for p in sorted(files, key=lambda p: p.stat().st_mtime_ns, reverse=True)
        }
        name, ok = QInputDialog.getItem(self, "校准历史", "选择要重新启用的结果", list(keys), 0, False)
        if not ok or not confirm(self, "启用历史校准", "请确认设备和机位仍与校准时一致。当前校准将保留。"):
            return
        from .caliscope_bridge import validate_caliscope_export

        validate_caliscope_export(keys[name], expected_camera_count=len(videos(self.trial)) or None)
        import shutil

        target = root / ("Calib_restored_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".toml")
        s = self.setup.read()
        s.calibration_mode, s.external_calibration_format = "convert", "anipose"
        shutil.copyfile(keys[name], target)
        try:
            w.apply_settings_to_config(s)
        except Exception:
            target.unlink()
            raise
        self.confirmed_calibration = None
        self.reload_project()

    def refresh_analysis_context(self, files):
        from .analysis_time import synchronized, capture_record
        from .pose_editor import is_revision
        self.capture_record = None
        self.analysis_issue = ""
        if files and not self.batch:
            try:
                self.capture_record = capture_record(self.trial)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.analysis_issue = f"请先核对拍摄记录。{exc}"
        self.setup.set_analysis_context(files, reviewed=is_revision(self.trial), batch=self.batch,
                                        synchronized=synchronized(self.trial), needs_timing=bool(self.capture_record))
        if (self.trial / "source/subframe.json").is_file():
            from .subframe import read_summary
            try:
                record = read_summary(self.trial)
                self.setup.alignment.setCurrentIndex(self.setup.alignment.findData(record["strategy"]))
            except (ValueError, OSError, TypeError, KeyError):
                self.analysis_issue = "无法读取对齐记录，请核对原分析。"
        if self.setup.initial is not None:
            self.setup.initial.skip_synchronization = self.setup.skip.isChecked()

    def present_project_panel(self, panel, signal):
        from .inline_panel import present_inline
        if self.project_panel is not None and not self.project_panel.close():
            panel.close()
            panel.deleteLater()
            return
        self.project_panel = panel
        signal.connect(lambda *_: setattr(self, "project_panel", None))
        present_inline(self.pages, panel)

    def align_originals(self, *, review_issue=""):
        from .analysis_flow import TimingPanel, TimingRecordPanel
        if self.busy or not self.recordings_ready or self.batch:
            return
        if (self.trial / "source/analysis_time.json").is_file():
            panel = TimingRecordPanel(self, self.need())
        else:
            panel = TimingPanel(self, self.need(), self.capture_record, review_issue=review_issue)
        self.present_project_panel(panel, panel.finished)

    def offline_page(self):
        self.analysis_status = label("", "status", True)
        self.analysis_status.hide()
        self.analysis_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.full_run = self.reload_all = check("重新计算全部步骤")
        self.recompute_help = self.setup.option_help("重算")
        self.estimate_force = check("同时估算地面反作用力")
        self.optional_force = ForceInputs()
        self.optional_force.fields.hide()
        self.estimate_force.toggled.connect(self.optional_force.fields.setVisible)
        self.original_btn = btn("按原配置运行", lambda: self.analyze(existing=True))
        self.compute_btn = btn("开始分析", self.analyze, "play", True)
        self.config_btn = btn("检查配置", self.diff)
        self.history_btn = btn("历史结果", self.history)
        self.time_btn = btn("视频同步", self.align_originals)
        return col(
            (scroll(col(self.setup.params, line(), self.analysis_status,
                        box(self.full_run, self.recompute_help, 12, self.estimate_force,
                            self.setup.option_help("估力"), None, gap=3),
                        self.optional_force.fields, None, gap=15, margins=(0, 5, 15, 8))), 1),
            line(),
            box(self.config_btn, self.history_btn, self.time_btn, None, self.original_btn, self.compute_btn),
            gap=12,
        )

    def history(self):
        root = WORKSPACE_ROOT / ".lab/history" / self.need().name
        if root.is_dir():
            self.open_path(root)
        else:
            self.message("尚无历史存档。")

    def preview_text(self):
        w = self.need()
        if w.status().is_batch:
            raise ValueError("请使用批处理原配置运行，无需覆盖。")
        s = self.setup.read()
        if (w.project_dir / "Config.toml").exists() and s == self.setup.initial:
            return s, None, "已保留原配置，没有参数改动。"
        preview = w.preview_settings_to_config(s)
        diff = "\n".join(
            difflib.unified_diff(
                preview.existing_text.splitlines(),
                preview.merged_text.splitlines(),
                fromfile="当前配置",
                tofile="待保存配置",
                lineterm="",
            )
        )
        return s, preview, diff or "没有配置差异。"

    def diff(self):
        text_dialog(self, "配置差异", self.preview_text()[2])

    def save_settings(self):
        w = self.need()
        settings, preview, diff = self.preview_text()
        if preview and preview.changed:
            if preview.backup_required:
                text_dialog(self, "核对待保存的修改", diff)
                if not confirm(self, "保存设置", "是否备份原配置并写入这些更改？"):
                    return False
            w.apply_settings_to_config(settings)
            self.setup.initial = settings
            self.analysis_status.setText("\n".join(w.status().summary_lines()))
            self.message("配置已保存。")
        else:
            self.message("没有改动，已保留原配置。")
        self.update_controls()
        return True

    def calibrate(self):
        from .analysis_inputs import candidates, publish_calibration
        from .project_calibration import ProjectCalibrationPanel
        w = self.need()
        if self.busy or self.batch:
            return
        settings = self.setup.read()
        before = self.calibration_key()

        def apply(cameras, meta):
            if w is not self.workspace or before != self.calibration_key():
                raise ValueError("项目或相机参数已更改，请重新打开标定。")
            publish_calibration(w.project_dir, cameras, meta)
            self.confirmed_calibration = self.calibration_key()
            self.show_calibration_source(w.status())
            self.update_controls()
            self.message("标定已保存。")

        panel = ProjectCalibrationPanel(w.project_dir, settings, apply, self, live_candidates=candidates(w.project_dir))
        if settings.calibration_mode == "convert" or not any(
                f.is_file() for f in (w.project_dir / "calibration/extrinsics").rglob("*")):
            panel.buttons[1].click()
        self.present_project_panel(panel, panel.closed)

    def analyze(self, existing=False, calibration_only=False, *, timing_checked=False):
        from .pose_editor import is_revision
        from .analysis_flow import selected_alignment, run_aligned

        w = self.need()
        method = "original" if existing or calibration_only else selected_alignment(self)
        if (w.project_dir / "source/subframe.json").is_file():
            if calibration_only:
                self.message("请在原分析试次核对标定。")
                return
            from .subframe import read_summary
            from .subframe_trial import base_workspace
            unchanged = self.setup.read() == self.setup.initial and not self.estimate_force.isChecked()
            if unchanged and read_summary(w.project_dir)["strategy"] == method:
                self.view_report()
                return
            base = base_workspace(w)
            self.choose_name(base.name, keep_fields=True)
            if self.workspace.name != base.name:
                return
            if unchanged and method == "original" and base.status().has_kinematics:
                self.view_report()
            else:
                self.analyze(existing=existing, timing_checked=True)
            return
        status = w.status()
        reviewed = not calibration_only and is_revision(w.project_dir)
        if not calibration_only and (not reviewed or status.is_batch):
            w.require_unreviewed_analysis()
        if not calibration_only and not status.is_batch and not status.has_kinematics and not reviewed:
            if getattr(self, "analysis_issue", ""):
                raise ValueError(self.analysis_issue)
            if (not status.has_calibration_toml or status.calibration_pending or group.info(w).calibration_changed
                ) and not status.has_calibration_source and len(videos(w.project_dir)) >= 2:
                self.go(Page.CALIBRATION)
                self.calibrate()
                return
            if (not timing_checked and len(videos(w.project_dir)) >= 2
                    and not (w.project_dir / "source/analysis_time.json").exists()):
                from .analysis_flow import before_analysis
                if self.estimate_force.isChecked():
                    self.optional_force.settings()
                before_analysis(self, w, self.capture_record, existing)
                return
        existing = existing or status.is_batch
        if existing and not status.has_config:
            raise ValueError("请先保存此项目的设置。")
        if (
            not calibration_only
            and not status.is_batch
            and not status.has_kinematics
            and len(videos(w.project_dir)) < 2
        ):
            raise ValueError("离线三维分析至少需要两个机位。单机预览请打开「查看运动」。")
        preview = None
        if not existing:
            s, preview, diff = self.preview_text()
            if (
                not calibration_only
                and self.setup.uses_motion_sync() and s.sync_times_seconds
                and len(s.sync_times_seconds) not in (1, len(videos(w.project_dir)))
            ):
                raise ValueError("同步事件时间应填一个通用时间，或每个机位各填一个。")
            if preview and not preview.changed:
                preview = None
            if preview and preview.backup_required:
                text_dialog(self, "核对分析参数", diff)
                if not confirm(self, "分析参数", "本次使用新参数。完成后备份原配置并保存更改，是否继续？"):
                    return
        if reviewed and not status.has_calibration_toml:
            raise ValueError("校对版缺少相机标定，请先在校准页完成标定。")
        skip = self.setup.skip.isChecked()
        full = self.full_run.isChecked()
        previous = status.has_kinematics or status.has_pose or status.has_pose_3d
        if method != "original":
            if self.setup.frame_start.text().strip() or self.setup.frame_end.text().strip():
                raise ValueError("对齐需要完整录像，请清空分析帧范围或选择原帧配对。")
            if status.has_kinematics and not full and not preview and self.setup._synchronized:
                force = self.optional_force.settings() if self.estimate_force.isChecked() else None
                run_aligned(self, w, method, force)
                return
        if reviewed:
            if not confirm(
                self,
                "使用手工校对结果",
                "保留校对点，跳过二维识别。仅在分析完成后更新后续结果。是否继续？",
            ):
                return
        elif not calibration_only and previous:
            if not confirm(
                self,
                "已有计算结果",
                "分析完成后将更新结果并保留历史。取消或中断时，原有结果保持不变。是否继续？",
            ):
                return
        force = force_trial = None
        option = getattr(self, "estimate_force", None)
        if not calibration_only and option is not None and option.isChecked():
            force = self.optional_force.settings()
            force_trial = self.trial
        if not calibration_only and not status.is_batch and not reviewed and (full or preview or not status.has_kinematics):
            from .analysis_options import validate_analysis
            chosen = settings_from_config(w.name, load_config(w.project_dir / "Config.toml")) if existing else s
            chosen.skip_synchronization = skip
            validate_analysis(chosen, cameras=len(videos(w.project_dir)), force=bool(force))
        run = PipelineRunner()
        if hasattr(self, "sync_bridge"):
            self.sync_bridge.attach(run)
        self.console.show()

        def work(log):
            return run_analysis(
                w, run, log, skip=skip, full=full, calibration_only=calibration_only, preview=preview
            )

        def done(committed):
            if not committed:
                self.message("已停止计算，原有结果保持不变。")
                return
            self.console.hide()
            self.reload_project()
            if method != "original":
                run_aligned(self, w, method, force)
                return
            if calibration_only:
                self.confirmed_calibration = self.calibration_key()
            self.message(
                "校准流程结束，请查看重投影和检测质量。" if calibration_only else "分析完成，已更新报告。"
            )
            if force:
                self.trials.setCurrentIndex(self.trials.findData(str(force_trial)))
                if self.trial != force_trial or self.force.camera.findData(force.camera) < 0:
                    self.message("运动学已保存，请在「估算受力」重新选择机位。")
                    return
                self.section(2)
                self.force.fill(force)
                self.force.run(after_motion=True)
            elif not calibration_only:
                self.section(3)
                if self.edit_top.property("has_review"):
                    self.message("分析完成。可在「关键点校对」查看待复核片段。")

        self.run_task(work, done, cancel=run.cancel)

    def view_report(self):
        if self.trial and next((self.trial / "kinematics").glob("*.mot"), None):
            self.section(3)
        else:
            self.open_report(".html")

    def open_report(self, suffix):
        w = self.need()
        root = w.output_dir
        if suffix == ".html" and (root / "index.html").exists() and w.status().is_batch:
            return self.open_path(root / "index.html")
        paths = [
            p for p in root.rglob("*" + suffix) if p.parent.name == "reports" and "forcepose" not in p.parts
        ]
        if not paths:
            raise ValueError("尚未生成报告。请先到「分析 → 处理录像」生成报告。")
        if len(paths) > 1:
            names = {p.relative_to(root).as_posix(): p for p in paths}
            name, ok = QInputDialog.getItem(self, "选择报告", "试次", list(names), 0, False)
            if ok:
                self.open_path(names[name])
        else:
            self.open_path(paths[0])

    def guide(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("MotionLab · 使用指南")
        dialog.resize(925, 680)
        layout = QVBoxLayout(dialog)
        view = QTextBrowser()
        view.setOpenLinks(False)
        view.setStyleSheet("QTextBrowser {padding:14px;border:none;background:white;}")

        def open_topic(n):
            path = CODE_ROOT / "docs" / (topics[n] + ".md")
            if path.is_file():
                view.setMarkdown(path.read_text(encoding="utf-8"))
            else:
                view.setPlainText("项目 → 载入示例 → 分析 → 按原配置运行。")
            view.verticalScrollBar().setValue(0)

        def navigate(url):
            name = Path(url.path()).stem
            if name in topics:
                selector.setCurrentIndex(topics.index(name))
            elif url.scheme() == "https":
                QDesktopServices.openUrl(url)

        topics = [
            "MotionLab使用说明",
            "安装与迁移",
            "手机采集",
            "实时分析",
            "Kineo说明",
            "ForcePose接入说明",
            "标点校对",
            "关节指标",
            "校准集成与维护",
            "实时手机采集",
            "实时空间标定",
            "实时运动数据",
            "页内标定与选点",
            "分析设置与参数核对",
        ]
        selector = combo(list(zip(["入门","安装与迁移","手机采集","实时监控与录像","人体标定","受力",
                                    "标点","关节指标","校准维护","手机远程控制","实时空间标定","实时运动数据",
                                    "标定与选点","分析设置"],topics)))
        selector.setAccessibleName("使用指南目录")
        selector.currentIndexChanged.connect(open_topic)
        view.anchorClicked.connect(navigate)
        layout.addWidget(box(label("使用指南","heading"),(selector,1),btn("关闭", dialog.accept)))
        layout.addWidget(view)
        open_topic(0)
        dialog.exec()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("MotionLab")
    style(app)
    window = LabWindow()

    def handle_error(cls, exc, tb):
        traceback.print_exception(cls, exc, tb)
        window.alert(str(exc) or cls.__name__)

    sys.excepthook = handle_error
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
