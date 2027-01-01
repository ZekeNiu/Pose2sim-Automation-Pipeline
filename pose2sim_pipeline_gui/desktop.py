"""MotionLab Windows entry point. Run with pythonw -m pose2sim_pipeline_gui.desktop."""

from __future__ import annotations

import difflib
from pathlib import Path
from datetime import datetime
import sys
import traceback

from PySide6.QtCore import Qt, QUrl, QTimer, QSize, QSettings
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
    help_btn,
    box,
    btn,
    check,
    col,
    combo,
    confirm,
    edit,
    form,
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
    fresh,
    copy_project,
    demo_project,
    trial_dirs,
    videos,
)
from .lab_canvas import CameraView
from .lab_trial_view import populate_projects, retake, review_recordings, show_trial
from .trial_recordings import next_trial
from .lab_results import Results, ForceControls, ForceInputs
from .lab_studio import Studio
from .paths import WORKSPACE_ROOT, CODE_ROOT, PROJECTS_DIR, SPORTS3D_PYTHON, ensure_workspace
from .workspace import ProjectWorkspace, list_projects
from .config_adapter import load_config, settings_from_config
from .acceleration import HOME, enable_cuda
from .runner import PipelineRunner
from .models import PipelineSettings
from .environment import update_pose2sim, repair_caliscope_gui
from .caliscope_bridge import launch_caliscope_for_project


def ordered_inputs(parent, paths):
    dialog = QDialog(parent)
    dialog.setWindowTitle("确认机位顺序")
    dialog.resize(620, 390)
    layout = QVBoxLayout(dialog)
    layout.addWidget(note("从上往下依次对应 cam01、cam02 …　拖动文件调整顺序，所有导入资料需一一对应。"))
    items = QListWidget()
    items.setDragDropMode(QAbstractItemView.InternalMove)
    items.addItems(paths)
    layout.addWidget(items)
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


class LabWindow(QMainWindow):
    titles = ["环境", "项目", "校准", "视频", "参数", "分析", "结果"]
    headings = ["环境管理", "项目", "相机校准", "视频与设备", "分析参数", "动作分析", "分析结果"]

    def __init__(self):
        super().__init__()
        ensure_workspace()
        self.setWindowTitle("MotionLab")
        self.setWindowIcon(icon("mark", size=32))
        self.resize(1400, 900)
        self.setMinimumSize(1060, 705)
        self.workspace = None
        self.trial = None
        self.calibration_hint = ""
        self.batch = False
        self.busy = False
        self.task = None
        self.callback = None
        self.cancel_fn = None
        self.gpu_status = "待检查"
        self.prefs = QSettings(str(WORKSPACE_ROOT / ".lab/settings.ini"), QSettings.IniFormat)
        self.nav = []
        for i, (title, sym) in enumerate(
            zip(self.titles, ("machine", "folder", "cal", "cam", "tune", "pulse", "bars"))
        ):
            n = btn("   " + title, lambda index=i: self.go(index), sym, kind="nav")
            n.setCheckable(True)
            n.setAutoExclusive(True)
            n.setIconSize(QSize(20, 20))
            self.nav.append(n)
            QShortcut(QKeySequence("Ctrl+" + str(i + 1)), self, activated=lambda i=i: self.go(i))
        logo = label("")
        logo.setPixmap(icon("mark", "#21211f", 30).pixmap(30, 30))
        rail = col(
            box(logo, label("MotionLab", "brand"), None, gap=5),
            26,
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
        self.prev = btn("", lambda: self.go(self.pages.currentIndex() - 1), "prev", kind="flat")
        self.next = btn("", lambda: self.go(self.pages.currentIndex() + 1), "next", kind="flat")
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
        self.result_views.addWidget(self.reports)
        for page in (
            self.environment_page(),
            self.project_page(),
            self.setup.calibration,
            self.video_page(),
            self.setup.params,
            self.analysis,
            self.result_views,
        ):
            self.pages.addWidget(page)
        self.edit_top = btn("关键点校对", self.edit_points, "edit", kind="flat")
        sheet = col(
            box(self.title, None, self.edit_top, self.actions, self.result_actions),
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
        self.setCentralWidget(
            box(rail, (col(bar, (sheet, 1), footer, gap=1, margins=(0, 0, 14, 3)), 1), gap=0, name="shell")
        )
        self.refresh_picker()
        name = self.prefs.value("recent", "")
        if name and name in list_projects():
            try:
                self.choose_name(name)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.prefs.remove("recent")
                self.workspace = None
                self.message(f"上次项目未能载入，请核对配置或选择其他项目。{exc}")
        self.go(1)
        QTimer.singleShot(30, self.accelerator)

    def accelerator(self):
        self.gpu_status = enable_cuda()
        self.readiness.update_gpu()

    def go(self, i):
        if not 0 <= i < len(self.nav):
            return
        if self.busy or (i >= 2 and not self.nav[i].isEnabled()):
            self.nav[self.pages.currentIndex()].setChecked(True)
            return
        self.pages.setCurrentIndex(i)
        self.nav[i].setChecked(True)
        self.title.setText(self.headings[i])
        self.actions.setVisible(i == 5)
        self.result_actions.setVisible(i == 6)
        self.edit_top.setVisible(i == 5)
        self.update_controls()
        if i == 2 and self.setup.cal_pages.currentIndex() == 2 and self.setup.kineo is not None:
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
        project = self.workspace.name if selected else ""
        self.breadcrumb.setText(
            (project[:22] + ("…" if len(project) > 22 else "") if selected and i >= 2 else "本机工作区")
            + "    /    "
            + self.titles[i]
        )
        self.breadcrumb.setToolTip(project)
        self.trials.setVisible(i != 0 and selected and self.trials.count() > 1)
        self.save_button.setVisible(i != 0)
        self.open_folder.setVisible(i != 0)
        self.trials.setEnabled(selected and not self.busy)
        for j, b in enumerate(self.nav):
            self.required(
                b,
                j < 2 or (selected and (j < 5 or has_data)),
                "请先选择项目" if not selected else "请先导入录像、选择设备或打开已有分析",
            )
        self.prev.setEnabled(not self.busy and i > 0)
        self.next.setEnabled(not self.busy and i + 1 < len(self.nav) and self.nav[i + 1].isEnabled())
        self.required(self.save_button, selected and not self.batch, "请先选单个项目")
        self.required(self.setup.cal_choices[2], selected and not self.batch, "请先选择单次项目")
        self.required(self.open_folder, selected, "请先选择项目")
        self.required(self.project_play, replayable, "请先生成轨迹或配套的运动文件和模型")
        reports = bool(selected and next(self.workspace.output_dir.rglob("*关节活动度.html"), None))
        self.required(self.project_report, mot or reports, "请先生成运动文件或分析报告")
        for item in [self.edit_top, self.edit_video, self.review_video]:
            self.required(item, paths, "请先导入录像")
        self.required(self.open_video, selected and (paths or self.has_originals), "请先导入录像")
        for item in (self.retake_btn, self.video_retake, self.manage_recordings, self.add_recordings, self.project_review):
            self.required(item, selected and not self.batch, "请单独导入需要编辑的试次" if selected else "请先选择项目")
        self.required(self.preview_camera, has_capture, "请先添加设备或填写地址")
        for j, valid in enumerate([True, replayable or has_project_video, paths, mot]):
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
            for group, stack in enumerate((self.analysis, self.result_views)):
                if not self.sections[2 * stack.currentIndex() + group].isEnabled():
                    index = int(not self.sections[group].isEnabled() and self.sections[2 + group].isEnabled())
                    stack.setCurrentIndex(index)
                    self.sections[2 * index + group].setChecked(True)
        has_config = selected and (self.workspace.project_dir / "Config.toml").is_file()
        ready = selected and (len(paths) >= 2 or mot)
        reason = "请至少导入两路录像，或使用已有运动文件"
        if selected and not self.recordings_ready and not mot:
            ready = False
            reason = "请在视频页核对录像与机位"
        self.required(self.original_btn, ready and has_config, reason if not ready else "请先保存设置")
        self.required(self.compute_btn, ready, reason)
        self.required(self.reload_all, len(paths) >= 2, "重新计算至少需要两路原片")
        self.required(self.config_btn, selected and not self.batch, "批处理使用原配置")
        self.required(
            self.history_btn, selected and (WORKSPACE_ROOT / ".lab/history" / project).exists(), "暂无历史结果"
        )
        self.required(
            self.setup.history_btn,
            selected and next((self.workspace.project_dir / "calibration").rglob("*.toml"), None),
            "尚无可用校准",
        )
        if selected and self.setup.history_btn.isEnabled():
            self.setup.history_btn.setToolTip(self.calibration_hint)
        has_extrinsics = selected and any(
            p.is_file() for p in (self.workspace.project_dir / "calibration" / "extrinsics").glob("*")
        )
        self.required(
            self.setup.calibrate_btn,
            has_extrinsics and not self.batch,
            "批处理使用原配置" if self.batch else "请先导入外参照片或录像",
        )

    def edit_points(self):
        from .pose_editor_ui import open_editor

        if not self.busy and self.trial and videos(self.trial):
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
        self.go(5 + group)
        if n == 2:
            self.force.read_result()

    def preview(self, mode="trc"):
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
            self.pages.widget(1),
            self.pages.widget(3),
            self.pages.widget(0),
        ]:
            page.setEnabled(not state)
        for i in (0, 1):
            self.setup.cal_pages.widget(i).setEnabled(not state)
        self.stop_btn.setVisible(state and self.cancel_fn is not None)
        self.update_controls()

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

    def cancel(self):
        if self.cancel_fn:
            self.cancel_fn()

    def closeEvent(self, event):
        if self.busy:
            self.message("请先等待处理完成或取消任务。")
            event.ignore()
            return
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

    def project_page(self):
        self.list = QListWidget()
        self.list.setStyleSheet(
            "QListWidget{border:0;background:white;padding:0;} QListWidget::item{height:61px;border-radius:7px;padding-left:8px;} QListWidget::item:selected{background:#eeeee9;color:#171714;} QListWidget::item:hover:!selected{background:#f7f7f5;}"
        )
        self.list.itemClicked.connect(lambda item: self.choose_name(item.data(Qt.UserRole)))
        self.list.itemDoubleClicked.connect(lambda item: self.go(2))
        self.project_title = label("打开一个项目", "heading")
        self.description = note("从包含视频的工作区继续，也可先复制官方示例体验。")
        self.thumbs = [CameraView(), CameraView()]
        self.summary = note("")
        self.project_play = btn("回放", self.preview, "play")
        self.project_report = btn("查看报告", self.view_report, "open")
        self.retake_btn = btn("新建补拍", lambda: retake(self))
        self.project_review = btn("核对录像与机位", lambda: review_recordings(self), primary=True)
        self.related = btn("关联试次", None)
        self.project_detail = col(
            box((self.project_title, 1), self.related),
            self.description,
            (box(*self.thumbs), 1),
            self.summary,
            line(),
            box(
                btn("新试次", self.create_trial, "add"),
                self.retake_btn,
                None,
                self.project_play,
                self.project_report,
                self.project_review,
            ),
            gap=15,
        )
        self.placeholder = col(
            None,
            label("选择或新建项目", "title"),
            None,
            gap=14,
        )
        self.project_stack = QStackedWidget()
        self.project_stack.addWidget(self.placeholder)
        self.project_stack.addWidget(self.project_detail)
        return col(
            box(
                label("本机项目", "heading"),
                None,
                btn("载入示例", self.demo),
                btn("导入项目", self.import_project, "folder"),
                btn("新建项目", self.create, "add", True),
            ),
            line(),
            (box((self.list, 1), line(True), (self.project_stack, 3), gap=26), 1),
            gap=18,
        )

    def refresh_picker(self):
        names = sorted(list_projects(), key=lambda n: (PROJECTS_DIR / n).stat().st_mtime, reverse=True)
        self.project_names = names
        self.sheets = populate_projects(self.list, [PROJECTS_DIR / n for n in names])
        if self.workspace and self.workspace.name in names:
            self.list.setCurrentRow(names.index(self.workspace.name))

    def choose_name(self, name):
        if not name or self.busy:
            return
        incoming = ProjectWorkspace(name)
        if not incoming.project_dir.is_dir():
            raise FileNotFoundError("项目目录不存在。")
        recover_analysis(incoming)
        previous = self.workspace
        self.workspace = incoming
        try:
            self.reload_project()
        except Exception:
            self.workspace = previous
            if previous is not None and previous.name != name:
                self.reload_project()
            else:
                self.list.setCurrentRow(-1)
                self.project_stack.setCurrentIndex(0)
            raise

    def reload_kineo(self):
        """The file uses Pose2Sim's 'convert' protocol, but the user is still reviewing Kineo."""
        self.reload_project()
        self.setup.cal_choices[2].click()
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
        self.setup.history_btn.setText(caption)
        self.setup.summary.setText(summary)
        self.setup.summary.setToolTip(self.calibration_hint)

    def reload_project(self):
        w = self.workspace
        self.refresh_picker()
        status = w.status()
        self.batch = status.is_batch
        self.setup.load(
            settings_from_config(w.name, load_config(w.project_dir / "Config.toml"))
            if status.has_config
            else PipelineSettings(w.name)
        )
        self.trials.blockSignals(True)
        self.trials.clear()
        for t in trial_dirs(w.project_dir):
            self.trials.addItem(f"单次测试　·　{len(videos(t))} 机位" if t == w.project_dir else t.name, str(t))
        self.trials.blockSignals(False)
        self.project_stack.setCurrentIndex(1)
        self.project_title.setText(self.project_title.fontMetrics().elidedText(w.name, Qt.ElideMiddle, 330))
        self.project_title.setToolTip(w.name)
        self.description.setText(status.kind + "　 ·　 " + status.recommended_action)
        self.show_calibration_source(status)
        self.analysis_status.setText("\n".join(status.summary_lines()))
        self.addresses.clear()
        self.cam_sync.setChecked(False)
        self.offsets.clear()
        self.record.setChecked(False)
        self.full_run.setChecked(False)
        self.change_trial()
        self.prefs.setValue("recent", w.name)
        self.prefs.sync()
        self.message("已打开　" + w.name)

    def change_trial(self):
        if not self.trials.currentData():
            return
        self.trial = Path(self.trials.currentData())
        self.reset_sync()
        files = videos(self.trial)
        if self.trial == self.workspace.project_dir:
            self.trials.setItemText(self.trials.currentIndex(), f"单次测试　·　{len(files)} 机位")
        relations = show_trial(self)
        count = len(list((self.trial / 'kinematics').glob('*.mot')))
        summary = f"当前试次　{self.trial.name}　　{self.recording_status.text()}　　{count} 份运动文件"
        lines = (self.summary.fontMetrics().elidedText(s, Qt.ElideMiddle, 530) for s in (summary, *relations))
        self.summary.setText("\n".join(lines))
        self.summary.setToolTip(summary + "\n" + self.files.toPlainText())
        if not self.recordings_ready and not self.batch:
            detail = self.recording_status.toolTip() or self.files.toPlainText()
            self.description.setText(self.description.fontMetrics().elidedText(detail.splitlines()[0], Qt.ElideRight, 520))
        self.add_recordings.setText("添加同次录像" if self.has_originals else "导入正式录像")
        self.force.refresh(self.trial)
        self.estimate_force.setChecked(False)
        self.estimate_force.setEnabled(bool(files))
        self.optional_force.refresh(self.trial)
        self.reports.refresh(self.trial)
        self.studio.trial = self.trial
        self.studio.cache.clear()
        self.studio.reload()
        self.update_controls()
        previews = self.recording_previews or [(p.stem, p) for p in files]
        for i in range(2):
            caption = "暂无画面"
            image = None
            if i < len(previews):
                import cv2

                caption, source = previews[i]
                cap = cv2.VideoCapture(str(source))
                try:
                    ok, image = cap.read()
                    if not ok:
                        image = None
                finally:
                    cap.release()
            for w in [self.thumbs[i], self.video_thumbs[i]]:
                w.show_frame(caption, image)
                w.setVisible(i == 0 or len(previews) > 1)

    def need(self):
        if not self.workspace:
            raise ValueError("请先选择项目。")
        return self.workspace

    def create(self):
        name, ok = QInputDialog.getText(self, "新建项目", "项目名称")
        if ok:
            w = fresh(name)
            w.create()
            self.choose_name(w.name)
            self.go(2)

    def create_trial(self):
        w = self.need()
        name, ok = QInputDialog.getText(
            self,
            "新试次",
            "保存为独立项目，保留原始试次",
            text=w.name + "_" + datetime.now().strftime("%m%d_%H%M"),
        )
        if ok:
            reuse = w.status().has_calibration_toml and confirm(
                self, "复用相机参数", "机位、镜头、分辨率和方向均未改变时可继续。选择取消将只复制分析参数。"
            )
            self.choose_name(next_trial(w, name, reuse).name)
            self.go(3 if reuse else 2)

    def import_project(self):
        source = QFileDialog.getExistingDirectory(self, "选择已有项目")
        if not source:
            return
        path = Path(source)
        if path.parent.resolve() == PROJECTS_DIR.resolve():
            self.choose_name(path.name)
        else:
            name, ok = QInputDialog.getText(self, "复制项目", "本地副本名称", text=path.name)
            if ok:
                self.run_task(lambda log: copy_project(name, path), lambda w: self.choose_name(w.name))

    def demo(self):
        if (PROJECTS_DIR / "MotionLab_Demo").exists():
            self.choose_name("MotionLab_Demo")
            return
        self.run_task(lambda log: demo_project(), lambda w: self.choose_name(w.name))

    def video_page(self):
        self.video_thumbs = [CameraView(), CameraView()]
        self.files = QPlainTextEdit()
        self.files.setReadOnly(True)
        self.files.setMaximumHeight(124)
        self.files.setAccessibleName("原片来源与机位核对结果")
        self.recording_status = label("", "heading")
        self.manage_recordings = btn("核对录像与机位", lambda: review_recordings(self))
        self.add_recordings = btn("导入正式录像", lambda: self.media("videos"), "folder", True)
        self.video_retake = btn("新建补拍", lambda: retake(self))
        self.addresses = QPlainTextEdit()
        self.addresses.setPlaceholderText("0\n1\n或每行一条 rtsp:// 局域网视频地址")
        self.addresses.setMaximumHeight(125)
        self.cam_sync = check("已核实同步或下方每机位时间偏移")
        self.offsets = edit("", "每台相机一个秒数，逗号分隔")
        self.record = check("保存各机位录像和接收时间戳")
        from .lab_devices import DevicePicker

        self.device_picker = DevicePicker(self, self.addresses)
        self.preview_camera = btn("进入现场采集", lambda: self.preview("camera"), "cam", True)
        self.edit_video = btn("关键点校对", self.edit_points, "edit")
        self.review_video = btn("按帧重算", lambda: self.preview("video"), "play")
        self.open_video = btn("查看原片", self.open_originals, "open")
        self.cameras = QStackedWidget()
        self.cameras.addWidget(
            col(
                (box(*self.video_thumbs, gap=14), 1),
                box((self.recording_status, 1), self.manage_recordings, self.video_retake),
                self.files,
                box(
                    self.add_recordings,
                    self.review_video,
                    self.edit_video,
                    None,
                    self.open_video,
                ),
                gap=15,
            )
        )
        self.cameras.addWidget(
            scroll(
                col(
                    self.device_picker,
                    self.addresses,
                    self.record,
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
        self.video_tabs, self.video_buttons = tabs(["导入录像", "连接设备"], self.cameras.setCurrentIndex)
        self.cameras.currentChanged.connect(self.reset_sync)
        self.addresses.textChanged.connect(self.reset_sync)
        self.addresses.textChanged.connect(self.update_controls)
        self.offsets.textChanged.connect(lambda: self.cam_sync.setChecked(False))
        return col(
            box(self.video_tabs, None),
            (self.cameras, 1),
            line(),
            box(
                self.cam_sync,
                None,
                help_btn(
                    self,
                    "同步与偏移",
                    "已有同步记录的录像优先自动核对。现场接收时间不能证明同时曝光。核对同一动作在各镜头出现的时间，输入各自偏移秒数，再勾选确认。公共时刻加偏移得到对应机位时刻。",
                ),
            ),
            form(("预览时间偏移 · s", self.offsets)),
            gap=10,
        )

    def open_originals(self):
        source = self.trial / "source/videos"
        self.open_path(source if videos(source.parent) else self.trial / "videos")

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
        if w.status().calibration_pending and mode != "trc":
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
            review_recordings(self, [Path(p) for p in files])
            return
        paths = ordered_inputs(self, files)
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
            self.setup.summary.setText(f"已导入 {len(result)} 份资料")
            self.message("导入成功，原始文件已保留。")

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
        self.reload_project()

    def offline_page(self):
        self.analysis_status = label("", "status", True)
        self.analysis_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.full_run = self.reload_all = check("重新计算全部步骤")
        self.estimate_force = check("同时估算地面反作用力")
        self.optional_force = ForceInputs()
        self.optional_force.fields.hide()
        self.estimate_force.toggled.connect(self.optional_force.fields.setVisible)
        self.original_btn = btn("按原配置运行", lambda: self.analyze(existing=True))
        self.compute_btn = btn("开始分析", self.analyze, "play", True)
        self.config_btn = btn("检查配置", self.diff)
        self.history_btn = btn("历史结果", self.history)
        return scroll(
            col(
                box(
                    label("分析准备", "heading"),
                    help_btn(
                        self,
                        "选择分析方式",
                        "「开始分析」使用当前表单。保存前可核对差异。\n\n「按原配置运行」沿用项目配置。两种方式都会检查已有结果。\n\n分析完成后才替换原结果并保留历史。中断或取消时原结果不变。校对版沿用手工点，只重算后续步骤。",
                    ),
                    None,
                ),
                self.analysis_status,
                line(),
                box(self.full_run, 12, self.estimate_force, None),
                self.optional_force.fields,
                box(self.original_btn, self.config_btn, self.history_btn, None, self.compute_btn),
                None,
                gap=17,
                margins=(0, 4, 12, 5),
            )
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
        self.analyze(calibration_only=True)

    def analyze(self, existing=False, calibration_only=False):
        from .pose_editor import is_revision

        w = self.need()
        status = w.status()
        reviewed = not calibration_only and is_revision(w.project_dir)
        if not calibration_only and (not reviewed or status.is_batch):
            w.require_unreviewed_analysis()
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
                and s.sync_times_seconds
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
        if calibration_only or (not status.has_calibration_toml and self.setup.cal_pages.currentIndex() == 0):
            if not confirm(
                self, "校准确认", "官方窗口可能需要确认角点。Y 接受，N 跳过，C 手动点选，H 表示不可见。"
            ):
                return
        skip = self.setup.skip.isChecked()
        full = self.full_run.isChecked()
        previous = status.has_kinematics or status.has_pose or status.has_pose_3d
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
        run = PipelineRunner()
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
        dialog.resize(860, 680)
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
                controls[topics.index(name)].click()
            elif url.scheme() == "https":
                QDesktopServices.openUrl(url)

        topics = [
            "MotionLab使用说明",
            "安装与迁移",
            "实时分析",
            "Kineo说明",
            "ForcePose接入说明",
            "标点校对",
            "关节指标",
            "校准集成与维护",
        ]
        tabs_, controls = tabs(
            ["入门", "安装", "实时分析", "人体标定", "受力", "标点", "关节指标", "校准维护"], open_topic
        )
        view.anchorClicked.connect(navigate)
        layout.addWidget(box(tabs_, None, btn("关闭", dialog.accept)))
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
