"""Task-oriented, local-only checks for the desktop environment."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import threading

from PySide6.QtCore import QObject, QSize, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QFileDialog, QGridLayout, QMenu, QPlainTextEdit, QScrollArea, QWidget

from .acceleration import HOME
from .environment import VERIFIED_POSE2SIM_VERSION, check_environment
from . import lab_components as components
from .lab_ui import box, btn, check, col, confirm, help_btn, label, line
from .live_models import ensure_live_models
from .models import EnvironmentStatus
from .paths import CODE_ROOT, WORKSPACE_ROOT


@dataclass(frozen=True)
class Checkpoint:
    key: str
    ready: bool
    text: str


@dataclass(frozen=True)
class Inspection:
    steps: tuple[Checkpoint, ...]
    detail: str
    caliscope: bool
    download: bool


def assess(status: EnvironmentStatus, model_note="", *, download=False, engine_error="") -> Inspection:
    """Legacy customtkinter and optional modules do not block a Qt desktop analysis."""

    def item(key, components, success, remedy):
        missing = [name for name, available in components if not available]
        if not missing:
            return Checkpoint(key, True, success)
        return Checkpoint(key, False, f"缺少 {'、'.join(missing)}。{remedy}")

    engine = f"Pose2Sim {status.pose2sim_version}　·　OpenSim {status.opensim_version}"
    if status.pose2sim_version != VERIFIED_POSE2SIM_VERSION:
        engine += "　·　版本未验证"
    steps = (
        item(
            "engine",
            [
                ("Python", status.python_version),
                ("Pose2Sim", status.pose2sim_version),
                ("OpenSim", status.opensim_version),
                ("TOML", status.toml_version),
                ("可用的姿态引擎", not engine_error),
            ],
            engine,
            "请检查安装目录或重新安装。",
        ),
        item(
            "video",
            [("FFmpeg", status.ffmpeg_path), ("FFprobe", status.ffprobe_path)],
            "可读取、转码和检查视频",
            "请恢复安装目录的 bin 文件夹。",
        ),
        Checkpoint(
            "models",
            not model_note,
            ("待下载平衡档模型，约 146 MB" if download else "模型校验失败，请在详情中核对文件")
            if model_note
            else "人体检测、关键点模型均已校验",
        ),
        item(
            "report",
            [
                ("Plotly", status.plotly_version),
                ("openpyxl", status.openpyxl_version),
                ("pandas", status.pandas_version),
                ("Pillow", status.pillow_version),
            ],
            "可生成 HTML 和 Excel 报告",
            "请恢复桌面版运行环境。",
        ),
    )
    lines = [f"数据目录　{WORKSPACE_ROOT}", ""]
    for text in status.to_chinese_lines():
        # Do not imply that the legacy Tk UI is required by the installed app.
        if text.startswith(
            (
                "加速提示",
                "customtkinter",
                "缺少 customtkinter",
                "- 缺少 customtkinter",
                "环境检查通过",
                "问题:",
                "提醒:",
            )
        ):
            continue
        lines.append(text.replace("安装/修复 Caliscope GUI", "修复 Caliscope"))
    if model_note:
        lines.append(model_note)
    if engine_error:
        lines.append(engine_error)
    return Inspection(steps, "\n".join(lines), status.caliscope_gui_available, download)


def inspect_local() -> Inspection:
    status = check_environment()
    # Exercise imports in the actual worker environment. Do not load an unverified
    # model or initialize video capture during an environment check.
    engine_error = ""
    if status.pose2sim_version and status.python_version:
        try:
            result = subprocess.run(
                [
                    str(status.python_path),
                    "-B",
                    "-c",
                    """
from Pose2Sim.Pose2Sim import Pose2SimPipeline
from rtmlib import BodyWithFeet
import cv2
try:
    import onnxruntime
except (ImportError, OSError):
    import openvino
""",
                ],
                cwd=CODE_ROOT,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=25,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                engine_error = "姿态引擎无法载入。" + (result.stderr.strip()[-600:] or str(result.returncode))
        except (OSError, subprocess.TimeoutExpired) as exc:
            engine_error = f"姿态引擎检查未完成。{exc}"
    try:
        ensure_live_models(download=False)
    except FileNotFoundError as exc:
        return assess(status, str(exc), download=True, engine_error=engine_error)
    except (OSError, ValueError) as exc:
        return assess(status, str(exc), engine_error=engine_error)
    return assess(status, engine_error=engine_error)


class _InspectionJob(QObject):
    finished = Signal(object, str)

    def run(self):
        try:
            result = inspect_local()
        except Exception as exc:
            self.finished.emit(None, str(exc))
        else:
            self.finished.emit(result, "")


def _symbol(state):
    """Draw at native scale without depending on the installed symbol fonts."""
    pic = QPixmap(42, 42)
    pic.setDevicePixelRatio(2)
    pic.fill(Qt.transparent)
    with QPainter(pic) as p:
        p.setRenderHint(QPainter.Antialiasing)
        ink = QColor({"ok": "#383a35", "fix": "#835815", "idle": "#adaea6"}[state])
        p.setPen(QPen(ink, 1.2))
        if state == "ok":
            p.setBrush(ink)
        p.drawEllipse(2, 2, 17, 17)
        if state == "ok":
            p.setPen(QPen(QColor("white"), 1.6, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(6, 11, 9, 14)
            p.drawLine(9, 14, 15, 7)
        elif state == "fix":
            p.setPen(QPen(ink, 1.9, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(10, 6, 10, 11)
            p.drawPoint(10, 15)
        else:
            p.drawLine(8, 11, 13, 11)
    return pic


CORE_HELP = """这四项对应 **平衡模式、身体和足部** 的常规多机位分析。检查不会安装组件或打开相机。

- **动作分析** 检查引擎版本和 OpenSim 是否能加载。若缺少组件，确认从完整的安装目录启动，保留数据目录后重新安装。
- **视频读写** 检查 FFmpeg 与 FFprobe 是否可找到。换机时请使用完整安装包。
- **姿态模型** 会核对两份平衡档模型的大小和 SHA-256。首次点击「准备姿态模型」需要联网。其他模式可能需要另外下载模型。若校验失败，先打开详情找到原文件并移到备份位置，再重新检查和下载。
- **报告导出** 检查生成 HTML 和 Excel 所需的依赖。

已经有运动结果时，即使模型尚未下载，也可以在项目中查看已有轨迹和报告。检查通过后仍要核对每次拍摄的机位、同步和标定。"""


OPTIONAL_HELP = """打开此页会检查基础分析环境并查找可选组件。「重新检查」还会加载已安装的 Kineo、ForcePose，并在当前允许使用显卡且模型齐全时运行 CUDA 试算。检查不会下载文件。

- **CUDA**　需要支持的 NVIDIA 驱动、CUDA 12 与 cuDNN 9。「管理」可以试算或切换仅用 CPU。移除扩展前请切换到 CPU 并重启。
- **Kineo**　已有相机内参时，只需安装基础解算组件。自动估计内参还需 MoGe，模型约 1.31 GB。仅限非商业研究与评估。
- **ForcePose**　检查时会校验并加载官方权重。外部解释器由其原有工具管理。
- **Caliscope**　图形组件与主程序共享运行时，可按需修复。

「移除」只清理动衡的独立虚拟环境或当前用户的 CUDA 扩展。项目、模型权重、外部库和共享解释器均保留。"""


class ReadinessPage(QScrollArea):
    """Run diagnostics independently of the window's analysis and navigation lock."""

    component_changed = Signal(str, object)

    def __init__(self, host):
        super().__init__()
        self.host = host
        self.setWidgetResizable(True)
        self._job = None
        self._images = {state: _symbol(state) for state in ("ok", "fix", "idle")}
        self.icons = {}
        self.labels = {}
        self.summary = label("正在检查基础分析环境", "heading")
        self.total = label("", "status")
        self.retry = btn("重新检查", self.full_check, "back")
        self.retry.setToolTip("检查基础分析和所有已安装的可选组件")
        self.actions = {}
        self._checks = {}
        self._base_details = ""
        self._models_ready = False
        self.prepare = btn("准备姿态模型", host.get_models, "save", True)
        self.prepare.hide()
        self.cuda = btn("配置 CUDA", self.configure_cuda)
        self.cuda.setEnabled(False)
        self.kineo = self._manager("kineo")
        self.force = self._manager("force")
        self.cuda_menu = self._manager("cuda")
        self.update_engine = btn("更新 Pose2Sim", lambda: host.install(False))
        self.repair = btn("修复 Caliscope", lambda: host.install(True))
        if components.SPORTS3D_PYTHON.resolve() != (CODE_ROOT / "runtime/python.exe").resolve():
            for button in (self.update_engine, self.repair):
                button.setEnabled(False)
                button.setToolTip("当前使用外部解释器，请通过原环境更新或修复。")
        self.more = btn("组件详情", self.toggle_details, "bars", kind="flat")
        self._forced_cpu = os.environ.get("MOTIONLAB_CPU") == "1"
        self._initial_cpu = self._forced_cpu or (HOME / "cpu-only").exists()
        self._cuda_verified = False
        host.cpu_only = check("仅用 CPU（重启生效）", self._initial_cpu)
        host.cpu_only.setEnabled(not self._forced_cpu)
        host.cpu_only.clicked.connect(host.cpu_changed)
        host.environment_log = QPlainTextEdit()
        host.environment_log.setReadOnly(True)
        host.environment_log.setMinimumHeight(200)
        host.environment_log.setAccessibleName("组件详情")
        self.details = col(host.environment_log)
        self.details.hide()

        primary = self.table(
            [
                ("engine", "动作分析", self.update_engine),
                ("video", "视频读写", None),
                ("models", "姿态模型", self.prepare),
                ("report", "报告导出", None),
            ]
        )
        optional = self.table(
            [
                ("cuda", "显卡加速", box(self.cuda, self.cuda_menu, gap=6)),
                ("kineo", "Kineo", self.kineo),
                ("force", "ForcePose", self.force),
                ("caliscope", "Caliscope", self.repair),
            ]
        )
        host.cuda_label = self.labels["cuda"]
        host.cpu_only.toggled.connect(self.update_gpu)
        self.setWidget(
            col(
                box(self.summary, help_btn(self, "基础分析需要什么", CORE_HELP), None, self.total, self.retry),
                primary,
                line(),
                box(
                    label("可选组件", "heading"),
                    help_btn(self, "管理可选组件", OPTIONAL_HELP),
                    None,
                    host.cpu_only,
                ),
                optional,
                line(),
                box(self.more, None),
                self.details,
                None,
                gap=12,
                margins=(0, 0, 13, 10),
                name="paper",
            )
        )

    def _manager(self, key):
        button = btn("管理", None)
        button.setAccessibleName("管理 " + components.NAMES[key])
        button.setMinimumWidth(82)
        menu = QMenu(button)
        menu.setToolTipsVisible(True)
        menu.setStyleSheet(
            "QMenu::item:disabled {color:#989890;} QMenu::item:disabled:selected {background:none;}"
        )
        button.setMenu(menu)

        def action(name, text, callback):
            item = menu.addAction(text)
            item.triggered.connect(lambda checked=False: callback())
            self.actions[key + "." + name] = item
            return item

        action("check", "验证推理" if key == "cuda" else "检查环境", lambda: self.check_one(key))
        if key == "force":
            action(
                "install",
                "准备官方模型" if components.external_force() else "安装或修复",
                lambda: self.install_force(local=False),
            )
            action("import", "导入官方模型…", lambda: self.install_force(local=True))
        elif key == "kineo":
            action("install", "安装或修复基础组件", lambda: self.install_kineo(False))
            action("moge", "安装或修复基础组件与 MoGe", lambda: self.install_kineo(True))
        menu.addSeparator()
        action("remove", "移除显卡扩展…" if key == "cuda" else "移除独立环境…", lambda: self.remove(key))
        menu.aboutToShow.connect(self._availability)
        return button

    def table(self, rows):
        panel = QWidget()
        grid = QGridLayout(panel)
        grid.setContentsMargins(1, 0, 0, 0)
        grid.setHorizontalSpacing(15)
        grid.setVerticalSpacing(3)
        grid.setColumnMinimumWidth(1, 126)
        grid.setColumnStretch(2, 1)
        for i, (key, title, action) in enumerate(rows):
            icon = label("")
            icon.setFixedSize(QSize(23, 23))
            icon.setPixmap(self._images["idle"])
            self.icons[key] = icon
            self.labels[key] = label("正在检查…", "status", True)
            grid.addWidget(icon, i, 0)
            grid.addWidget(label(title), i, 1)
            grid.addWidget(self.labels[key], i, 2)
            grid.setRowMinimumHeight(i, 42)
            if action is not None:
                grid.addWidget(action, i, 3, Qt.AlignRight)
        return panel

    def toggle_details(self):
        opening = self.details.isHidden()
        self.details.setVisible(opening)
        self.more.setText("收起详情" if opening else "组件详情")
        if opening:
            QTimer.singleShot(0, self, lambda: self.ensureWidgetVisible(self.details, 0, 5))

    def showEvent(self, event):
        super().showEvent(event)
        self._optional()
        if not self.host.environment_log.toPlainText():
            self.refresh()

    def row(self, key, state, text):
        self.icons[key].setPixmap(self._images[state])
        self.icons[key].setAccessibleName({"ok": "已检测", "fix": "需要处理", "idle": "可选"}[state])
        self.labels[key].setText(text)
        self.labels[key].setStyleSheet("color:#825616" if state == "fix" else "")

    @Slot()
    def update_gpu(self, *, verified=False):
        if verified or not components.installed("cuda"):
            self._checks.pop("cuda", None)
        self._cuda_verified |= verified
        gpu = self.host.gpu_status
        if self._forced_cpu:
            gpu = "启动设置已指定仅用 CPU"
        elif self.host.cpu_only.isChecked():
            gpu = "仅使用 CPU" if self._initial_cpu else "已选择 CPU · 重启后生效"
        elif self._cuda_verified:
            gpu = "CUDA 试算通过 · 重启后生效"
        elif self._initial_cpu:
            gpu = "已选择自动加速 · 重启后检测 CUDA"
        elif gpu.startswith("默认运行时"):
            gpu = "使用 CPU，可选配 NVIDIA"
        result = self._checks.get("cuda")
        if (
            result
            and not self._forced_cpu
            and not self.host.cpu_only.isChecked()
            and not self._cuda_verified
            and not self._initial_cpu
        ):
            self.row("cuda", "ok" if result.ok else "fix", result.message)
        else:
            self.row("cuda", "ok" if "CUDA 已加载" in gpu else "idle", gpu)
        self._availability()

    def refresh(self):
        if self._job is not None:
            return
        self.summary.setText("正在检查基础分析环境")
        self._models_ready = False
        self.retry.setEnabled(False)
        self.prepare.hide()
        self.cuda.setEnabled(False)
        self.total.clear()
        for key in ("engine", "video", "models", "report", "caliscope"):
            self.row(key, "idle", "正在检查…")
        self._job = _InspectionJob()
        self._job.finished.connect(self._display)
        QThreadPool.globalInstance().start(self._job.run)

    @Slot(object, str)
    def _display(self, result, error):
        self._job = None
        self.retry.setEnabled(True)
        self._optional()
        if result is None:
            self.summary.setText("环境检查未完成，请查看组件详情")
            self.host.environment_log.setPlainText(error)
            for key in ("engine", "video", "models", "report", "caliscope"):
                self.row(key, "idle", "检查未完成")
            return
        passed = sum(step.ready for step in result.steps)
        missing = len(result.steps) - passed
        self.total.setText(f"{passed} / {len(result.steps)} 项已就绪")
        self.summary.setText(f"基础分析还需准备 {missing} 项" if missing else "基础分析已就绪")
        self.prepare.setVisible(result.download)
        for step in result.steps:
            self.row(step.key, "ok" if step.ready else "fix", step.text)
            if step.key == "models":
                self._models_ready = step.ready
                self.cuda.setEnabled(step.ready and not self._forced_cpu)
                self.cuda.setToolTip(
                    "请取消 MOTIONLAB_CPU 启动设置并重启"
                    if self._forced_cpu
                    else ""
                    if step.ready
                    else "请先准备姿态模型，以便完成 CUDA 试算"
                )
        self.row(
            "caliscope",
            "ok" if result.caliscope else "idle",
            "可使用外部校准界面" if result.caliscope else "尚未检测到图形界面",
        )
        self._base_details = result.detail
        self._render_details()
        self._availability()
        if self.isVisible() and not self.host.busy:
            self.host.message(self.summary.text())

    def _availability(self):
        def gate(action, enabled, reason):
            item = self.actions[action]
            item.setEnabled(enabled)
            item.setToolTip(item.text() if enabled else reason)

        for key in components.NAMES:
            reason = "请先安装组件"
            available = components.installed(key)
            if key == "cuda":
                if self._forced_cpu or self.host.cpu_only.isChecked():
                    available = False
                    reason = "当前已选择仅用 CPU"
                elif not self._models_ready:
                    available = False
                    reason = "请先准备姿态模型"
            gate(key + ".check", available, reason)
            try:
                components.removal_target(key)
            except (OSError, ValueError, RuntimeError) as error:
                gate(key + ".remove", False, str(error))
            else:
                gate(key + ".remove", True, "")
        for action in ("kineo.install", "kineo.moge"):
            gate(action, bool(shutil.which("git")), "请先安装 Git for Windows 并重启动衡")

    def _optional(self):
        self.update_gpu()
        for key in ("kineo", "force"):
            present = components.installed(key)
            if not present:
                self._checks.pop(key, None)
            result = self._checks.get(key)
            context = ""
            if key == "kineo":
                text = "已找到 Kineo 与 MoGe" if components.has_moge() else "已找到基础解算组件"
                if not present:
                    text = "尚未安装解算组件"
                if not shutil.which("git") and not present:
                    text += " · 安装前需要 Git"
            else:
                text = "已找到推理组件与权重" if components.force.WEIGHTS_PATH.is_file() else "尚缺官方权重"
                if not present:
                    text = "未找到推理组件"
                if components.external_force():
                    context = " · 外部环境"
            self.row(
                key,
                ("ok" if result.ok else "fix") if result else "idle",
                (result.message.removeprefix("ForcePose ") if result else text) + context,
            )

    def _render_details(self):
        details = [
            self._base_details,
            "",
            "可选组件",
            "CUDA　" + str(components.gpu.OVERLAY),
            "Kineo　" + str(components.kineo.PYTHON),
            "MoGe　" + str(components.kineo.MODEL),
            "ForcePose　" + str(components.force.FORCEPOSE_PYTHON),
            "ForcePose 权重　" + str(components.force.WEIGHTS_PATH),
        ]
        for check in self._checks.values():
            details.extend(["", components.NAMES[check.key] + "　" + check.message, check.detail])
        self.host.environment_log.setPlainText("\n".join(details).strip())

    def _record(self, result):
        self._checks[result.key] = result
        self.component_changed.emit(result.key, result.force_status)
        self._optional()
        self._render_details()
        self.host.message(result.message)

    def check_one(self, key):
        stop = threading.Event()
        self.host.run_task(
            lambda log: components.diagnose(key, log, stop),
            self._record,
            cancel=stop.set if key == "kineo" else None,
        )

    def full_check(self):
        if self._job is not None or self.host.busy:
            return
        cpu_only = self._forced_cpu or self.host.cpu_only.isChecked()
        stop = threading.Event()

        def work(log):
            log("正在核对基础分析环境…")
            base = inspect_local()
            models_ready = any(item.key == "models" and item.ready for item in base.steps)
            checks = []
            for key in ("kineo", "force", "cuda"):
                if stop.is_set():
                    raise InterruptedError("已取消组件检查。")
                if key == "cuda" and (cpu_only or not models_ready):
                    continue
                if components.installed(key):
                    checks.append(components.diagnose(key, log, stop))
            if stop.is_set():
                raise InterruptedError("已取消组件检查。")
            return base, checks

        def finish(result):
            base, checks = result
            self._checks.clear()
            self._display(base, "")
            for key in ("force", "kineo"):
                if all(check.key != key for check in checks):
                    self.component_changed.emit(key, None)
            for check in checks:
                self._record(check)
            failed = sum(not check.ok for check in checks)
            text = (
                "，可选组件中有 " + str(failed) + " 项需处理"
                if failed
                else "，已检查 " + str(len(checks)) + " 项独立组件"
                if checks
                else ""
            )
            self.host.message(self.summary.text() + text)

        self.host.run_task(work, finish, cancel=stop.set)

    def configure_cuda(self):
        try:
            components.validate_install("cuda")
        except (ValueError, OSError) as exc:
            self.host.alert(str(exc))
            return
        self.host.configure_cuda()

    def _changed(self, key):
        self._checks.pop(key, None)
        if key == "cuda" and not components.installed("cuda"):
            self._cuda_verified = False
            self.host.gpu_status = "默认运行时 · 未配置 CUDA 扩展"
        self.component_changed.emit(key, None)
        self._optional()
        self._render_details()

    def _mutate(self, key, work, complete, cancel=None):
        changed = False

        def done(result):
            nonlocal changed
            changed = True
            complete(result)

        def finally_():
            if not changed:
                self._changed(key)

        self.host.run_task(work, done, finally_=finally_, cancel=cancel)

    def install_kineo(self, moge):
        text = "将在当前工作区联网安装或修复 Kineo 独立环境，使用适配的源码和依赖清单。仅限非商业研究与评估。"
        if moge:
            text += "\n\n包含 Microsoft MoGe 权重，约 1.31 GB，许可 CC BY-NC-SA 4.0。"
        if not confirm(self, "准备 Kineo", text):
            return
        stop = threading.Event()

        def work(log):
            components.run_kineo(log, stop, install=True, moge=moge)
            return components.Diagnostic(
                "kineo", True, "解算组件与 MoGe 已核验" if moge else "基础解算组件已核验"
            )

        self._mutate("kineo", work, self._record, stop.set)

    def install_force(self, local=True):
        package = None
        if local:
            filename = QFileDialog.getOpenFileName(self, "选择官方权重", "", "权重 (*.bin *.tar.gz)")[0]
            if not filename:
                return
            package = Path(filename)
        external = components.external_force()
        text = (
            "仅准备工作区的程序文件与权重。保持外部解释器及其依赖不变。"
            if external
            else "将在当前工作区安装或修复 ForcePose 独立环境，首次可能联网下载数 GB。"
        )
        if local:
            text += "\n\n将核验所选官方模型，通过后替换当前工作区中的对应权重。"
        elif not components.force.WEIGHTS_PATH.is_file():
            text += "\n\n还需下载约 220 MiB 的官方模型包。"
        if not confirm(self, "准备 ForcePose", text):
            return
        job = components.force.ForcePoseProcess()

        def work(log):
            components.validate_install("force")
            components.force.install_forcepose(job, log, package, allow_install_components=not external)
            return components.diagnose("force", log, job.cancelled)

        self._mutate("force", work, self._record, job.cancel)

    def remove(self, key):
        try:
            plan = components.removal_target(key)
        except (ValueError, OSError, RuntimeError) as exc:
            self.host.alert(str(exc))
            return
        name = components.NAMES[key]
        text = (
            "所有使用此用户配置的动衡工作区都将改用默认推理环境。保留显卡驱动和外部 CUDA 运行库。"
            if key == "cuda"
            else "保留项目、模型权重和源码。下次使用需重新安装独立依赖。"
        )
        text += "\n\n请关闭其他正在使用此组件的程序。以下目录及其中的文件将永久删除。\n" + str(plan.path)
        if not confirm(self, "移除 " + name, text):
            return

        def done(_):
            self._changed(key)
            self.host.message(name + " 独立环境已移除。")

        self._mutate(key, lambda log: components.remove_runtime(plan), done)
