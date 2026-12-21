"""Task-oriented, local-only checks for the desktop environment."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, QSize, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QGridLayout,
    QMenu,
    QPlainTextEdit,
    QScrollArea,
    QWidget,
)

from . import lab_components as components
from .acceleration import HOME
from .environment import VERIFIED_POSE2SIM_VERSION, check_environment
from .lab_ui import box, btn, col, confirm, help_btn, label, line
from .lab_ui import check as checkbox
from .live_models import ensure_live_models, model_files
from .models import EnvironmentStatus
from .paths import CODE_ROOT, WORKSPACE_ROOT


@dataclass(frozen=True)
class Checkpoint:
    key: str
    ready: bool
    text: str
    abnormal: bool = False


@dataclass(frozen=True)
class Inspection:
    steps: tuple[Checkpoint, ...]
    detail: str
    caliscope: bool
    download: bool
    caliscope_version: str | None = None


def assess(
    status: EnvironmentStatus, model_note="", *, download=False, engine_error="", video_error=""
) -> Inspection:
    """Legacy customtkinter and optional modules do not block a Qt desktop analysis."""

    def item(key, components, success, remedy, error=""):
        missing = [name for name, available in components if not available]
        if error and not missing:
            return Checkpoint(key, False, "组件加载失败，请查看详情。" + remedy, True)
        if not missing:
            return Checkpoint(key, True, success)
        return Checkpoint(key, False, f"缺少 {'、'.join(missing)}。{remedy}")

    engine = f"Pose2Sim {status.pose2sim_version}　·　OpenSim {status.opensim_version}"
    if status.pose2sim_version != VERIFIED_POSE2SIM_VERSION:
        engine += "　·　版本未验证"
    if status.rtmlib_version:
        engine += f"　·　RTMLib {status.rtmlib_version}"
    steps = (
        item(
            "engine",
            [
                ("Python", status.python_version),
                ("Pose2Sim", status.pose2sim_version),
                (
                    "OpenSim",
                    status.opensim_version
                    or bool(status.opensim_error and "No module named 'opensim'" not in status.opensim_error),
                ),
                ("TOML", status.toml_version),
            ],
            engine,
            "请核对解释器或恢复安装包。",
            engine_error or status.opensim_error,
        ),
        item(
            "video",
            [("FFmpeg", status.ffmpeg_path), ("FFprobe", status.ffprobe_path)],
            "可读取、转码和检查视频",
            "请核对视频工具路径或恢复安装包。",
            video_error,
        ),
        Checkpoint(
            "models",
            not model_note,
            ("待下载平衡档模型，约 146 MB" if download else "模型校验失败，请在详情中核对文件")
            if model_note
            else "YOLOX-m 与 RTMPose-m · 平衡档文件校验通过",
            bool(model_note and not download),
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
            status.report_error,
        ),
    )
    lines = [
        f"数据目录　{WORKSPACE_ROOT}",
        f"运行环境　{runtime_source()}",
        f"二维姿态识别　RTMLib {status.rtmlib_version or '未检测到'}",
        f"基础推理环境　ONNX Runtime {status.onnxruntime_version or '未检测到'} · OpenVINO {status.openvino_version or '未检测到'}",
        "平衡档模型　" + str(model_files()[0].parent),
        "",
    ]
    lines.extend(
        error
        for error in (status.opensim_error, status.caliscope_error, status.report_error, video_error)
        if error
    )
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
    return Inspection(
        steps, "\n".join(lines), status.caliscope_gui_available, download, status.caliscope_version
    )


def runtime_source():
    bundled = components.SPORTS3D_PYTHON.resolve() == (CODE_ROOT / "runtime/python.exe").resolve()
    return "随应用安装" if bundled else "外部 Python"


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
import Pose2Sim.poseEstimation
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
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                engine_error = "姿态引擎无法载入。" + (result.stderr.strip()[-600:] or str(result.returncode))
        except (OSError, subprocess.TimeoutExpired) as exc:
            engine_error = f"姿态引擎检查未完成。{exc}"
    video_error = ""
    for program in (status.ffmpeg_path, status.ffprobe_path):
        if program:
            try:
                probe = subprocess.run(
                    [program, "-version"],
                    capture_output=True,
                    timeout=8,
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                if probe.returncode:
                    video_error = f"{program} 启动失败，退出码 {probe.returncode}"
                    break
            except (OSError, subprocess.TimeoutExpired) as error:
                video_error = f"{program} 无法启动。{error}"
                break
    try:
        ensure_live_models(download=False)
    except FileNotFoundError as exc:
        return assess(status, str(exc), download=True, engine_error=engine_error, video_error=video_error)
    except (OSError, ValueError) as exc:
        return assess(status, str(exc), engine_error=engine_error, video_error=video_error)
    return assess(status, engine_error=engine_error, video_error=video_error)


class _InspectionJob(QObject):
    finished = Signal(object, str)

    def run(self):
        try:
            result = inspect_local()
        except Exception as exc:
            self.finished.emit(None, str(exc))
        else:
            self.finished.emit(result, "")


STATES = {
    "idle": ("未核验", "#62645d"),
    "busy": ("检查中", "#625c49"),
    "ok": ("可用", "#23624e"),
    "missing": ("缺失", "#885f16"),
    "fix": ("异常", "#9b3927"),
    "off": ("已停用", "#65655e"),
    "restart": ("待重启", "#795813"),
}
BASE_KEYS = ("engine", "video", "models", "report", "caliscope")
NAMES = {
    "engine": "分析引擎",
    "video": "视频读写",
    "models": "姿态模型",
    "report": "报告导出",
    "caliscope": "Caliscope",
    **components.NAMES,
}


def _symbol(state):
    """Draw at native scale without depending on the installed symbol fonts."""
    pic = QPixmap(42, 42)
    pic.setDevicePixelRatio(2)
    pic.fill(Qt.transparent)
    with QPainter(pic) as p:
        p.setRenderHint(QPainter.Antialiasing)
        ink = QColor(STATES[state][1])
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
        elif state == "missing":
            p.drawLine(7, 11, 14, 11)
        elif state == "off":
            p.drawLine(5, 16, 16, 5)
        elif state == "idle":
            p.setBrush(ink)
            p.drawEllipse(9, 9, 3, 3)
        else:
            p.drawLine(10, 6, 10, 11)
            p.drawLine(10, 11, 14, 13)
    return pic


CORE_HELP = """这四项对应 **平衡模式、身体和足部** 的常规多机位分析。检查不会安装组件或打开相机。

- **分析引擎** 检查 Pose2Sim、二维姿态识别与 OpenSim 的加载情况。若缺少组件，确认从完整的安装目录启动，保留数据目录后重新安装。
- **视频读写** 启动 FFmpeg 与 FFprobe 并检查版本命令能否运行。换机时请使用完整安装包。
- **姿态模型** 会核对两份平衡档模型的大小和 SHA-256。首次点击「管理 → 准备姿态模型」需要联网。其他模式可能需要另外下载模型。若校验失败，先打开详情找到原文件并移到备份位置，再重新检查和下载。
- **报告导出** 检查生成 HTML 和 Excel 所需的依赖。

已经有运动结果时，即使模型尚未下载，也可以在项目中查看已有轨迹和报告。检查通过后仍要核对每次拍摄的机位、同步和标定。"""


OPTIONAL_HELP = """每次启动后，首次打开此页会检查基础分析环境并查找可选组件。切换页面或项目时保留结果。外部文件变化后，请在「管理」中检查对应组件。

「重新检查」还会加载已安装的 Kineo、ForcePose，并在当前允许使用显卡且模型齐全时运行 CUDA 试算。检查不会下载文件。

- **CUDA**　需要支持的 NVIDIA 驱动、CUDA 12 与 cuDNN 9。「管理」可以试算或切换仅用 CPU。移除扩展前请切换到 CPU 并重启。
- **Kineo**　已有相机内参时，只需安装基础解算组件。自动估计内参还需 MoGe，模型约 1.31 GB。仅限非商业研究与评估。
- **ForcePose**　检查时会校验并加载官方权重。外部解释器由其原有工具管理。
- **Caliscope**　图形组件与主程序共享运行时，可按需修复。

「移除」只清理 MotionLab 的独立虚拟环境或当前用户的 CUDA 扩展。项目、模型权重、外部库和共享解释器均保留。"""


class ReadinessPage(QScrollArea):
    """Run diagnostics independently of the window's analysis and navigation lock."""

    component_changed = Signal(str, object)

    def __init__(self, host):
        super().__init__()
        self.host = host
        self.setWidgetResizable(True)
        self._job = None
        self._images = {state: _symbol(state) for state in STATES}
        self.states = {}
        self._stamps = {}
        self._running = set()
        self._started = {}
        # The launcher opens each workspace in a new process. Never persist
        # readiness across launches or use the selected trial as a cache key.
        self._base_attempted = False
        self._base_started = None
        self._base_stamp = None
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
        self.managers = {key: self._manager(key) for key in NAMES}
        self.kineo, self.force = self.managers["kineo"], self.managers["force"]
        self.prepare = self.actions["models.install"]
        self.prepare.setVisible(False)
        self.cuda = self.actions["cuda.install"]
        self.cuda.setEnabled(False)
        if runtime_source() == "外部 Python":
            for key in ("engine.update", "caliscope.repair"):
                self.actions[key].setEnabled(False)
                self.actions[key].setToolTip("请通过原环境更新或修复。")
        self.more = btn("组件详情", self.toggle_details, "bars", kind="flat")
        self._forced_cpu = os.environ.get("MOTIONLAB_CPU") == "1"
        self._initial_cpu = self._forced_cpu or (HOME / "cpu-only").exists()
        self._cuda_verified = False
        host.cpu_only = checkbox("仅用 CPU（重启生效）", self._initial_cpu)
        host.cpu_only.setEnabled(not self._forced_cpu)
        host.cpu_only.clicked.connect(host.cpu_changed)
        host.environment_log = QPlainTextEdit()
        host.environment_log.setReadOnly(True)
        host.environment_log.setMinimumHeight(200)
        host.environment_log.setAccessibleName("组件详情")
        self.details = col(host.environment_log)
        self.details.hide()

        primary = self.table(BASE_KEYS[:-1])
        optional = self.table(("cuda", "kineo", "force", "caliscope"))
        host.cuda_label = self.labels["cuda"]
        host.cpu_only.toggled.connect(self.update_gpu)
        self.setWidget(
            col(
                box(
                    self.summary, help_btn(self, "基础分析需要什么", CORE_HELP), None, self.total, self.retry
                ),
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

        self.watcher = QTimer(self)
        self.watcher.timeout.connect(self.poll_changes)
        self.watcher.start(4000)

    def _manager(self, key):
        button = btn("管理", None)
        button.setAccessibleName("管理 " + NAMES[key])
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

        if key in BASE_KEYS:
            action("check", "检查基础环境", self.refresh)
        else:
            action("check", "验证推理" if key == "cuda" else "检查环境", lambda: self.check_one(key))
        if key == "engine":
            action("update", "更新 Pose2Sim…", lambda: self.host.install(False))
        elif key == "models":
            action("install", "准备姿态模型", self.host.get_models)
        elif key == "caliscope":
            action("repair", "修复 Caliscope…", lambda: self.host.install(True))
        elif key == "cuda":
            action("install", "配置 CUDA…", self.configure_cuda)
        elif key == "force":
            action(
                "install",
                "准备官方模型" if components.external_force() else "安装或修复",
                lambda: self.install_force(local=False),
            )
            action("import", "导入官方模型…", lambda: self.install_force(local=True))
        elif key == "kineo":
            action("install", "安装或修复基础组件", lambda: self.install_kineo(False))
            action("moge", "安装或修复基础组件与 MoGe", lambda: self.install_kineo(True))
        action("details", "查看组件详情", self.show_details)
        if key in components.NAMES:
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
        grid.setColumnMinimumWidth(1, 100)
        grid.setColumnMinimumWidth(2, 64)
        grid.setColumnStretch(3, 1)
        for i, key in enumerate(rows):
            icon = label("")
            icon.setFixedSize(QSize(23, 23))
            icon.setPixmap(self._images["idle"])
            self.icons[key] = icon
            self.labels[key] = label("正在检查…", "status", True)
            grid.addWidget(icon, i, 0)
            grid.addWidget(label("显卡加速" if key == "cuda" else NAMES[key]), i, 1)
            self.states[key] = label("")
            grid.addWidget(self.states[key], i, 2)
            grid.addWidget(self.labels[key], i, 3)
            grid.setRowMinimumHeight(i, 42)
            grid.addWidget(self.managers[key], i, 4, Qt.AlignRight)
            self.row(key, "idle", "请检查组件")
        return panel

    def show_details(self):
        if self.details.isHidden():
            self.toggle_details()
        else:
            self.ensureWidgetVisible(self.details, 0, 5)

    def toggle_details(self):
        opening = self.details.isHidden()
        self.details.setVisible(opening)
        self.more.setText("收起详情" if opening else "组件详情")
        if opening:
            QTimer.singleShot(0, self, lambda: self.ensureWidgetVisible(self.details, 0, 5))

    def showEvent(self, event):
        super().showEvent(event)
        self._optional()
        if not self._base_attempted:
            self.refresh()
        else:
            self._invalidate_changed_base()

    def row(self, key, state, text):
        if key in self._running:
            state, text = "busy", "正在检查…"
        name, color = STATES[state]
        self.icons[key].setPixmap(self._images[state])
        self.icons[key].setAccessibleName(name)
        self.states[key].setText(name)
        self.states[key].setStyleSheet(f"color:{color};font-weight:600")
        self.labels[key].setText(text)
        tooltip = f"{NAMES[key]} · {name}　{text}"
        for w in (self.icons[key], self.states[key], self.labels[key]):
            w.setToolTip(tooltip)
        self.labels[key].setAccessibleName(tooltip)

    @Slot()
    def update_gpu(self, *, verified=False):
        installed = components.installed("cuda")
        if verified:
            self._checks.pop("cuda", None)
            self._stamps["cuda"] = components.diagnostic_stamp("cuda")
            self._cuda_verified = True
        gpu = self.host.gpu_status
        result = self._checks.get("cuda")
        if self._forced_cpu:
            self.row("cuda", "off", "启动设置已指定仅用 CPU")
        elif self.host.cpu_only.isChecked():
            if self._initial_cpu:
                self.row("cuda", "off", "仅使用 CPU")
            else:
                self.row("cuda", "restart", "已选择 CPU · 重启后生效")
        elif self._cuda_verified:
            self.row("cuda", "restart", "CUDA 试算通过 · 重启后生效")
        elif self._initial_cpu:
            self.row("cuda", "restart", "已选择自动加速 · 重启后检测 CUDA")
        elif result:
            self.row("cuda", "ok" if result.ok else "fix", result.message)
        elif "失败" in gpu or "未发现" in gpu or "缺失" in gpu:
            self.row("cuda", "fix", gpu + " · 请重新配置 CUDA")
        elif not installed and "CUDA 已加载" not in gpu:
            self.row("cuda", "missing", "使用 CPU · 可在管理中配置 NVIDIA 加速")
        else:
            hint = "请在管理中验证推理" if self._models_ready else "准备姿态模型后可试算"
            self.row("cuda", "idle", gpu + " · " + hint)
        self._availability()

    @staticmethod
    def _base_files():
        python = components.SPORTS3D_PYTHON
        lib = python.parent / "Lib"
        site = lib / "site-packages"
        packages = (
            "Pose2Sim",
            "rtmlib",
            "onnxruntime",
            "openvino",
            "caliscope",
            "plotly",
            "pandas",
            "openpyxl",
            "PIL",
        )
        return components.file_stamp(
            [
                python,
                site,
                lib / "opensim/__init__.py",
                site / "opensim/__init__.py",
                *(site / name / "__init__.py" for name in packages),
                *(Path(p) for name in ("ffmpeg", "ffprobe") if (p := shutil.which(name))),
                *model_files(),
            ]
        )

    def poll_changes(self):
        if not self.isVisible() or self._job or self.host.busy or self._running:
            return
        self._invalidate_changed_base()
        if any(stamp != components.diagnostic_stamp(key) for key, stamp in self._stamps.items()):
            self._optional()

    def _invalidate_changed_base(self):
        if self._base_stamp is not None and self._base_stamp != self._base_files():
            self._invalidate_base()

    def _invalidate_base(self):
        self._base_stamp = None
        self._models_ready = False
        self.cuda.setEnabled(False)
        self.prepare.setVisible(False)
        self.total.clear()
        self._base_details = "基础环境文件已变化，请重新检查。"
        self.summary.setText(self._base_details)
        for key in BASE_KEYS:
            self.row(key, "idle", "请在管理中检查基础环境")
        self._optional()
        self._render_details()

    def refresh(self):
        if self._job is not None or self._running:
            return
        self._base_attempted = True
        self._base_started = self._base_files()
        self.summary.setText("正在检查基础分析环境")
        self._models_ready = False
        self._base_stamp = None
        self.retry.setEnabled(False)
        self.prepare.setVisible(False)
        self.cuda.setEnabled(False)
        self.total.clear()
        for key in BASE_KEYS:
            self.row(key, "busy", "正在检查…")
        for button in self.managers.values():
            button.setEnabled(False)
        self.update_gpu()
        self._job = _InspectionJob()
        self._job.finished.connect(self._display)
        QThreadPool.globalInstance().start(self._job.run)

    @Slot(object, str)
    def _display(self, result, error):
        self._job = None
        self._base_attempted = True
        started, self._base_started = self._base_started, None
        self.retry.setEnabled(True)
        for button in self.managers.values():
            button.setEnabled(True)
        current = self._base_files()
        if started is not None and started != current:
            self._invalidate_base()
            return
        self._optional()
        if result is None:
            self.summary.setText("环境检查未完成，请查看组件详情")
            self._base_stamp = None
            self._base_details = error
            self._render_details()
            for key in BASE_KEYS:
                self.row(key, "fix", "检查未完成，请查看组件详情")
            return
        passed = sum(step.ready for step in result.steps)
        missing = len(result.steps) - passed
        self.total.setText(f"{passed} / {len(result.steps)} 项已就绪")
        self.summary.setText(f"基础分析还需准备 {missing} 项" if missing else "基础分析已就绪")
        self.prepare.setVisible(result.download)
        for step in result.steps:
            state = "ok" if step.ready else "fix" if step.abnormal else "missing"
            suffix = " · " + runtime_source() if step.key == "engine" else ""
            self.row(step.key, state, step.text + suffix)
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
            "ok" if result.caliscope else "fix" if result.caliscope_version else "missing",
            f"{result.caliscope_version or ''} · {runtime_source()} · 可打开校准界面"
            if result.caliscope
            else f"未加载校准界面 · {runtime_source()}，请修复组件",
        )
        self._base_stamp = current
        self._base_details = result.detail
        self.update_gpu()
        self._render_details()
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
                if self._initial_cpu or self.host.cpu_only.isChecked():
                    available = False
                    reason = "当前已选择仅用 CPU" if self.host.cpu_only.isChecked() else "请重启后验证显卡推理"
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
            gate(action, bool(shutil.which("git")), "请先安装 Git for Windows 并重启 MotionLab")

    def _optional(self):
        for key, stamp in list(self._stamps.items()):
            if not components.installed(key) or stamp != components.diagnostic_stamp(key):
                self._stamps.pop(key)
                self._checks.pop(key, None)
                if key == "cuda":
                    self._cuda_verified = False
                    self.host.gpu_status = "配置已改变，请重启后重新核验"
                self.component_changed.emit(key, None)
                self._render_details()
        self.update_gpu()
        for key in ("kineo", "force"):
            present = components.installed(key)
            result = self._checks.get(key)
            source = "外部环境" if key == "force" and components.external_force() else "工作区独立环境"
            if not present:
                state = "missing"
                text = "尚未安装 · 请在管理中准备组件"
                if key == "kineo" and not shutil.which("git"):
                    text += " · 安装前需要 Git"
                if key == "force" and components.external_force():
                    text = "未找到推理程序或解释器，请在详情中核对路径"
            elif key == "force" and not components.force.WEIGHTS_PATH.is_file():
                state, text = "missing", "缺少官方权重 · 请在管理中准备或导入模型"
            elif result:
                state, text = ("ok" if result.ok else "fix"), result.message.removeprefix("ForcePose ")
            else:
                state = "idle"
                if key == "kineo":
                    text = "已找到 Kineo 与 MoGe" if components.has_moge() else "已找到基础解算组件"
                else:
                    text = "已找到推理组件与权重"
                text += " · 请在管理中检查环境"
            self.row(key, state, text + " · " + source)

    def _render_details(self):
        details = [
            self._base_details,
            "",
            "可选组件",
            "CUDA　" + str(components.gpu.OVERLAY),
            "Kineo　" + str(components.kineo.PYTHON),
            "Kineo 适配版本　" + components.kineo.REVISION[:12],
            "MoGe 适配版本　" + components.kineo.MOGE_REVISION[:12],
            "MoGe　" + str(components.kineo.MODEL),
            "ForcePose　" + str(components.force.FORCEPOSE_PYTHON),
            "ForcePose 适配版本　" + components.force.UPSTREAM_COMMIT[:12],
            "ForcePose 权重　" + str(components.force.WEIGHTS_PATH),
        ]
        for check in self._checks.values():
            details.extend(["", components.NAMES[check.key] + "　" + check.message, check.detail])
        self.host.environment_log.setPlainText("\n".join(details).strip())

    def _record(self, result):
        self._running.discard(result.key)
        stamp = components.diagnostic_stamp(result.key)
        if self._started.pop(result.key, stamp) != stamp:
            self._changed(result.key)
            self.host.message(NAMES[result.key] + " 在检查期间发生变化，请重新检查。")
            return
        self._stamps[result.key] = stamp
        self._checks[result.key] = result
        self.component_changed.emit(result.key, result.force_status)
        self._optional()
        self._render_details()
        self.host.message(result.message)

    def _begin(self, keys):
        self._running = set(keys)
        self._started = {k: components.diagnostic_stamp(k) for k in keys if k in components.NAMES}
        if "cuda" in keys:
            self._cuda_verified = False
        for key in keys:
            self._stamps.pop(key, None)
            self._checks.pop(key, None)
            self.row(key, "busy", "正在检查…")
        if "engine" in keys:
            self._base_attempted = True
            self._base_started = self._base_files()
            self.summary.setText("正在检查基础分析环境")
            self.total.clear()
            self._base_details = ""
            self._base_stamp = None
            self._models_ready = False
            self.cuda.setEnabled(False)
            self.prepare.setVisible(False)
        self._render_details()

    def _end(self):
        self._started.clear()
        if not self._running:
            return
        unfinished, self._running = self._running, set()
        if "engine" in unfinished:
            self._base_started = None
            self.summary.setText("检查未完成，请重新检查")
            for key in BASE_KEYS:
                self.row(key, "idle", "检查未完成")
        self._optional()
        for key in unfinished.intersection(("kineo", "force")):
            self.component_changed.emit(key, None)
        self._render_details()

    def check_one(self, key):
        if self.host.busy or self._job or self._running:
            return
        if key == "cuda":
            self._invalidate_changed_base()
            if self._initial_cpu or self.host.cpu_only.isChecked() or not self._models_ready:
                return
        stop = threading.Event()
        self._begin((key,))
        self.host.run_task(
            lambda log: components.diagnose(key, log, stop),
            self._record,
            finally_=self._end,
            cancel=stop.set if key == "kineo" else None,
        )

    def full_check(self):
        if self._job is not None or self.host.busy or self._running:
            return
        cpu_only = self._initial_cpu or self.host.cpu_only.isChecked()
        stop = threading.Event()
        selected = tuple(
            key for key in ("kineo", "force", "cuda")
            if components.installed(key) and not (key == "cuda" and cpu_only)
        )
        self._begin((*BASE_KEYS, *selected))

        def work(log):
            log("正在核对基础分析环境…")
            base = inspect_local()
            models_ready = any(item.key == "models" and item.ready for item in base.steps)
            checks = []
            for key in selected:
                if stop.is_set():
                    raise InterruptedError("已取消组件检查。")
                if key == "cuda" and not models_ready:
                    continue
                if components.installed(key):
                    checks.append(components.diagnose(key, log, stop))
            if stop.is_set():
                raise InterruptedError("已取消组件检查。")
            return base, checks

        def finish(result):
            base, checks = result
            self._running.clear()
            self._checks.clear()
            self._stamps.clear()
            self._cuda_verified = False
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

        self.host.run_task(work, finish, finally_=self._end, cancel=stop.set)

    def configure_cuda(self):
        try:
            components.validate_install("cuda")
        except (ValueError, OSError) as exc:
            self.host.alert(str(exc))
            return
        self.host.configure_cuda()

    def _changed(self, key):
        self._stamps.pop(key, None)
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
            "所有使用此用户配置的 MotionLab 工作区都将改用默认推理环境。保留显卡驱动和外部 CUDA 运行库。"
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
