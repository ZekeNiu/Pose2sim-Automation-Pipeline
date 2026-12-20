"""Task-oriented, local-only checks for the desktop environment."""

from __future__ import annotations

from dataclasses import dataclass
import os
import subprocess

from PySide6.QtCore import QObject, QSize, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QGridLayout, QPlainTextEdit, QScrollArea, QWidget

from .acceleration import HOME
from .environment import VERIFIED_POSE2SIM_VERSION, check_environment
from .lab_projects import videos
from .lab_ui import box, btn, check, col, help_btn, label, line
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


OPTIONAL_HELP = """基础分析可以使用 CPU。仅在需要这些功能时再配置。

- **CUDA**　需要支持的 NVIDIA 驱动、CUDA 12 与 cuDNN 9。先准备姿态模型，选择可信库目录，试算通过后重启动衡。仅用 CPU 的偏好可以在「组件详情」下切换。
- **Kineo**　选择项目后进入人体自标定。需要独立解算组件。MoGe 自动内参还需要约 1.31 GB 的模型文件。
- **ForcePose**　选择项目后进入受力估算，检查组件和官方权重。仅凭视频得出的受力数据属于实验性估计。
- **Caliscope**　需要它时才修复图形界面。使用常规标定板不依赖该工具。

此页只检查 Kineo 和 ForcePose 的本地文件是否存在。模型加载、哈希校验与运行检查在各自功能中进行。"""


class ReadinessPage(QScrollArea):
    """Run diagnostics independently of the window's analysis and navigation lock."""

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
        self.retry = btn("重新检查", self.refresh, "back")
        self.prepare = btn("准备姿态模型", host.get_models, "save", True)
        self.prepare.hide()
        self.cuda = btn("配置 CUDA", host.configure_cuda)
        self.cuda.setEnabled(False)
        self.kineo = btn("人体自标定", self.open_kineo)
        self.force = btn("受力估算", self.open_force)
        self.repair = btn("修复 Caliscope", lambda: host.install(True))
        self.repair.hide()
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
        self.details = col(
            box(
                host.cpu_only,
                None,
                btn("更新 Pose2Sim", lambda: host.install(False)),
                btn("修复 Caliscope", lambda: host.install(True)),
            ),
            host.environment_log,
        )
        self.details.hide()

        primary = self.table(
            [
                ("engine", "动作分析", None),
                ("video", "视频读写", None),
                ("models", "姿态模型", self.prepare),
                ("report", "报告导出", None),
            ]
        )
        optional = self.table(
            [
                ("cuda", "显卡加速", self.cuda),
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
                box(label("按需启用", "heading"), help_btn(self, "哪些组件适合我的用途", OPTIONAL_HELP), None),
                optional,
                line(),
                box(
                    self.more,
                    None,
                    btn("打开数据目录", lambda: host.open_path(WORKSPACE_ROOT), "folder", kind="flat"),
                ),
                self.details,
                None,
                gap=12,
                margins=(0, 0, 13, 10),
                name="paper",
            )
        )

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
        self.row("cuda", "ok" if "CUDA 已加载" in gpu else "idle", gpu)

    def _optional(self):
        from . import kineo_runtime as k, forcepose_runtime as f

        self.update_gpu()
        base = k.PYTHON.is_file() and (k.KINEO / "kineo").is_dir()
        moge = base and (k.MOGE / "moge").is_dir() and k.MODEL.is_file()
        info = (
            "已找到解算组件" + ("与 MoGe 模型" if moge else "，可使用已有内参") if base else "尚未安装解算组件"
        )
        self.row("kineo", "ok" if base else "idle", info)
        force = f.FORCEPOSE_PYTHON.is_file() and (f.REPO_DIR / "common/model_poseformer.py").is_file()
        found = force and f.WEIGHTS_PATH.is_file()
        self.row(
            "force",
            "ok" if found else "idle",
            "已找到推理组件与权重" if found else "待准备官方权重" if force else "尚未安装推理组件",
        )
        selected = bool(self.host.workspace)
        single = selected and not self.host.batch
        filmed = selected and bool(self.host.trial and videos(self.host.trial))
        self.kineo.setEnabled(single)
        self.force.setEnabled(filmed)
        self.kineo.setToolTip("" if single else "请先选择一个单次项目")
        self.force.setToolTip("" if filmed else "请先导入单人录像" if selected else "请先选择项目")

    def open_kineo(self):
        self.host.go(2)
        self.host.setup.cal_choices[2].click()

    def open_force(self):
        self.host.go(5)
        self.host.section(3)

    def refresh(self):
        if self._job is not None:
            return
        self.summary.setText("正在检查基础分析环境")
        self.retry.setEnabled(False)
        self.prepare.hide()
        self.repair.hide()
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
                self.cuda.setEnabled(step.ready and not self._forced_cpu)
                self.cuda.setToolTip(
                    "请取消 MOTIONLAB_CPU 启动设置并重启"
                    if self._forced_cpu
                    else ""
                    if step.ready
                    else "请先准备姿态模型，以便完成 CUDA 试算"
                )
        self.repair.setVisible(not result.caliscope)
        self.row(
            "caliscope",
            "ok" if result.caliscope else "idle",
            "可使用外部校准界面" if result.caliscope else "尚未检测到图形界面",
        )
        self.host.environment_log.setPlainText(result.detail)
        if self.isVisible() and not self.host.busy:
            self.host.message(self.summary.text())
