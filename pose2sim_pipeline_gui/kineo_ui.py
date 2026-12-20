"""Embeddable, asynchronous Kineo research calibration controls."""
from __future__ import annotations

from pathlib import Path
import shutil
import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from . import kineo_bridge as bridge
from . import kineo_runtime as runtime
from .lab_ui import Task, box, btn, col, combo, confirm, edit, form, label, line, note
from .paths import CODE_ROOT, SPORTS3D_PYTHON


class KineoPanel(QWidget):
    applied = Signal()
    busyChanged = Signal(bool)

    def __init__(self, project_dir: Path, parent=None):
        super().__init__(parent)
        self.project = None
        self._candidate = None
        self._task = None
        self._stop = threading.Event()
        self._changed = False
        self.setObjectName("paper")
        self.intrinsics = combo([("MoGe 自动估计", "moge"), ("沿用项目内参", "known")])
        self.poses = combo([("重新识别并按动作同步", "video"), ("复用已核对的同步姿态", "sync"),
                            ("重新识别，视频已硬同步", "hardware")])
        self.distance = edit("", "实测距离，单位米")
        self.distance.setAccessibleName("机位 1 与 2 镜头中心间距（米）")
        self.summary = label("", "heading")
        self.guidance = note("")
        self.status = label("", "status", True)
        self.metrics = label("", "", True)
        self.start_btn = btn("计算候选标定", self.start, "cal", True)
        self.cancel_btn = btn("取消计算", self.cancel)
        self.redo_btn = btn("重新设置", self._invalidate)
        self.apply_btn = btn("应用到项目", self.apply, "save", True)
        self.restore_btn = btn("撤销上次应用", self.restore, "back")
        self.install_btn = btn("安装解算组件", self.install)

        fields = form(("内参来源", self.intrinsics), ("人体姿态", self.poses), ("间距（米）", self.distance))
        info = col(self.summary, self.guidance, note(
            "测量机位 1 与 2 镜头中心之间的直线距离，包含高度差。相机位置、变焦和画面方向需保持不变。"),
            box(self.install_btn, None), None, gap=10)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 9, 13, 8)
        layout.setSpacing(14)
        layout.addWidget(box((fields, 1), line(True), (info, 1), gap=27))
        layout.addWidget(line())
        layout.addWidget(self.status)
        layout.addWidget(self.metrics)
        layout.addWidget(box(self.restore_btn, None, self.cancel_btn, self.redo_btn, self.start_btn, self.apply_btn))
        layout.addWidget(note("实验功能，仅限非商业研究与评估。使用 Kineo 相机几何解算，结合 Pose2Sim 人体姿态和实测间距。"))
        layout.addStretch()
        self.intrinsics.currentIndexChanged.connect(self._invalidate)
        self.poses.currentIndexChanged.connect(self._invalidate)
        self.distance.textChanged.connect(self._invalidate)
        self.set_project(project_dir)

    def set_project(self, project_dir: Path) -> None:
        if self.is_busy():
            return
        new_project = Path(project_dir).resolve()
        if self.project != new_project:
            self.project = new_project
            self._candidate = None
            self.distance.clear()
            self.poses.setCurrentIndex(0)
            self.intrinsics.setCurrentIndex(0)
        self._refresh()

    def is_busy(self) -> bool:
        return self._task is not None

    def cancel(self) -> None:
        if self.is_busy():
            self._stop.set()
            self.status.setText("正在停止计算…")
            self.cancel_btn.setEnabled(False)

    def _invalidate(self, *args):
        self._candidate = None
        self._refresh()

    def _refresh(self):
        if self.project is None:
            return
        count = len(list((self.project / "videos").glob("*.mp4")))
        busy = self.is_busy()
        have_result = self._candidate is not None
        active = (self.project / bridge.WORK / "active.json").is_file()
        self.summary.setText(f"{count} 个机位  ·  单人标定" if count >= 2 else "等待导入视频")
        self.guidance.setText(("双机缺少第三视角复核，建议增加机位。" if count == 2 else "") +
                              "请让同一人在各机位共同视野内走动和屈伸，避免遮挡。")
        for w in (self.intrinsics, self.poses, self.distance, self.restore_btn, self.install_btn):
            w.setEnabled(not busy)
        self.restore_btn.setVisible(active)
        self.apply_btn.setVisible(have_result and not busy)
        self.redo_btn.setVisible(have_result and not busy)
        self.start_btn.setVisible(not busy and not have_result)
        self.cancel_btn.setVisible(busy)
        self.cancel_btn.setEnabled(busy)
        self.metrics.setVisible(have_result)
        need_moge = self.intrinsics.currentData() == "moge"
        missing = not runtime.PYTHON.is_file() or not runtime.KINEO.is_dir()
        if need_moge:
            missing |= not runtime.MODEL.is_file() or not runtime.MOGE.is_dir()
        self.install_btn.setVisible(missing or bool(getattr(self, "_error", "")))
        self.start_btn.setEnabled(count >= 2 and not missing)
        if busy:
            return
        if have_result:
            self.status.setText("留出样本的重投影误差    中位数 / 第 95 百分位（像素）")
            text = "      ".join(f"{name}    {v['median_px']:.2f} / {v['p95_px']:.2f}"
                                 for name, v in self._candidate.quality.items())
            heights = "      ".join(f"{name}    {v['lens_z_m']:.2f} m" for name, v in self._candidate.quality.items())
            self.metrics.setText(text + "\n估计镜头高度    " + heights +
                                 "\n请对照实测镜头高度检查尺度和地面。小像素误差也可能伴随三维偏差。")
        elif missing and not shutil.which("git"):
            self.status.setText("安装解算组件需要 Git。请安装 Git for Windows，加入 PATH 后重启桌面程序。")
        elif missing:
            self.status.setText("当前方式需要安装独立组件。已有内参时可跳过 MoGe 下载。")
        elif count < 2:
            self.status.setText("先到项目页导入至少两个机位的测试视频。")
        elif self.poses.currentData() == "sync":
            self.status.setText("仅在已确认同步姿态与当前视频一致时使用。计算候选不会更改已用标定。")
        else:
            self.status.setText("先计算候选并检查重投影误差。应用前会保留现有标定。")

    def _launch(self, work, text):
        if self.is_busy():
            return
        self._stop.clear()
        self._changed = False
        self._error = ""
        self._task = Task(self, work)
        self._task.log.connect(self.status.setText)
        self._task.error.connect(self._failed)
        self._task.result.connect(self._result)
        self._task.finished.connect(self._done)
        self._refresh()
        self.status.setText(text)
        self.busyChanged.emit(True)
        self._task.start()

    def _failed(self, message):
        self._error = message

    def _result(self, value):
        if isinstance(value, bridge.Candidate):
            self._candidate = value
        elif value == "changed":
            self._changed = True
            self._candidate = None

    def _done(self):
        self._task.deleteLater()
        self._task = None
        self.busyChanged.emit(False)
        self._refresh()
        if self._error:
            self.status.setText(self._error)
        elif self._changed:
            self.applied.emit()
            self.status.setText("标定已更新。请重新运行三维分析，避免使用旧结果。")

    def start(self):
        try:
            options = bridge.KineoOptions(float(self.distance.text().strip() or "0"),
                                          self.intrinsics.currentData(), self.poses.currentData())
        except ValueError:
            self.status.setText("请填写大于零的实测直线距离，单位为米。")
            return
        self._launch(lambda log: bridge.calibrate(self.project, options, log, self._stop), "准备标定…")

    def apply(self):
        if self._candidate is None or not confirm(self, "应用候选标定",
                "将切换到 Kineo 标定并启用去畸变。请确认机位顺序、实测间距和同步正确。请先保存其他页面尚未保存的修改。"):
            return

        def work(log):
            bridge.apply_candidate(self._candidate, self._stop)
            return "changed"

        self._launch(work, "正在复核输入并备份当前标定…")

    def restore(self):
        if not confirm(self, "撤销标定", "恢复上次应用 Kineo 前的标定与配置。其他结果会保留。"):
            return
        try:
            bridge.rollback(self.project)
        except Exception as error:
            self.status.setText(str(error))
            return
        self._invalidate()
        self.applied.emit()

    def install(self):
        if not shutil.which("git"):
            self.status.setText("未找到 Git。请安装 Git for Windows，加入 PATH 后重启桌面程序。")
            return
        moge = self.intrinsics.currentData() == "moge"
        notice = "需要 Git 和网络。将在工作区安装独立的 Kineo 研究组件，使用 uv 或程序自带的 Python。"
        if moge:
            notice += "还会下载 Microsoft MoGe 权重（约 1.31 GB，CC BY-NC-SA 4.0）。"
        if not confirm(self, "安装解算组件", notice):
            return
        command = [str(SPORTS3D_PYTHON), "-m", "pose2sim_pipeline_gui.kineo_runtime", "install"]
        if moge:
            command.append("--moge")
        self._launch(lambda log: bridge._run(command, CODE_ROOT, log, self._stop), "正在下载并校验解算组件…")
