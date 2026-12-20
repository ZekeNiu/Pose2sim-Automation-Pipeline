"""Embeddable, asynchronous Kineo research calibration controls."""

from __future__ import annotations

from pathlib import Path
import shutil
import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QVBoxLayout, QWidget

from . import kineo_bridge as bridge
from . import kineo_runtime as runtime
from .lab_ui import Task, box, btn, combo, confirm, edit, form, label, line, note, help_btn
from .paths import CODE_ROOT, SPORTS3D_PYTHON


VIDEO_HELP = """### 哪些录像可以直接使用

从「视频 → 导入录像」按机位顺序导入同一次动作。两台及以上固定相机、同一帧率、全程只有一个人出现在共同视野内，能看清全身并有足够的前后、左右移动和屈伸时，可以直接用测试录像。请确认仍能量到拍摄时前两台镜头的中心间距。

### 哪些情况需要补拍

多人入镜、动作单一、遮挡严重或只有静止姿势时，建议新建一个独立的标定项目。维持测试时的机位、镜头、变焦、画面方向和分辨率。各机位同时拍摄同一人，先做一次明显的快速动作，再向不同方向走动、下蹲和起身。

### 怎么用于正式测试

在标定项目中应用结果，再通过「项目 → 新试次」选择复用相机参数，导入正式录像。已有测试项目也可以在外部校准中选择 Anipose，导入标定项目 calibration 目录下的 Calib_kineo.toml，保存配置后重算。

机位已经移动且无法复原时，补拍的标定不能直接用于旧录像。"""

INTRINSICS_HELP = """镜头内参描述焦距、成像中心和畸变。

- **沿用项目内参**　已用标定板等方法获得相机参数，且机位对应的镜头、焦距、朝向和分辨率一致时优先选择。程序只沿用内参和畸变值，重新估计相机间的相对位置。
- **MoGe 自动估计**　没有可复用内参时选择。各路第一帧应清晰。首次使用需另行下载约 1.31 GB 的模型。双机位时请额外核对独立实测尺寸。

请使用普通镜头，保持画面不变，避免动态裁切或强防抖。"""

SYNC_HELP = """- **重新识别并按动作同步**　普通手机或 USB 摄像头优先选择。程序在临时目录重算姿态，不覆盖项目已有结果。
- **复用已核对的同步姿态**　仅在每台相机已有 pose-sync 数据，且视频与帧号对应关系已核实的情况下选择。
- **重新识别，视频已硬同步**　仅用于硬件保证并经过检查的逐帧对齐视频。

同步要求同一个时刻各相机能看到同一人。相同帧率和同时按下录制键都不足以证明同步。"""

DISTANCE_HELP = """**用卷尺测量 cam01 和 cam02 所用镜头中心之间的直线距离。** 以米填写，例如实测 245 厘米填 2.45。两台设备高度不等时，要包含高度差。

相机顺序以「视频」页为准。测量实际使用的镜头中心，避开机身中心、脚架间距和地面水平投影。

此距离用于确定三维尺度。请另量各镜头离地高度或另一段已知长度做独立核对。不要猜测间距。"""

CHECK_HELP = """1. 先计算候选标定。计算阶段保留当前配置和校准文件。
2. 比较各机位重投影误差的中位数和第 95 百分位。个别机位明显偏大时检查遮挡、方向和同步。即使误差很小也需要将镜头高度与另一次实测值比较。
3. 核对无误后点击「应用到项目」，再到「运行」重新分析。检查足部是否贴地、骨段长度是否合理以及 OpenSim 拟合误差。
4. 如需恢复，回到此页点击「撤销上次应用」。之后若又改动了配置，程序会停止自动恢复以保护后续修改。"""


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
        self._error = ""
        self.setObjectName("paper")
        self.intrinsics = combo([("MoGe 自动估计", "moge"), ("沿用项目内参", "known")])
        self.poses = combo(
            [
                ("重新识别并按动作同步", "video"),
                ("复用已核对的同步姿态", "sync"),
                ("重新识别，视频已硬同步", "hardware"),
            ]
        )
        self.distance = edit("", "cam01 与 cam02 镜头中心间距，单位米")
        self.distance.setAccessibleName("机位 1 与 2 镜头中心间距（米）")
        self.summary = label("", "status", True)
        self.guidance = note("")
        self.status = label("", "status", True)
        self.metrics = label("", "", True)
        self.start_btn = btn("计算候选标定", self.start, "cal", True)
        self.cancel_btn = btn("取消计算", self.cancel)
        self.redo_btn = btn("重新设置", self._invalidate)
        self.apply_btn = btn("应用到项目", self.apply, "save", True)
        self.restore_btn = btn("撤销上次应用", self.restore, "back")
        self.install_btn = btn("安装解算组件", self.install)
        self.video_btn = btn("前往视频", self.open_video, "cam")

        def titled(title, body):
            return box(label(title), help_btn(self, title, body), gap=4)

        fields = form(
            (titled("镜头内参", INTRINSICS_HELP), self.intrinsics),
            (titled("动作同步", SYNC_HELP), self.poses),
            (titled("间距（米）", DISTANCE_HELP), self.distance),
        )
        self.setup_state = label("", "status")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(1, 1, 13, 8)
        layout.setSpacing(12)
        layout.addWidget(
            box(
                label("1　检查录像", "heading"),
                help_btn(self, "是否需要另拍标定视频", VIDEO_HELP),
                None,
                self.summary,
                self.video_btn,
            )
        )
        layout.addWidget(self.guidance)
        layout.addWidget(line())
        layout.addWidget(box(label("2　设置标定参数", "heading"), None, self.setup_state, self.install_btn))
        layout.addWidget(fields)
        layout.addWidget(line())
        layout.addWidget(
            box(
                label("3　核对并应用", "heading"),
                help_btn(self, "如何核对标定结果", CHECK_HELP),
                None,
                label("实验功能 · 仅限非商业研究与评估", "muted"),
            )
        )
        layout.addWidget(self.status)
        layout.addWidget(self.metrics)
        layout.addWidget(
            box(self.restore_btn, None, self.cancel_btn, self.redo_btn, self.start_btn, self.apply_btn)
        )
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
            self._error = ""
            self.distance.clear()
            self.poses.setCurrentIndex(0)
            self.intrinsics.setCurrentIndex(0)
        self._refresh()

    def open_video(self):
        host = self.window()
        host.go(3)
        host.video_buttons[0].click()

    def is_busy(self) -> bool:
        return self._task is not None

    def cancel(self) -> None:
        if self.is_busy():
            self._stop.set()
            self.status.setText("正在停止计算…")
            self.cancel_btn.setEnabled(False)

    def _invalidate(self, *args):
        self._candidate = None
        self._error = ""
        self._refresh()

    def _refresh(self):
        if self.project is None:
            return
        try:
            videos = bridge._videos(self.project)
        except ValueError:
            videos = []
        count = len(videos)
        known = bridge._active(self.project) is not None
        synced = bool(videos) and all(
            any((self.project / "pose-sync" / f"{p.stem}_json").glob("*.json")) for p in videos
        )
        for picker, valid, tip in (
            (self.intrinsics, known, "本项目尚无相机内参"),
            (self.poses, synced, "请先完成所有机位的同步"),
        ):
            item = picker.model().item(1)
            item.setEnabled(valid)
            item.setToolTip("" if valid else tip)
        busy = self.is_busy()
        have_result = self._candidate is not None
        active = (self.project / bridge.WORK / "active.json").is_file()
        self.summary.setText(f"已导入 {count} 个机位" if count else "需要至少两路录像")
        self.guidance.setText(
            "各机位都拍到同一人全身走动、屈伸时，可直接用测试录像。多人或遮挡较多时，保持机位不动，另拍单人片段。"
        )
        self.video_btn.setEnabled(not busy and hasattr(self.window(), "video_buttons"))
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
        missing = not runtime.PYTHON.is_file() or not (runtime.KINEO / "kineo").is_dir()
        if need_moge:
            missing |= not runtime.MODEL.is_file() or not (runtime.MOGE / "moge").is_dir()
        self.install_btn.setVisible(missing or bool(self._error))
        need_git = missing and not shutil.which("git")
        self.install_btn.setEnabled(not busy and not need_git)
        self.setup_state.setText(
            "需安装 Git for Windows 并重启应用" if need_git else "需准备所选组件" if missing else ""
        )
        try:
            bridge.KineoOptions(float(self.distance.text()))
            measured = True
        except ValueError:
            measured = False
        sync = self.poses.currentData() == "sync"
        self.start_btn.setEnabled(
            not busy
            and bool(count)
            and measured
            and not missing
            and (need_moge or known)
            and (not sync or synced)
        )
        if busy:
            return
        if have_result:
            self.status.setText("留出样本的重投影误差    中位数 / 第 95 百分位（像素）")
            text = "      ".join(
                f"{name}    {v['median_px']:.2f} / {v['p95_px']:.2f}"
                for name, v in self._candidate.quality.items()
            )
            heights = "      ".join(
                f"{name}    {v['lens_z_m']:.2f} m" for name, v in self._candidate.quality.items()
            )
            self.metrics.setText(
                text
                + "\n估计镜头高度    "
                + heights
                + "\n请对照实测镜头高度检查尺度和地面。小像素误差也可能伴随三维偏差。"
            )
        elif not count:
            self.status.setText("请在「视频 → 导入录像」按机位顺序导入同一次动作。")
        elif not need_moge and not known:
            self.status.setText("当前没有可用内参，请改用 MoGe 自动估计。")
        elif sync and not synced:
            self.status.setText("尚无可复用的同步姿态，请改用重新识别。")
        elif missing:
            self.status.setText("先准备解算组件。已有匹配内参时可跳过 MoGe 下载。")
        elif not measured:
            self.status.setText("请填写前两台镜头中心之间的实测直线距离，包含高度差。")
        elif sync:
            self.status.setText("仅在已确认同步姿态与当前视频一致时使用。计算候选不会更改已用标定。")
        elif count == 2:
            self.status.setText("双机位缺少第三视角复核，请另测镜头离地高度，稍后核对。")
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
            options = bridge.KineoOptions(
                float(self.distance.text().strip() or "0"),
                self.intrinsics.currentData(),
                self.poses.currentData(),
            )
        except ValueError:
            self.status.setText("请填写大于零的实测直线距离，单位为米。")
            return
        self._launch(lambda log: bridge.calibrate(self.project, options, log, self._stop), "准备标定…")

    def apply(self):
        if self._candidate is None or not confirm(
            self,
            "应用候选标定",
            "将切换到 Kineo 标定并启用去畸变。请确认机位顺序、实测间距和同步正确。请先保存其他页面尚未保存的修改。",
        ):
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
