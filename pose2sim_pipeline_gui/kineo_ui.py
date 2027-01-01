"""Embeddable, asynchronous Kineo research calibration controls."""

from __future__ import annotations

from pathlib import Path
import shutil
import threading

from PySide6.QtCore import Signal, QSignalBlocker, Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget, QGridLayout

from . import kineo_bridge as bridge
from . import kineo_runtime as runtime
from .lab_ui import Task, box, btn, combo, confirm, edit, form, label, line, note, help_btn
from .paths import CODE_ROOT, SPORTS3D_PYTHON


VIDEO_HELP = """### 哪些录像可以直接使用

在「视频」页导入同一次动作的各路录像。两台及以上固定相机、同一帧率、全程只有一个人出现在共同视野内，能看清全身并有足够的前后、左右移动和屈伸时，可以直接用测试录像。请确认仍能量到拍摄时前两台镜头的中心间距。

### 哪些情况需要补拍

多人入镜、动作单一、遮挡严重或只有静止姿势时，建议新建一个独立的标定项目。维持测试时的机位、镜头、变焦、画面方向和分辨率。各机位同时拍摄同一人，先做一次明显的快速动作，再向不同方向走动、下蹲和起身。

### 怎么用于正式测试

在标定项目中应用结果，再通过「项目 → 新试次」选择复用相机参数，导入正式录像。已有测试项目也可以在「外部参数」中选择 Anipose，导入标定项目 calibration 目录下的 Calib_kineo.toml，保存配置后重算。

机位已经移动且无法复原时，补拍的标定不能直接用于旧录像。"""

INTRINSICS_HELP = """镜头内参描述焦距、成像中心和畸变。

- **沿用项目内参**　已用标定板等方法获得相机参数，且机位对应的镜头、焦距、朝向和分辨率一致时优先选择。锁定所选文件的内参和畸变，重新估计相机间的相对位置。
- **标定板录像**　在「标定板与场景」填写内参板类型、内角点数、方格边长和标记编码，按测试机位顺序导入每台相机拍摄的标定板录像。每个机位至少要有 10 幅标定板位置与角度不同的清晰画面。此处调用 Pose2Sim 自动计算内参，Kineo 使用人体运动求外参，无需场景点或外参照片。
- **MoGe 自动估计**　没有可复用内参时选择。各路第一帧应清晰。首次使用需另行下载约 1.31 GB 的模型。双机位时请额外核对独立实测尺寸。

请使用普通镜头，保持画面不变，避免动态裁切或强防抖。"""

REFERENCE_HELP = """所列文件来自项目 calibration 文件夹。多份标定时，请核对机位顺序后选择。外部格式需先转为 Pose2Sim 兼容的 TOML。

选择「沿用项目内参」时，此文件提供镜头参数。其他模式中，此文件只用于对照。两种解算使用同一批留出帧的共同有效点，分别三角化再投回原片。若文件只有内参、分辨率不符或有效样本过少，无法比较。

机位已经移动时，原外参不能作为当前布局的精度依据。候选结果采用新估计的地面与坐标轴，并不保留原场景原点。"""

SYNC_HELP = """- **重新识别并按动作同步**　普通手机或 USB 摄像头优先选择。程序在临时目录重算姿态，不覆盖项目已有结果。
- **复用已核对的同步姿态**　仅在每台相机已有 pose-sync 数据，且视频与帧号对应关系已核实的情况下选择。
- **重新识别，视频已硬同步**　仅用于硬件保证并经过检查的逐帧对齐视频。

同步要求同一个时刻各相机能看到同一人。相同帧率和同时按下录制键都不足以证明同步。"""

DISTANCE_HELP = """**用卷尺测量 前两个机位 所用镜头中心之间的直线距离。** 以米填写，例如实测 245 厘米填 2.45。两台设备高度不等时，要包含高度差。

相机顺序以「视频」页为准。测量实际使用的镜头中心，避开机身中心、脚架间距和地面水平投影。

此距离用于确定三维尺度。请另量各镜头离地高度或另一段已知长度做独立核对。不要猜测间距。"""

CHECK_HELP = """1. 先计算候选标定。计算阶段保留当前配置和校准文件。
2. 表中每个误差单元格依次显示中位数和第 95 百分位，单位为像素。有可用对照时，两列只统计同一批共同有效观测。个别机位明显偏大时检查遮挡、方向和同步。小误差也不能验证真实三维精度，仍需独立测量镜头高度及其他长度。
3. 核对无误后点击「应用到项目」，再到「分析」重新分析。检查足部是否贴地、骨段长度是否合理以及 OpenSim 拟合误差。
4. 如需恢复，回到此页点击「撤销上次应用」。之后若又改动了配置，程序会停止自动恢复以保护后续修改。"""


class KineoPanel(QWidget):
    applied = Signal()
    busyChanged = Signal(bool)

    def __init__(self, project_dir: Path, parent=None, *, board_reader=None):
        super().__init__(parent)
        self.project = None
        self._candidate = None
        self._task = None
        self._stop = threading.Event()
        self._changed = False
        self._error = ""
        self.setObjectName("paper")
        self.board_reader = board_reader
        self.intrinsics = combo(
            [("MoGe 自动估计", "moge"), ("沿用项目内参", "known"), ("标定板录像 · Pose2Sim", "board")]
        )
        self.reference = combo([])
        self.board_summary = label("", "status", True)
        self.poses = combo(
            [
                ("重新识别并按动作同步", "video"),
                ("复用已核对的同步姿态", "sync"),
                ("重新识别，视频已硬同步", "hardware"),
            ]
        )
        self.distance = edit("", "前两个机位 镜头中心间距，单位米")
        self.distance.setAccessibleName("机位 1 与 2 镜头中心间距（米）")
        self.summary = label("", "status", True)
        self.guidance = note("")
        self.status = label("", "status", True)
        self.metrics = QWidget()
        self.grid = QGridLayout(self.metrics)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setVerticalSpacing(6)
        self.grid.setHorizontalSpacing(16)
        self.disclaimer = note("")
        self.start_btn = btn("计算候选标定", self.start, "cal", True)
        self.cancel_btn = btn("取消计算", self.cancel)
        self.redo_btn = btn("重新设置", self._invalidate)
        self.apply_btn = btn("应用到项目", self.apply, "save", True)
        self.restore_btn = btn("撤销上次应用", self.restore, "back")
        self.install_btn = btn("安装解算组件", self.install)
        self.video_btn = btn("前往视频", self.open_video, "cam")

        def titled(title, body):
            return box(label(title), help_btn(self, title, body), gap=4)

        self.ref_title = label("参数文件")
        self.fields = form(
            (titled("镜头内参", INTRINSICS_HELP), self.intrinsics),
            (box(self.ref_title, help_btn(self, "如何选择参考文件", REFERENCE_HELP), gap=4), self.reference),
            ("标定板", self.board_summary),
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
        layout.addWidget(self.fields)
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
        layout.addWidget(self.disclaimer)
        layout.addWidget(
            box(self.restore_btn, None, self.cancel_btn, self.redo_btn, self.start_btn, self.apply_btn)
        )
        layout.addStretch()
        self.intrinsics.currentIndexChanged.connect(self._invalidate)
        self.reference.currentIndexChanged.connect(self._invalidate)
        self.poses.currentIndexChanged.connect(self._invalidate)
        self.distance.textChanged.connect(self._invalidate)
        self.set_project(project_dir)

    def set_project(self, project_dir: Path) -> None:
        if self.is_busy():
            return
        from .lab_trial_view import display_views

        new_project = Path(project_dir).resolve()
        self.view_names = display_views(new_project, 2)
        names = "、".join(self.view_names)
        self.distance.setPlaceholderText(f"{names} 镜头中心实测间距（米）")
        self.distance.setToolTip(f"用卷尺测量{names}两个镜头中心的直线距离。机位图中的计划距离不能代替实测。")
        changed = self.project != new_project
        if changed:
            self.project = new_project
            self._candidate = None
            self._error = ""
            with QSignalBlocker(self.distance), QSignalBlocker(self.poses), QSignalBlocker(self.intrinsics):
                self.distance.clear()
                self.poses.setCurrentIndex(0)
                self.intrinsics.setCurrentIndex(0)
        names = [p.name for p in bridge.references(self.project)]
        selected = None if changed else self.reference.currentData()
        with QSignalBlocker(self.reference):
            self.reference.clear()
            if len(names) > 1:
                self.reference.addItem("请指定一份标定文件", None)
            for name in names:
                self.reference.addItem(name, name)
            if selected in names:
                self.reference.setCurrentIndex(self.reference.findData(selected))
        if self._candidate and self._candidate.options.reference != self.reference.currentData():
            self._candidate = None
        if changed and names:
            with QSignalBlocker(self.intrinsics):
                self.intrinsics.setCurrentIndex(1)
        elif changed and self.board_reader:
            try:
                bridge.board_clips(self.project, bridge._videos(self.project))
            except ValueError:
                pass
            else:
                with QSignalBlocker(self.intrinsics):
                    self.intrinsics.setCurrentIndex(2)
        if self._candidate and self._candidate.options.board:
            try:
                if self._candidate.options.board != self.board_reader():
                    self._candidate = None
            except ValueError:
                self._candidate = None
        self._refresh()

    def refresh(self):
        if self.project:
            self.set_project(self.project)

    def open_video(self):
        host = self.window()
        host.open_video()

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
        known = self.reference.count() > 0
        needs_selection = known and not self.reference.currentData()
        use_board = self.intrinsics.currentData() == "board"
        board_error = ""
        try:
            if not self.board_reader:
                raise ValueError("请在桌面校准页设置标定板。")
            bridge.board_clips(self.project, videos)
            if use_board:
                board = self.board_reader()
                kind = (
                    f"ChArUco {board.marker_bits} × {board.marker_bits}"
                    if board.kind == "charuco"
                    else "普通棋盘格"
                )
                self.board_summary.setText(
                    f"{kind}　·　内角点 {board.corners[0]} × {board.corners[1]}　·　方格 {board.size_mm:g} mm"
                )
        except ValueError as error:
            board_error = str(error)
            self.board_summary.setText(board_error)
        opt = self.intrinsics.model().item(2)
        opt.setEnabled(not board_error)
        opt.setToolTip(board_error)
        self.ref_title.setText("内参与对照" if self.intrinsics.currentData() == "known" else "对照文件")
        self.fields.layout().setRowVisible(1, known)
        self.fields.layout().setRowVisible(2, use_board)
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
        self.video_btn.setEnabled(not busy and hasattr(self.window(), "open_video"))
        for w in (self.intrinsics, self.poses, self.distance, self.restore_btn, self.install_btn):
            w.setEnabled(not busy)
        self.reference.setEnabled(not busy and self.reference.count() > 1)
        self.reference.setToolTip(self.reference.currentText())
        self.restore_btn.setVisible(active)
        self.apply_btn.setVisible(have_result and not busy)
        self.redo_btn.setVisible(have_result and not busy)
        self.start_btn.setVisible(not busy and not have_result)
        self.cancel_btn.setVisible(busy)
        self.cancel_btn.setEnabled(busy)
        self.metrics.setVisible(have_result)
        self.disclaimer.setVisible(have_result)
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
            and not needs_selection
            and (need_moge or (use_board and not board_error) or (not use_board and known))
            and (not sync or synced)
        )
        if busy:
            return
        if have_result:
            self.show_quality(self._candidate)
        elif not count:
            self.status.setText("请在「视频」页导入录像，各机位须为同一次动作。")
        elif needs_selection:
            self.status.setText("项目中有多份标定。请先选择与本次机位对应的参数文件。")
        elif use_board and board_error:
            self.status.setText("请在「标定板与场景」核对内参资料。")
        elif not need_moge and not use_board and not known:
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

    def show_quality(self, candidate):
        while self.grid.count():
            widget = self.grid.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        comp = candidate.comparison or {}
        compared = comp.get("cameras", {})
        board = (candidate.board_result or {}).get("cameras", {})
        self.status.setText("留出样本重投影误差　·　中位数 / 第 95 百分位（像素）")
        cells = ["机位", "共同观测" if compared else "有效观测"]
        if board:
            cells.append("标定板 RMS")
        if compared:
            cells.append("对照")
        cells += ["Kineo 候选", "估计镜头高度"]

        def row(index, values):
            for col, text in enumerate(values):
                item = label(text, "muted" if index == 0 else "status")
                item.setAlignment((Qt.AlignRight if col else Qt.AlignLeft) | Qt.AlignVCenter)
                self.grid.addWidget(item, index, col)

        def residuals(values):
            return f"{values['median_px']:.2f} / {values['p95_px']:.2f}"

        row(0, cells)
        from .lab_trial_view import display_views
        views = display_views(self.project, len(candidate.quality))
        for i, (name, metrics) in enumerate(candidate.quality.items(), 1):
            paired = compared.get(name, {})
            cells = [views[i - 1], str(paired.get("count", metrics["count"]))]
            if board:
                cells.append(f"{board[name]['rms_px']:.2f} px")
            if paired:
                cells.append(residuals(paired["reference"]))
            cells += [residuals(paired.get("candidate", metrics)), f"{metrics['lens_z_m']:.2f} m"]
            row(i, cells)
        message = "请用独立实测高度核对尺度与地面。应用候选会采用新坐标系。"
        if comp.get("unavailable"):
            message = "无法对照 · " + comp["unavailable"] + "\n" + message
        self.disclaimer.setText(message)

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
            self.status.setText("已应用 Calib_kineo.toml。请在「分析」勾选「重新计算全部步骤」再分析。")

    def start(self):
        try:
            options = bridge.KineoOptions(
                float(self.distance.text().strip() or "0"),
                self.intrinsics.currentData(),
                self.poses.currentData(),
                self.reference.currentData(),
                self.board_reader() if self.intrinsics.currentData() == "board" else None,
            )
        except ValueError:
            self.status.setText("请填写大于零的实测直线距离，单位为米。")
            return
        self._launch(lambda log: bridge.calibrate(self.project, options, log, self._stop), "准备标定…")

    def apply(self):
        if self._candidate is None or not confirm(
            self,
            "应用候选标定",
            "将启用 Calib_kineo.toml 和去畸变。新坐标系可能改变原点、地面和轴向。请核对机位、实测间距和同步，先保存其他修改。应用后请在「分析」勾选「重新计算全部步骤」。",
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
        self.status.setText("已恢复应用前的参数与配置。若使用过新标定，请重新计算三维结果。")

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
