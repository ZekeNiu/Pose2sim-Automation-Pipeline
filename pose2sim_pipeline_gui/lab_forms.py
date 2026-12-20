"""Editable Chinese calibration and analysis controls; retain unknown upstream fields."""

from dataclasses import replace
import math

from PySide6.QtWidgets import QTextEdit, QStackedWidget

from .config_builder import EXTERNAL_CALIBRATION_FORMAT_OPTIONS, parse_scene_points
from .models import PipelineSettings
from .lab_ui import help_btn, btn, box, check, col, combo, edit, form, label, line, note, scroll, tabs
from .checkerboard import generate_checkerboard


def numbers(value, *, positive=False, integer=False):
    items = value.strip().replace("，", ",").split(",") if value.strip() else []
    try:
        out = [int(x) if integer else float(x) for x in items]
    except ValueError:
        raise ValueError("请填写数字，多个值用逗号分隔。") from None
    if not all(math.isfinite(x) and (not positive or x > 0) for x in out):
        raise ValueError("数值不在有效范围内。")
    return out


def scalar(w):
    values = numbers(w.text(), positive=True)
    if len(values) != 1:
        raise ValueError("请填写一个大于零的数。")
    return values[0]


def pick(box_, value):
    i = box_.findData(value)
    if i < 0:
        box_.addItem(str(value), value)
        i = box_.count() - 1
    box_.setCurrentIndex(i)


def join(values):
    return ", ".join(f"{x:g}" for x in values)


class Setup:
    def __init__(self, host):
        self.host = host
        self.settings = PipelineSettings("default")
        self.charuco = combo([("普通棋盘格", "chess"), ("ChArUco", "charuco")])
        self.board = combo([("普通棋盘格", "chess"), ("静态 ChArUco", "charuco")])
        self.position = combo([("水平 · 地面", "horizontal"), ("垂直 · 墙面", "vertical")])
        self.i_size, self.e_size = edit(), edit()
        self.i_count, self.e_count = edit(), edit()
        self.ir, self.er = (
            combo([(f"{n} × {n}", n) for n in range(4, 8)]),
            combo([(f"{n} × {n}", n) for n in range(4, 8)]),
        )
        self.points = QTextEdit()
        self.points.setAcceptRichText(False)
        self.points.setMinimumHeight(150)
        self.ext = combo(list(EXTERNAL_CALIBRATION_FORMAT_OPTIONS.items()))
        self.summary = note("")
        form_i = col(
            box(
                label("镜头内参", "heading"),
                help_btn(
                    host,
                    "拍摄镜头内参",
                    "每个镜头单独拍摄标定板，让它覆盖画面中心与四角，并改变角度。保持正式采集时使用的焦距、方向和分辨率。\n\n打印使用 100% 原始尺寸，量取方格边长后再填写。角点数按内角点的行、列计，不含边界。\n\n若改用人体运动求外参，每个机位请导入一段包含至少 10 幅不同清晰板面的视频，再到「人体运动 · Kineo」选择「标定板录像」。无需导入右侧外参资料。",
                ),
                None,
            ),
            form(
                ("标定板", self.charuco),
                ("内角点 · 行，列", self.i_count),
                ("方格边长 · mm", self.i_size),
                ("标记编码", self.ir),
            ),
            box(
                btn("导入内参资料", lambda: host.media("intrinsics"), "folder"),
                btn("制作 A4", lambda: self.print_board(True)),
                None,
            ),
            None,
            gap=14,
        )
        self.charuco.currentIndexChanged.connect(
            lambda: self.ir.setEnabled(self.charuco.currentData() == "charuco")
        )
        self.board.currentIndexChanged.connect(
            lambda: self.er.setEnabled(self.board.currentData() == "charuco")
        )
        self.method = combo([("已知场景点", "scene"), ("静态标定板", "board")])
        self.method_pages = QStackedWidget()
        self.method_pages.addWidget(
            col(
                note("每行填写 X, Y, Z，单位米。按编号逐个实测，示例值需替换。"),
                self.points,
                btn("导入外参照片或录像", lambda: host.media("extrinsics"), "folder"),
            )
        )
        self.method_pages.addWidget(
            col(
                form(
                    ("标定板", self.board),
                    ("内角点 · 行，列", self.e_count),
                    ("方格边长 · mm", self.e_size),
                    ("标记编码", self.er),
                    ("放置方向", self.position),
                ),
                box(
                    btn("导入外参资料", lambda: host.media("extrinsics"), "folder"),
                    btn("制作 A3", lambda: self.print_board(False)),
                    None,
                ),
                None,
            )
        )
        self.method.currentIndexChanged.connect(self.method_pages.setCurrentIndex)
        form_e = col(
            box(
                label("机位外参", "heading"),
                help_btn(
                    host,
                    "确定机位相对位置",
                    "所有机位同时拍到同一块静止标定板或同一组已知场景点。机位顺序须与正式录像一致。移动相机后重新校准。\n\n官方识别窗口中 Y 接受、N 跳过、C 手动点选、H 标记不可见点。",
                ),
                None,
            ),
            self.method,
            self.method_pages,
            None,
            gap=14,
        )
        self.cal_pages = QStackedWidget()
        self.calibrate_btn = btn("保存并校准", host.calibrate, "cal", True)
        self.cal_pages.addWidget(
            scroll(
                col(
                    box((form_i, 1), line(True), (form_e, 1), gap=29),
                    line(),
                    box(self.summary, None, self.calibrate_btn),
                    None,
                    gap=16,
                    margins=(1, 9, 13, 8),
                )
            )
        )
        self.caliscope_actions = col(
            box(
                label("Caliscope 工作区", "heading"),
                help_btn(
                    host,
                    "使用 Caliscope",
                    "按相同机位顺序导入内参、外参和正式视频。完成 Cameras 与 Capture Volume 校准后回到这里接收结果。",
                ),
                None,
            ),
            box(
                btn("准备并打开 Caliscope", host.caliscope_open), btn("接收校准结果", host.caliscope_take), None
            ),
            gap=14,
        )
        self.external_import = btn("导入外部校准文件", lambda: host.media("external"), "folder")
        self.cal_pages.addWidget(
            scroll(
                col(
                    label("外部校准来源", "heading"),
                    self.ext,
                    box(self.external_import, None),
                    self.caliscope_actions,
                    None,
                    gap=18,
                    margins=(0, 12, 16, 0),
                )
            )
        )
        self.ext.currentIndexChanged.connect(self.external_changed)
        self.kineo_holder = col()
        self.cal_pages.addWidget(scroll(self.kineo_holder))
        self.cal_tabs, self.cal_choices = tabs(["标定板与场景", "外部参数", "人体运动 · Kineo"], self.cal_index)
        # The selected tab uses a heavier font and a border. Reserve space
        # across checked states to avoid clipping the Latin suffix on Windows.
        for tab in self.cal_choices:
            tab.setMinimumWidth(tab.fontMetrics().horizontalAdvance(tab.text()) + 38)
        self.history_btn = btn("校准历史", host.cal_history)
        methods = help_btn(
            host,
            "如何选择校准来源",
            "每台相机都需要内参和外参。内参描述镜头成像和畸变，外参描述相机在空间中的位置和方向。\n\n"
            "- **标定板与场景**　用标定板估计内参，再用实测场景点或静止标定板求外参，适合需要保留实测地面和原点的测试。\n"
            "- **外部参数**　导入已有相机参数或接收 Caliscope 结果。\n"
            "- **人体运动 · Kineo**　利用多机位下的同一人运动估计外参。可以沿用已有内参，也可以只导入标定板内参录像，再用人体运动完成外参标定。\n\n"
            "多种来源可以分工。项目同时使用一套完整相机参数，候选结果经确认后才应用。",
        )
        self.calibration = col(box(self.cal_tabs, methods, None, self.history_btn), (self.cal_pages, 1), gap=18)
        self.kineo = None
        self.build_parameters()
        self.external_changed()

    def external_changed(self):
        caliscope = self.ext.currentData() == "caliscope"
        self.external_import.setVisible(not caliscope)
        self.caliscope_actions.setVisible(caliscope)

    def cal_index(self, i):
        if i == 2:
            if not self.host.workspace:
                self.cal_choices[self.cal_pages.currentIndex()].setChecked(True)
                raise ValueError("请先创建或选择项目。")
            if self.kineo is None:
                from .kineo_ui import KineoPanel

                self.kineo = KineoPanel(self.host.workspace.project_dir, board_reader=self.board_settings)
                self.kineo_holder.layout().addWidget(self.kineo)
                self.kineo.applied.connect(self.host.reload_kineo)
                self.kineo.busyChanged.connect(self.host.set_busy)
            self.kineo.set_project(self.host.workspace.project_dir)
        self.cal_pages.setCurrentIndex(i)

    def board_settings(self):
        from .kineo_board import BoardSettings

        return BoardSettings(
            self.charuco.currentData(),
            self.dimensions(self.i_count),
            scalar(self.i_size),
            self.ir.currentData(),
        )

    def print_board(self, intrinsic):
        res = self.ir if intrinsic else self.er
        kind = self.charuco if intrinsic else self.board
        corners = self.dimensions(self.i_count if intrinsic else self.e_count)
        _, pdf = generate_checkerboard(
            corners,
            scalar(self.i_size if intrinsic else self.e_size),
            page_size="A4" if intrinsic else "A3",
            purpose="intrinsic" if intrinsic else "extrinsic",
            marker_resolution=res.currentData() if kind.currentData() == "charuco" else None,
        )
        self.host.open_path(pdf)

    def build_parameters(self):
        host = self.host
        self.multi = check("同时分析多人")
        self.height = edit("", "自动估计")
        self.mass = edit("", "公斤")
        self.frame_start, self.frame_end = edit("", "起始帧"), edit("", "结束帧")
        self.pose = combo(
            [
                ("身体和足部", "Body_with_feet"),
                ("下肢", "Lower_body"),
                ("身体 17 点", "Body"),
                ("全身和手腕", "Whole_body_wrist"),
                ("全身", "Whole_body"),
            ]
        )
        self.speed = combo([("平衡", "balanced"), ("速度优先", "fast"), ("精度优先", "accurate")])
        self.sync = edit("", "自动，或每机位一个时间")
        self.range = edit()
        self.skip = check("设备已硬同步，跳过同步")
        self.manual = check("使用官方窗口手动选人和同步")
        self.augment = check("标记点增强")
        self.sym = check("左右对称")
        self.save_overlay = check("保存检测视频")
        self.feet = check("足部贴地修正")
        self.simple = check("简化 OpenSim 模型")
        self.cutoff = edit()
        self.default_height = edit()
        self.trim = edit()
        self.large = edit()
        self.tracker = combo([(s, s) for s in ("sports2d", "deepsort")])
        self.key = combo([("颈部", "Neck"), ("髋部", "Hip"), ("右肩", "RShoulder"), ("左肩", "LShoulder")])
        first = col(
            box(
                label("受试者与动作", "heading"),
                help_btn(
                    host,
                    "身高、体重与帧范围",
                    "多人时身高和体重按同一顺序填写，用逗号分隔。两端帧号一起留空可分析整段录像。请按实际情况核对体重。",
                ),
                None,
            ),
            self.multi,
            form(
                ("身高 · m", self.height),
                ("体重 · kg", self.mass),
                ("分析帧范围", box(self.frame_start, self.frame_end)),
                ("姿态模型", self.pose),
                ("推理模式", self.speed),
            ),
            self.save_overlay,
            None,
            gap=15,
        )
        second = col(
            box(
                label("同步与重建", "heading"),
                help_btn(
                    host,
                    "多机位同步",
                    "只有设备确实硬同步时才跳过动作同步。可在同步事件处填写各机位共同拍到的明显动作的时刻，用逗号分隔。若自动匹配困难，可在官方窗口手动选人和核对事件。",
                ),
                None,
            ),
            self.skip,
            self.manual,
            form(
                ("同步事件 · s", self.sync),
                ("搜索范围 · s", self.range),
                ("跟踪点", self.key),
                ("低通截止 · Hz", self.cutoff),
            ),
            box(self.augment, self.sym, None),
            box(self.simple, self.feet, None),
            None,
            gap=15,
        )
        self.params = scroll(
            col(
                box((first, 1), line(True), (second, 1), gap=26),
                line(),
                label("高级选项", "heading"),
                box(
                    (form(("默认身高 · m", self.default_height), ("跟踪方式", self.tracker)), 1),
                    (form(("髋膝角阈值 · °", self.large), ("剔除极值 · %", self.trim)), 1),
                    gap=30,
                ),
                box(None, btn("查看配置差异", host.diff), btn("保存设置", host.save_settings, "save", True)),
                None,
                gap=17,
                margins=(0, 6, 16, 14),
            )
        )

    def load(self, s):
        self.settings = s
        self.multi.setChecked(s.multi_person)
        self.height.setText(
            join(s.participant_heights_m or ([s.participant_height_m] if s.participant_height_m else []))
        )
        self.mass.setText(join(s.participant_masses_kg or [s.participant_mass_kg]))
        self.sync.setText(join(s.sync_times_seconds))
        self.frame_start.setText("" if s.frame_start is None else str(s.frame_start))
        self.frame_end.setText("" if s.frame_end is None else str(s.frame_end))
        for w, v in [
            (self.pose, s.pose_model),
            (self.speed, s.speed_preset),
            (self.key, s.tracked_keypoint),
            (self.tracker, s.tracking_mode),
            (self.charuco, s.intrinsics_board_type),
            (self.board, s.extrinsics_board_type),
            (self.ir, s.intrinsic_resolution),
            (self.er, s.extrinsic_resolution),
            (self.position, s.extrinsics_board_position),
            (self.ext, s.external_calibration_format),
            (self.method, "board" if s.calibration_mode == "board" else "scene"),
        ]:
            pick(w, v)
        self.ir.setEnabled(self.charuco.currentData() == "charuco")
        self.er.setEnabled(self.board.currentData() == "charuco")
        for w, v in [
            (self.range, s.sync_search_range_seconds),
            (self.cutoff, s.filter_cutoff_hz),
            (self.default_height, s.default_height_m),
            (self.trim, s.trimmed_extrema_percent),
            (self.large, s.large_hip_knee_angles),
            (self.i_size, s.intrinsics_square_size_mm),
            (self.e_size, s.extrinsics_square_size_mm),
        ]:
            w.setText(str(v))
        self.i_count.setText(join(s.intrinsics_inner_corners))
        self.e_count.setText(join(s.extrinsics_inner_corners))
        self.points.setText("\n".join(join(v) for v in parse_scene_points(s.scene_points_text)))
        for w, v in [
            (self.skip, s.skip_synchronization),
            (self.manual, s.manual_sync_selection),
            (self.augment, s.marker_augmentation),
            (self.simple, s.use_simple_model),
            (self.save_overlay, s.save_overlay_video),
            (self.feet, s.feet_on_floor),
            (self.sym, s.right_left_symmetry),
        ]:
            w.setChecked(v)
        i = int(s.calibration_mode == "convert")
        self.cal_choices[i].setChecked(True)
        self.cal_pages.setCurrentIndex(i)
        self.external_changed()
        try:
            self.initial = self.read()
        except ValueError:
            self.initial = None

    @staticmethod
    def dimensions(w):
        dims = numbers(w.text(), positive=True, integer=True)
        if len(dims) != 2 or min(dims) < 2 or max(dims) > 30:
            raise ValueError("请依次填写 2 至 30 之间的行数和列数。")
        return tuple(dims)

    def read(self):
        height = numbers(self.height.text(), positive=True)
        mass = numbers(self.mass.text(), positive=True)
        if not mass or (not self.multi.isChecked() and (len(mass) != 1 or len(height) > 1)):
            raise ValueError("请核对人数、身高和体重。")
        if self.multi.isChecked() and len(height) > 1 and len(mass) > 1 and len(height) != len(mass):
            raise ValueError("多人身高和体重数量不一致。")
        starts = numbers(self.frame_start.text(), integer=True)
        ends = numbers(self.frame_end.text(), integer=True)
        if len(starts) != len(ends) or len(starts) > 1 or (starts and (starts[0] < 0 or starts[0] >= ends[0])):
            raise ValueError("请同时填写有效的起始和结束帧，或同时留空。")
        mode = (
            self.method.currentData()
            if self.cal_pages.currentIndex() == 0
            else ("convert" if self.cal_pages.currentIndex() == 1 else self.settings.calibration_mode)
        )
        if not 0 < scalar(self.trim) <= 100:
            raise ValueError("剔除极值百分比必须在 0 至 100 之间。")
        s = replace(
            self.settings,
            multi_person=self.multi.isChecked(),
            participant_height_m=height[0] if height else None,
            participant_heights_m=height,
            participant_mass_kg=mass[0],
            participant_masses_kg=mass,
            frame_start=starts[0] if starts else None,
            frame_end=ends[0] if ends else None,
            pose_model=self.pose.currentData(),
            speed_preset=self.speed.currentData(),
            sync_times_seconds=numbers(self.sync.text()),
            sync_search_range_seconds=scalar(self.range),
            manual_sync_selection=self.manual.isChecked(),
            skip_synchronization=self.skip.isChecked(),
            marker_augmentation=self.augment.isChecked(),
            feet_on_floor=self.feet.isChecked(),
            right_left_symmetry=self.sym.isChecked(),
            use_simple_model=self.simple.isChecked(),
            save_overlay_video=self.save_overlay.isChecked(),
            default_height_m=scalar(self.default_height),
            large_hip_knee_angles=scalar(self.large),
            tracking_mode=self.tracker.currentData(),
            tracked_keypoint=self.key.currentData(),
            filter_cutoff_hz=scalar(self.cutoff),
            trimmed_extrema_percent=scalar(self.trim),
            intrinsics_board_type=self.charuco.currentData(),
            extrinsics_board_type=self.board.currentData(),
            intrinsic_resolution=self.ir.currentData(),
            extrinsic_resolution=self.er.currentData(),
            intrinsics_inner_corners=self.dimensions(self.i_count),
            extrinsics_inner_corners=self.dimensions(self.e_count),
            intrinsics_square_size_mm=scalar(self.i_size),
            extrinsics_square_size_mm=scalar(self.e_size),
            extrinsics_board_position=self.position.currentData(),
            scene_points_text=self.points.toPlainText().strip(),
            calibration_mode=mode,
            external_calibration_format=self.ext.currentData(),
        )
        fields = (
            "intrinsics_board_type",
            "extrinsics_board_type",
            "intrinsic_resolution",
            "extrinsic_resolution",
            "intrinsics_inner_corners",
            "extrinsics_inner_corners",
        )
        s.edit_board = any(getattr(self.settings, k) != getattr(s, k) for k in fields)
        return s
