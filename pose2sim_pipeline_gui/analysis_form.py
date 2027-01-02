"""Analysis editor. Keep inactive imported fields and custom settings intact."""

from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtWidgets import QLabel, QSizePolicy, QStackedWidget
from PySide6.QtCore import QSignalBlocker

from .models import PipelineSettings
from .analysis_options import MODEL_NAMES, POINT_NAMES, PRESETS, association_points, model_family, supports_mirror_pose
from .lab_ui import box, btn, check, col, combo, edit, form, label, line, note, tabs


def _select(widget, data, fallback="原配置"):
    index = widget.findData(data)
    if index < 0:
        widget.addItem(fallback, data)
        index = widget.count() - 1
    widget.setCurrentIndex(index)


def _show_row(form_widget, field, show):
    form_widget.layout().setRowVisible(field, bool(show))


def _pair(left, right):
    row = box((left, 1), line(True), (right, 1), gap=24)
    row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Maximum)
    return row


def _integer(value):
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


_FILTERS = [("巴特沃斯", "butterworth"), ("最小化加速度", "acc_minimizing")]


class _OptionsStack(QStackedWidget):
    """Hidden filter rows should not push the current tab's run options off-screen."""

    def __init__(self):
        super().__init__()
        self.currentChanged.connect(self.updateGeometry)

    def sizeHint(self):
        current = self.currentWidget()
        return current.sizeHint() if current is not None else super().sizeHint()

    def minimumSizeHint(self):
        current = self.currentWidget()
        return current.minimumSizeHint() if current is not None else super().minimumSizeHint()


class AnalysisEditor:
    def uses_motion_sync(self):
        return not (
            self._only_2d
            or self._synchronized
            or self._needs_timing
            or self._associated
            or self._single
            or self._batch
            or self.skip.isChecked()
        )

    def option_help(self, key):
        from .analysis_help import option_help

        return option_help(self, key)

    def build_parameters(self):
        self._loading = True
        self._synchronized = self._reviewed = self._only_2d = False
        self._needs_timing = self._batch = self._associated = self._single = False
        self._saved_skip = False
        self.multi = check("同时分析多人")
        self.height = edit("", "留空自动估计")
        self.mass = edit("", "实测体重")
        self.frame_start = edit("", "起始帧")
        self.frame_end = edit("", "截止帧")
        self.frame_start.setToolTip("从第 0 帧开始编号，包含起始帧")
        self.frame_end.setToolTip("不包含截止帧")
        self.pose = combo([(v, k) for k, v in MODEL_NAMES.items()])
        self.speed = combo([("平衡", "balanced"), ("速度优先", "fast"), ("精度优先", "accurate")])
        self.sync = edit("", "留空搜索全段")
        self.skip = check("已硬件同步")
        self.manual = check("选人和同步点")
        self.save_overlay = check("保存识别视频")
        self.mirror_pose = check("镜像融合")
        self.alignment = combo([("原帧配对", "original"), ("自动选择", "auto"), ("线性插值", "linear")])
        self.alignment.setAccessibleName("对齐方法")
        self.augment = check("增强标记点")
        self.sym = check("左右对称缩放")
        self.feet = check("整体平移至地面")
        self.simple = check("简化肌骨模型")
        self.outliers = check("剔除异常点")
        self.filter_xyz = check("三维坐标滤波")
        self.filter_ik = check("关节角度滤波")
        self.rectify = check("去除镜头畸变")
        self.lr_swap = check("尝试纠正左右颠倒")
        self.key = combo([])
        self.tracker = combo([("运动轨迹", "sports2d")])
        self.filter_kind = combo(_FILTERS)
        self.ik_kind = combo(_FILTERS[::-1])
        self.interpolation = combo([("线性", "linear"), ("三次", "cubic"), ("不插补", "none")])
        self.gap_fill = combo([("沿用相邻值", "last_value"), ("保留缺失", "nan"), ("填零", "zeros")])
        self.sync_points = combo(
            [
                ("全部关节", "all"),
                ("双髋与双膝", "legs"),
                ("双腕", "wrists"),
                ("左侧", "left"),
                ("右侧", "right"),
            ]
        )
        self._numeric = {}
        self._field_names = {}

        def field(name, attr, title, integer=False):
            w = edit()
            w.setAccessibleName(title)
            self._numeric[attr] = w, title, integer, name
            self._field_names[name] = attr
            setattr(self, name, w)

        field("range", "sync_search_range_seconds", "搜索半径")
        field("interval", "detection_interval", "人体检测间隔", True)
        field("min_pose", "pose_confidence", "人体平均置信度")
        field("min_sync", "sync_confidence", "同步点置信度")
        field("sync_hz", "sync_cutoff_hz", "同步截止频率", True)
        field("min_assoc", "association_confidence", "匹配点置信度")
        field("assoc_px", "association_reprojection_px", "匹配重投影误差上限")
        field("min_recon", "triangulation_confidence", "重建点置信度")
        field("recon_px", "triangulation_reprojection_px", "重建重投影误差上限")
        field("cameras", "min_cameras", "最少机位", True)
        field("gap", "max_gap_frames", "最大插补帧数", True)
        field("cutoff", "filter_cutoff_hz", "巴特沃斯截止频率", True)
        field("order", "filter_order", "双向总阶数", True)
        field("acc_cutoff", "acceleration_cutoff_hz", "加速度平滑截止频率")
        field("default_height", "default_height_m", "备用身高")
        field("large", "large_hip_knee_angles", "缩放选帧屈曲角")
        field("trim", "trimmed_extrema_percent", "两端剔除比例")

        def option_rows(*items):
            widget = form(
                *[(box(label(title), self.option_help(key), gap=3), field) for title, field, key in items]
            )
            widget.layout().setHorizontalSpacing(12)
            return widget

        def toggle(key):
            return box(getattr(self, key), self.option_help(key), None, gap=3)

        self.subject = option_rows(
            ("身高 · m", self.height, "height"),
            ("体重 · kg", self.mass, "mass"),
            ("分析帧范围", box((self.frame_start, 1), (self.frame_end, 1)), "frame"),
        )
        self.multi_row = toggle("multi")
        first = col(label("受试者与范围", "heading"), self.subject, self.multi_row, None, gap=12)
        self.pose_form = option_rows(
            ("姿态模型", self.pose, "pose"),
            ("推理模式", self.speed, "speed"),
            ("对齐方法", self.alignment, "alignment"),
            ("同步事件 · s", self.sync, "sync"),
        )
        self.mirror_row = toggle("mirror_pose")
        self.pose_form.layout().insertRow(2, self.mirror_row)
        self.sync_state = label("", "status", True)
        self.sync_note = box((self.sync_state, 1), self.option_help("timing"), gap=3)
        self.review_note = box(label("沿用已校对的二维姿态", "status"), self.option_help("review"), None, gap=3)
        self.manual_row = toggle("manual")
        self.sync_buttons = box(self.skip, self.option_help("skip"), 8, self.manual_row, None, gap=3)
        self.identify_heading = label("识别与同步", "heading")
        second = col(
            self.identify_heading,
            self.review_note,
            self.pose_form,
            self.sync_buttons,
            self.sync_note,
            None,
            gap=12,
        )
        self.model_warning = note("")
        self.model_warning.hide()
        self.sync_detail = option_rows(
            ("同步关节", self.sync_points, "sync_points"),
            ("搜索范围 · ±s", self.range, "range"),
            ("关节置信度", self.min_sync, "min_sync"),
            ("低通截止 · Hz", self.sync_hz, "sync_hz"),
        )
        self.detector_form = option_rows(
            ("检测间隔 · 帧", self.interval, "interval"),
            ("平均置信度", self.min_pose, "min_pose"),
            ("人体跟踪", self.tracker, "tracker"),
        )
        self.detector_title = label("人体识别", "heading")
        self.sync_title = label("动作同步", "heading")
        self.detector_column = col(self.detector_title, self.detector_form, toggle("save_overlay"), None)
        self.sync_column = col(self.sync_title, self.sync_detail, None)
        self.detector_line = line(True)
        detection = box((self.detector_column, 1), self.detector_line, (self.sync_column, 1), gap=24)
        self.match_form = option_rows(
            ("匹配关节", self.key, "key"),
            ("关节置信度", self.min_assoc, "min_assoc"),
            ("误差上限 · px", self.assoc_px, "assoc_px"),
        )
        self.multi_note = note("多人使用多个关节来匹配各机位中的同一个人。")
        self.match_title = label("人物匹配", "heading")
        self.recon_form = option_rows(
            ("最少机位", self.cameras, "cameras"),
            ("关节置信度", self.min_recon, "min_recon"),
            ("误差上限 · px", self.recon_px, "recon_px"),
        )
        reconstruction = _pair(
            col(self.match_title, self.match_form, self.multi_note, toggle("rectify"), None),
            col(label("关节重建", "heading"), self.recon_form, toggle("lr_swap"), None),
        )
        self.gap_form = option_rows(
            ("短缺口", self.interpolation, "interpolation"),
            ("最多插补 · 帧", self.gap, "gap"),
            ("其余缺口", self.gap_fill, "gap_fill"),
        )
        self.hz_form = option_rows(
            ("巴特沃斯 · Hz", self.cutoff, "cutoff"),
            ("双向总阶数", self.order, "order"),
            ("加速度平滑 · Hz", self.acc_cutoff, "acc_cutoff"),
        )
        filtering = _pair(
            col(label("缺失与异常", "heading"), self.gap_form, toggle("outliers"), None),
            col(
                label("坐标与角度", "heading"),
                box(toggle("filter_xyz"), (self.filter_kind, 1), gap=6),
                box(toggle("filter_ik"), (self.ik_kind, 1), gap=6),
                self.hz_form,
                None,
            ),
        )
        self.scale_form = option_rows(
            ("备用身高 · m", self.default_height, "default_height"),
            ("屈曲角上限 · °", self.large, "large"),
            ("两端共剔除 · %", self.trim, "trim"),
        )
        self.legacy_note = note("旧配置按比例读取，请核对剔除百分比。")
        self.feet_row = toggle("feet")
        self.augment_row = toggle("augment")
        scaling = _pair(
            col(label("体段缩放", "heading"), self.scale_form, toggle("sym"), self.legacy_note, None),
            col(label("逆运动学", "heading"), self.augment_row, self.feet_row, toggle("simple"), None, gap=13),
        )
        self.pages = _OptionsStack()
        for page in (detection, reconstruction, filtering, scaling):
            self.pages.addWidget(page)
        self.nav, self.section_buttons = tabs(
            ["识别与同步", "三维重建", "插补与滤波", "肌骨模型"], self.pages.setCurrentIndex
        )
        self.more = btn("高级设置", None, "tune", kind="flat")
        self.more.setCheckable(True)
        self.details = col(self.pages, gap=8)
        self.details.hide()
        self.nav.hide()
        self.more.toggled.connect(self.details.setVisible)
        self.more.toggled.connect(self.adjust_options)
        self.restore = btn("恢复推荐值", self._toggle_defaults, kind="flat")
        self.restore.setToolTip("保留受试者信息、分析范围、同步方式和时间、镜头校正设置")
        self._previous = None
        self._applying = False
        self.batch_note = note("批量分析沿用各试次的原配置。要调整参数，请打开对应试次。")
        self.batch_note.hide()
        self.edit_area = col(
            _pair(first, second),
            self.model_warning,
            box(self.more, self.nav, None, box(self.restore, self.option_help("restore"), gap=0), gap=8),
            self.details,
            gap=12,
        )
        self.params = col(self.batch_note, self.edit_area, None, gap=0)
        self._checks = {
            "multi_person": self.multi,
            "manual_sync_selection": self.manual,
            "save_overlay_video": self.save_overlay,
            "mirror_pose": self.mirror_pose,
            "marker_augmentation": self.augment,
            "feet_on_floor": self.feet,
            "right_left_symmetry": self.sym,
            "use_simple_model": self.simple,
            "filter_enabled": self.filter_xyz,
            "reject_outliers": self.outliers,
            "filter_ik": self.filter_ik,
            "undistort_points": self.rectify,
            "handle_lr_swap": self.lr_swap,
        }
        self._combos = {
            "pose_model": self.pose,
            "speed_preset": self.speed,
            "tracking_mode": self.tracker,
            "filter_type": self.filter_kind,
            "ik_filter_type": self.ik_kind,
            "interpolation": self.interpolation,
            "fill_large_gaps": self.gap_fill,
        }
        for ctrl in (self.multi, self.skip, self.manual, self.filter_xyz, self.filter_ik, self.augment):
            ctrl.toggled.connect(self.adjust_options)
        for ctrl in (self.filter_kind, self.ik_kind, self.interpolation, self.key):
            ctrl.currentIndexChanged.connect(self.adjust_options)
        self.speed.currentIndexChanged.connect(self._change_preset)
        self.pose.currentIndexChanged.connect(self._change_model)
        self.sync.textChanged.connect(self.adjust_options)
        self.height.textChanged.connect(self.adjust_options)
        self._setup_recommendations()
        self._loading = False
        self.adjust_options()

    def _setup_recommendations(self):
        defaults = PipelineSettings("settings")
        self._default_values = {name: getattr(defaults, key) for name, key in self._field_names.items()}
        by_widget = {**self._checks, **self._combos}
        for key, widget in by_widget.items():
            name = next(name for name, obj in vars(self).items() if obj is widget)
            self._default_values[name] = getattr(defaults, key)
        self._default_values.update(sync_points="all", key="Neck", alignment="original")
        for key in self._default_values:
            widget = getattr(self, key)
            if key in self._field_names:
                widget.textChanged.connect(self._forget_undo)
            elif hasattr(widget, "isChecked"):
                widget.toggled.connect(self._forget_undo)
            else:
                widget.currentIndexChanged.connect(self._forget_undo)
        self.skip.toggled.connect(self._forget_undo)
        self.sync.textChanged.connect(self._forget_undo)
        self.height.textChanged.connect(self._forget_undo)

    def _forget_undo(self):
        if not self._applying and self._previous is not None:
            self._previous = None
            self.restore.setText("恢复推荐值")

    def recommended_match_name(self):
        return POINT_NAMES[association_points(self.pose.currentData())[0]]

    def recommendation(self, key):
        if key not in self._recommended:
            return None
        if key == "key":
            return association_points(self.pose.currentData())[0]
        if key == "interval":
            return PRESETS.get(self.speed.currentData(), (None, 4))[1]
        return self._default_values[key]

    def _snapshot(self):
        values = {}
        for key in self._default_values:
            field = getattr(self, key)
            if key in self._field_names:
                values[key] = field.text()
            elif hasattr(field, "isChecked"):
                values[key] = field.isChecked()
            else:
                values[key] = field.currentData()
        return values

    def _restore_value(self, key, value):
        widget = getattr(self, key)
        if key in self._field_names:
            widget.setText(_integer(value))
        elif hasattr(widget, "setChecked"):
            widget.setChecked(value)
        elif key == "key":
            self._set_keys(value, preserve=True)
        else:
            _select(widget, value)

    def restore_recommendations(self, key=None):
        """Only edit the form. An immediate undo restores even uncommitted text."""
        before = self._snapshot()
        self._applying = True
        try:
            if key is None:
                # A model change updates the allowed matching points and the
                # detector interval. Apply dependent defaults afterwards.
                for name in (
                    "pose",
                    "speed",
                    "interpolation",
                    "filter_xyz",
                    "filter_ik",
                    "augment",
                    "filter_kind",
                ):
                    if name in self._recommended:
                        self._restore_value(name, self.recommendation(name))
                for name in self._default_values:
                    if name in self._recommended:
                        self._restore_value(name, self.recommendation(name))
            elif self.recommendation(key) is not None:
                self._restore_value(key, self.recommendation(key))
            self.adjust_options()
        finally:
            self._applying = False
        if self._snapshot() != before:
            self._previous = before
            self.restore.setText("撤销恢复")

    def _toggle_defaults(self):
        if self._previous is None:
            self.restore_recommendations()
            return
        before = self._previous
        self._applying = True
        try:
            for key in ("pose", "speed"):
                self._restore_value(key, before[key])
            for key, value in before.items():
                self._restore_value(key, value)
            self.adjust_options()
        finally:
            self._applying = False
            self._forget_undo()

    def _change_preset(self):
        if self._loading:
            return
        preset = self.speed.currentData()
        self.interval.setText(
            str(PRESETS[preset][1] if preset in PRESETS else self.settings.detection_interval or 4)
        )
        self.adjust_options()

    def _change_model(self):
        if self._loading:
            return
        self._set_keys(self.key.currentData(), preserve=False)
        self.adjust_options()

    def _set_keys(self, key, *, preserve):
        choices = association_points(self.pose.currentData())
        with QSignalBlocker(self.key):
            self.key.clear()
            for point in choices:
                self.key.addItem(POINT_NAMES[point], point)
            if key in choices or preserve:
                _select(self.key, key, POINT_NAMES.get(key, key))
        lower = model_family(self.pose.currentData()) == "Lower_body"
        self.sync_points.view().setRowHidden(2, lower)
        if not preserve and self.sync_points.currentIndex() == 2 and lower:
            self.sync_points.setCurrentIndex(0)

    def set_analysis_context(
        self, videos, *, reviewed=False, batch=False, only_2d=False, synchronized=False, needs_timing=False
    ):
        self._forget_undo()
        self._needs_timing = needs_timing
        self._only_2d, self._reviewed, self._batch = only_2d, reviewed, batch
        self.alignment.setCurrentIndex(0)
        self._associated = False
        paths = list(videos)
        self._single = len(paths) == 1
        self._only_2d = only_2d or (self._single and not reviewed)
        if reviewed and paths:
            from .pose_editor import ALIGNED, LOG

            provenance = Path(paths[0]).parent.parent / LOG
            try:
                self._associated = json.loads(provenance.read_bytes()).get("input_layer") == ALIGNED
            except (OSError, ValueError, AttributeError):
                # The revision loader reports missing or invalid provenance.
                self._associated = False
        if not self._synchronized:
            self._saved_skip = self.skip.isChecked()
        self._synchronized = synchronized
        self.skip.setChecked(synchronized or self._saved_skip)
        self.edit_area.setVisible(not batch)
        self.batch_note.setVisible(batch)
        self.adjust_options()

    def adjust_options(self):
        if self._loading:
            return
        d2, detect = self._only_2d, not self._reviewed
        timing = self._synchronized or self._needs_timing or self._associated or self._single
        sync = self.uses_motion_sync()
        matching = not (d2 or self._associated or self.multi.isChecked())
        manual = self.manual.isChecked()
        mirror = detect and supports_mirror_pose(self.pose.currentData(), self.speed.currentData())
        _show_row(self.pose_form, self.mirror_row, mirror)
        self.mirror_pose.setEnabled(mirror)
        align = (detect and (self._synchronized or self._needs_timing) and not d2 and not self._batch
                 and not self.multi.isChecked() and model_family(self.pose.currentData()) == "Body_with_feet")
        _show_row(self.pose_form, self.alignment, align)
        self.alignment.setEnabled(align)
        self.identify_heading.setText("识别与同步" if detect and (sync or align) else "姿态识别" if detect else "校对结果")
        self.review_note.setVisible(not detect)
        self.sync_buttons.setVisible(not timing and not d2)
        self.sync_state.setText(
            "已沿用校对时的帧对应和人物匹配。"
            if self._associated
            else "已按原片时间同步，无需重复匹配动作。"
            if self._synchronized
            else "开始分析时自动核对时间，必要时生成工作视频。可在「视频同步」手动选帧。"
            if self._needs_timing
            else "只有一个机位。离线三维分析至少需要两个机位。"
            if self._single
            else "取消硬件同步后可按动作同步。"
            if self.skip.isChecked()
            else "识别后，逐路选择人物和同步关节。"
            if manual
            else "识别后自动按动作同步。"
        )
        self.sync_note.setVisible(self._single or not d2)
        self.manual.setEnabled(sync)
        self.manual_row.setVisible(sync)
        self.detector_column.setVisible(detect)
        self.sync_column.setVisible(sync)
        self.detector_title.setVisible(sync)
        self.sync_title.setVisible(detect)
        self.detector_line.setVisible(detect and sync)
        self.sync_detail.setEnabled(sync)
        _show_row(self.pose_form, self.sync, sync)
        self.pose_form.layout().labelForField(self.sync).findChild(QLabel).setText(
            "初始时刻 · s" if manual else "同步事件 · s"
        )
        self.sync.setPlaceholderText("留空从中间帧开始" if manual else "留空搜索全段")
        self.sync_detail.layout().labelForField(self.sync_points).findChild(QLabel).setText(
            "预选同步关节" if manual else "同步关节"
        )
        windowed = sync and (manual or bool(self.sync.text().strip()))
        _show_row(self.sync_detail, self.range, windowed)
        self.range.setEnabled(windowed)
        self.sync_points.setEnabled(sync)
        self.detector_form.setEnabled(detect)
        _show_row(self.detector_form, self.tracker, self.tracker.count() > 1)
        self.save_overlay.setEnabled(detect)
        _show_row(self.pose_form, self.pose, detect)
        _show_row(self.pose_form, self.speed, detect)
        self.pose_form.setVisible(detect or sync)
        self.match_form.setVisible(matching)
        self.match_form.setEnabled(matching)
        self.match_title.setText("镜头校正" if self._associated else "人物匹配")
        self.multi_note.setVisible(self.multi.isChecked() and not self._associated)
        self.multi_row.setVisible(not self._associated)
        family = model_family(self.pose.currentData())
        supports_augmentation = family != "Body"
        self.augment_row.setVisible(supports_augmentation)
        self.feet_row.setVisible(supports_augmentation and self.augment.isChecked())
        self.feet.setEnabled(supports_augmentation and self.augment.isChecked())
        _show_row(self.gap_form, self.gap, self.interpolation.currentData() != "none")
        _show_row(self.scale_form, self.default_height, not self.height.text().strip() or self.multi.isChecked())
        kinds = set()
        for check_box, picker in ((self.filter_xyz, self.filter_kind), (self.filter_ik, self.ik_kind)):
            picker.setVisible(check_box.isChecked())
            picker.setEnabled(check_box.isChecked())
            if check_box.isChecked():
                kinds.add(picker.currentData())
        for field in (self.cutoff, self.order):
            _show_row(self.hz_form, field, "butterworth" in kinds)
        _show_row(self.hz_form, self.acc_cutoff, "acc_minimizing" in kinds)
        self.hz_form.setVisible(bool(kinds & {"butterworth", "acc_minimizing"}))
        self.section_buttons[0].setVisible(detect or sync)
        self.section_buttons[0].setText("识别与同步" if detect and sync else "人体识别" if detect else "动作同步")
        for tab in self.section_buttons[1:]:
            tab.setVisible(not d2)
        if d2 and detect:
            self.section_buttons[0].click()
        elif not detect and not sync and self.pages.currentIndex() == 0:
            self.section_buttons[1].click()
        self.nav.setVisible(self.more.isChecked() and not d2)
        self.more.setVisible(not d2 or detect)
        _show_row(self.subject, self.height, not d2)
        _show_row(self.subject, self.mass, not d2)
        enabled = set()
        if align:
            enabled.add("alignment")
        if detect:
            enabled.update(("pose", "speed", "interval", "min_pose", "save_overlay", "tracker"))
            if mirror:
                enabled.add("mirror_pose")
        if sync:
            enabled.update(("sync_points", "min_sync", "sync_hz"))
            if windowed:
                enabled.add("range")
        if matching:
            enabled.update(("key", "min_assoc", "assoc_px"))
        if not d2:
            enabled.update(
                (
                    "cameras",
                    "min_recon",
                    "recon_px",
                    "lr_swap",
                    "interpolation",
                    "gap_fill",
                    "outliers",
                    "filter_xyz",
                    "filter_ik",
                    "large",
                    "trim",
                    "sym",
                    "simple",
                )
            )
            if self.interpolation.currentData() != "none":
                enabled.add("gap")
            if self.filter_xyz.isChecked():
                enabled.add("filter_kind")
            if self.filter_ik.isChecked():
                enabled.add("ik_kind")
            if "butterworth" in kinds:
                enabled.update(("cutoff", "order"))
            if "acc_minimizing" in kinds:
                enabled.add("acc_cutoff")
            if supports_augmentation:
                enabled.add("augment")
                if self.augment.isChecked():
                    enabled.add("feet")
            if not self.height.text().strip() or self.multi.isChecked():
                enabled.add("default_height")
        self._recommended = enabled
        warning = {
            "Lower_body": "下肢模型不测量上身。缩放时肩部位置由髋部估计。",
            "Whole_body": "此全身模型限非商业用途。",
            "Whole_body_wrist": "此全身模型限非商业用途。",
        }.get(family, "")
        if family == "Lower_body" and d2:
            warning = ""
        if family == "Body" and not d2:
            warning = "17 点模型缺少足跟和足趾。需要下肢增强时请选择「身体和足部」。"
        if (
            matching
            and self.key.currentData() in ("Neck", "Hip", "LShoulder", "RShoulder")
            and (self.key.currentData() not in association_points(family))
        ):
            warning = (
                f"原匹配关节在当前骨架中不可用。请在「三维重建」改选{self.recommended_match_name()}等可见关节。"
            )
        self.model_warning.setText(warning)
        self.model_warning.setVisible(bool(warning))

    def load_analysis(self, s):
        from .lab_forms import join

        self._forget_undo()
        self._loading = True
        self.height.setText(
            join(s.participant_heights_m or ([s.participant_height_m] if s.participant_height_m else []))
        )
        self.mass.setText(join(s.participant_masses_kg or [s.participant_mass_kg]))
        self.sync.setText(join(s.sync_times_seconds))
        self.frame_start.setText("" if s.frame_start is None else str(s.frame_start))
        self.frame_end.setText("" if s.frame_end is None else str(s.frame_end))
        self._saved_skip = s.skip_synchronization
        self.skip.setChecked(s.skip_synchronization or self._synchronized)
        self.legacy_note.setVisible(s.legacy_trim_ratio)
        for attr, w in self._combos.items():
            initial = w.property("supportedCount")
            if initial is None:
                w.setProperty("supportedCount", w.count())
            else:
                while w.count() > initial:
                    w.removeItem(w.count() - 1)
            title = "原跟踪方式（不可用）" if w is self.tracker else "自定义"
            if w is self.pose:
                title = MODEL_NAMES.get(model_family(s.pose_model), title)
            _select(w, getattr(s, attr), title)
        for attr, w in self._checks.items():
            w.setChecked(getattr(s, attr))
        if not supports_mirror_pose(s.pose_model, s.speed_preset):
            self.mirror_pose.setChecked(False)
        for attr, (w, _, _, _) in self._numeric.items():
            value = getattr(s, attr)
            if value is None and attr == "detection_interval":
                value = PRESETS.get(s.speed_preset, ("", 4))[1]
            w.setText(_integer(value))
        self._set_keys(s.tracked_keypoint, preserve=True)
        points = s.sync_keypoints
        if self.sync_points.count() > 5:
            self.sync_points.removeItem(5)
        if points == ["RHip", "LHip", "RKnee", "LKnee"]:
            points = "legs"
        elif points == ["RWrist", "LWrist"]:
            points = "wrists"
        else:
            points = "custom" if isinstance(points, list) else points
        _select(self.sync_points, points, "自定义")
        self._loading = False
        self.adjust_options()

    def analysis_values(self):
        from .lab_forms import numbers

        data = {attr: w.currentData() for attr, w in self._combos.items()}
        data.update({attr: w.isChecked() for attr, w in self._checks.items()})
        if not supports_mirror_pose(data["pose_model"], data["speed_preset"]):
            unchanged = (data["pose_model"], data["speed_preset"]) == (
                self.settings.pose_model, self.settings.speed_preset
            )
            data["mirror_pose"] = self.settings.mirror_pose if unchanged else False
        for attr, (w, name, integer, key) in self._numeric.items():
            if key not in self._recommended:
                data[attr] = getattr(self.settings, attr)
                continue
            try:
                values = numbers(w.text(), integer=integer)
                if len(values) != 1:
                    raise ValueError
            except ValueError:
                raise ValueError(f"{name}应填写一个{'整数' if integer else '数值'}。") from None
            data[attr] = values[0]
        points = self.sync_points.currentData()
        data["sync_keypoints"] = {
            "legs": ["RHip", "LHip", "RKnee", "LKnee"],
            "wrists": ["RWrist", "LWrist"],
            "custom": self.settings.sync_keypoints,
        }.get(points, points)
        data["tracked_keypoint"] = self.key.currentData()
        data["skip_synchronization"] = self.skip.isChecked()
        data["sync_times_seconds"] = (
            numbers(self.sync.text()) if self.uses_motion_sync() else self.settings.sync_times_seconds
        )
        if self._only_2d:
            active = {
                "pose_model",
                "speed_preset",
                "tracking_mode",
                "detection_interval",
                "pose_confidence",
                "save_overlay_video",
                "mirror_pose",
                "multi_person",
                "skip_synchronization",
            }
            data = {key: value for key, value in data.items() if key in active}
        return data
