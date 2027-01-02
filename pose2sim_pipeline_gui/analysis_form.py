"""Analysis editor. Keep inactive imported fields and custom settings intact."""

from __future__ import annotations

from PySide6.QtWidgets import QSizePolicy, QStackedWidget
from PySide6.QtCore import QSignalBlocker

from .analysis_options import MODEL_NAMES, POINT_NAMES, PRESETS, association_points
from .lab_ui import box, btn, check, col, combo, edit, form, help_btn, label, line, note, tabs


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


class AnalysisEditor:
    def build_parameters(self):
        self._loading = True
        self._synchronized = self._reviewed = self._only_2d = False
        self._needs_timing = False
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

        def field(name, attr, title, integer=False):
            w = edit()
            w.setAccessibleName(title)
            self._numeric[attr] = w, title, integer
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

        def heading(title, info):
            return box(
                title if not isinstance(title, str) else label(title, "heading"),
                help_btn(self.host, title if isinstance(title, str) else title.text(), info),
                None,
            )

        self.subject = form(
            ("身高 · m", self.height),
            ("体重 · kg", self.mass),
            ("分析帧范围", box((self.frame_start, 1), (self.frame_end, 1))),
        )
        first = col(
            heading(
                "受试者与范围",
                "身高和体重按同一人员顺序填写，多人用逗号分隔。请核对实测值。\n\n"
                "从第 0 帧起，不含结束帧。留空分析全段。各路按工作视频帧号取段。",
            ),
            self.subject,
            box(self.multi, None),
            None,
            gap=13,
        )
        self.pose_form = form(("姿态模型", self.pose), ("推理模式", self.speed), ("同步事件 · s", self.sync))
        self.sync_state = label("已使用共同时间轴", "status", True)
        self.sync_buttons = box(self.skip, 8, self.manual, None)
        self.identify_heading = label("识别与同步", "heading")
        second = col(
            heading(
                self.identify_heading,
                "选择各机位都清晰可见的快速上下运动。可填一个共同时间，或按机位顺序分别填秒数，用逗号分隔。\n\n"
                "选人和同步点在识别后进行，只影响动作同步。设备已硬件同步时可跳过。\n\n"
                "速度、平衡、精度模式默认每 8、4、2 帧检测一次人体，关节逐帧识别。",
            ),
            self.pose_form,
            self.sync_buttons,
            self.sync_state,
            None,
            gap=13,
        )
        self.model_warning = note("")
        self.model_warning.hide()
        self.sync_detail = form(
            ("同步关节", self.sync_points),
            ("搜索半径 · s", self.range),
            ("关节置信度", self.min_sync),
            ("低通截止 · Hz", self.sync_hz),
        )
        self.detector_form = form(
            ("检测间隔 · 帧", self.interval), ("平均置信度", self.min_pose), ("人体跟踪", self.tracker)
        )
        detection = _pair(
            col(
                heading("人体识别", "平均置信度低于阈值时舍弃该人。置信度范围为 0 到 1。"),
                self.detector_form,
                self.save_overlay,
                None,
            ),
            col(
                heading("动作同步", "在指定时刻前后各搜索一段时间。仅用于选定动作并估计时间差，不改变三维滤波。"),
                self.sync_detail,
                None,
            ),
        )
        self.match_form = form(
            ("匹配关节", self.key), ("关节置信度", self.min_assoc), ("误差上限 · px", self.assoc_px)
        )
        self.multi_note = note("多人按跨机位的关节组合匹配。")
        reconstruction = _pair(
            col(
                heading("人物匹配", "单人时用指定关节在各机位匹配人物。误差上限是该关节的重投影误差。"),
                self.match_form,
                self.multi_note,
                self.rectify,
                None,
            ),
            col(
                heading(
                    "关节重建",
                    "重投影误差以工作视频像素为单位。只剩两机位时，丢失任一路将无法重建该关节。"
                    "去畸变适用于标定包含对应镜头畸变参数、未预先矫正的影像。",
                ),
                form(("最少机位", self.cameras), ("关节置信度", self.min_recon), ("误差上限 · px", self.recon_px)),
                self.lr_swap,
                None,
            ),
        )
        self.gap_form = form(
            ("短缺口", self.interpolation), ("最多插补 · 帧", self.gap), ("其余缺口", self.gap_fill)
        )
        self.hz_form = form(
            ("巴特沃斯 · Hz", self.cutoff), ("双向总阶数", self.order), ("加速度平滑 · Hz", self.acc_cutoff)
        )
        filtering = _pair(
            col(
                heading(
                    "缺失与异常",
                    "超过最大帧数的缺口和无法插补的片段按其余缺口处理。沿用相邻值可能使关节看似静止，填零会使坐标跳变。"
                    "保留缺失可能使后续标记增强或逆运动学无法完成。",
                ),
                self.gap_form,
                self.outliers,
                None,
            ),
            col(
                heading(
                    "坐标与角度",
                    "坐标在三维重建后滤波，角度在逆运动学后滤波。两者使用相同方法时共享截止频率。"
                    "巴特沃斯截止频率只支持整数，且低于分析帧率的一半。",
                ),
                box(self.filter_xyz, (self.filter_kind, 1)),
                box(self.filter_ik, (self.ik_kind, 1)),
                self.hz_form,
                None,
            ),
        )
        self.scale_form = form(
            ("备用身高 · m", self.default_height), ("屈曲角上限 · °", self.large), ("两端共剔除 · %", self.trim)
        )
        self.legacy_note = note("旧配置按比例读取，请核对剔除百分比。")
        scaling = _pair(
            col(
                heading(
                    "体段缩放",
                    "自动估高失败时使用备用身高。缩放优先选髋膝平均屈曲角较小的帧，不足 50 帧时改选角度最小的 50 帧。"
                    "剔除比例指计算体段长度时两端合计去掉的比例。",
                ),
                self.scale_form,
                self.sym,
                self.legacy_note,
                None,
            ),
            col(
                heading(
                    "逆运动学",
                    "增强标记点由模型估计。整体平移会把全段最低点移至距地面 1 厘米，不识别接触时刻。"
                    "简化模型不含完整肌肉与约束。",
                ),
                self.augment,
                self.feet,
                self.simple,
                None,
                gap=16,
            ),
        )
        self.pages = QStackedWidget()
        for page in (detection, reconstruction, filtering, scaling):
            self.pages.addWidget(page)
        nav, self.section_buttons = tabs(
            ["识别与同步", "三维重建", "插补与滤波", "肌骨模型"], self.pages.setCurrentIndex
        )
        self.more = btn("高级设置", None, "tune", kind="flat")
        self.more.setCheckable(True)
        self.details = col(self.pages, gap=8)
        self.details.hide()
        nav.hide()
        self.more.toggled.connect(self.details.setVisible)
        self.nav = nav
        self.more.toggled.connect(lambda on: nav.setVisible(on and not self._only_2d))
        self.params = col(
            _pair(first, second), self.model_warning, box(self.more, 8, nav, None), self.details, None, gap=12
        )
        self._checks = {
            "multi_person": self.multi,
            "manual_sync_selection": self.manual,
            "save_overlay_video": self.save_overlay,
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
        for ctrl in (self.filter_kind, self.ik_kind, self.interpolation):
            ctrl.currentIndexChanged.connect(self.adjust_options)
        self.speed.currentIndexChanged.connect(self._change_preset)
        self.pose.currentIndexChanged.connect(self._change_model)
        self.sync.textChanged.connect(self.adjust_options)
        self.height.textChanged.connect(self.adjust_options)
        self._loading = False

    def _change_preset(self):
        if self._loading:
            return
        preset = self.speed.currentData()
        self.interval.setText(
            str(PRESETS[preset][1] if preset in PRESETS else self.settings.detection_interval or 4)
        )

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
        self.sync_points.model().item(2).setEnabled(self.pose.currentData() != "Lower_body")
        if not preserve and self.sync_points.currentIndex() == 2 and self.pose.currentData() == "Lower_body":
            self.sync_points.setCurrentIndex(0)

    def set_analysis_context(self, videos, *, reviewed=False, batch=False, only_2d=False, synchronized=False,
                             needs_timing=False):
        self._needs_timing = needs_timing
        self._only_2d, self._reviewed = only_2d, reviewed
        if not self._synchronized:
            self._saved_skip = self.skip.isChecked()
        self._synchronized = synchronized
        self.skip.setChecked(synchronized or self._saved_skip)
        self.params.setEnabled(not batch)
        self.adjust_options()

    def adjust_options(self):
        if self._loading:
            return
        d2, reviewed = self._only_2d, self._reviewed
        timing = self._synchronized or self._needs_timing
        sync = not d2 and not timing and not self.skip.isChecked()
        self.identify_heading.setText("姿态识别" if d2 or timing else "识别与同步")
        self.sync_buttons.setVisible(not timing and not d2)
        self.sync_state.setText("请先核对原片时间" if self._needs_timing else "已使用共同时间轴")
        self.sync_state.setVisible(timing and not d2)
        _show_row(self.pose_form, self.sync, sync)
        self.manual.setEnabled(sync)
        self.sync_detail.setEnabled(sync)
        self.range.setEnabled(sync and (self.manual.isChecked() or bool(self.sync.text().strip())))
        self.sync_points.setEnabled(sync)
        self.detector_form.setEnabled(not reviewed)
        _show_row(self.detector_form, self.tracker, self.tracker.count() > 1)
        self.save_overlay.setEnabled(not reviewed)
        self.pose.setEnabled(not reviewed)
        self.speed.setEnabled(not reviewed)
        self.match_form.setVisible(not self.multi.isChecked())
        self.match_form.setEnabled(not self.multi.isChecked())
        self.multi_note.setVisible(self.multi.isChecked())
        self.feet.setEnabled(self.augment.isChecked())
        _show_row(self.gap_form, self.gap, self.interpolation.currentData() != "none")
        _show_row(self.scale_form, self.default_height, not self.height.text().strip() or self.multi.isChecked())
        self.filter_kind.setEnabled(self.filter_xyz.isChecked())
        self.ik_kind.setEnabled(self.filter_ik.isChecked())
        kinds = {w.currentData() for w in (self.filter_kind, self.ik_kind) if w.isEnabledTo(self.params)}
        for field in (self.cutoff, self.order):
            _show_row(self.hz_form, field, "butterworth" in kinds)
        _show_row(self.hz_form, self.acc_cutoff, "acc_minimizing" in kinds)
        for tab in self.section_buttons[1:]:
            tab.setVisible(not d2)
        if d2:
            self.section_buttons[0].click()
        self.nav.setVisible(self.more.isChecked() and not d2)
        _show_row(self.subject, self.height, not d2)
        _show_row(self.subject, self.mass, not d2)
        self.sync_detail.parentWidget().setVisible(not d2)
        warning = {
            "Lower_body": "下肢模型不测量上身。缩放时肩部位置由髋部估计。",
            "Whole_body": "此全身模型限非商业用途。",
            "Whole_body_wrist": "此全身模型限非商业用途。",
        }.get(self.pose.currentData(), "")
        if self.pose.currentData() == "Body" and self.augment.isChecked() and not d2:
            warning = "17 点模型缺少足跟和足趾，无法增强下肢标记。请选择身体和足部，或关闭增强。"
        self.model_warning.setText(warning)
        self.model_warning.setVisible(bool(warning))

    def load_analysis(self, s):
        from .lab_forms import join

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
            _select(w, getattr(s, attr), "自定义" if w is not self.tracker else "原跟踪方式（不可用）")
        for attr, w in self._checks.items():
            w.setChecked(getattr(s, attr))
        for attr, (w, _, _) in self._numeric.items():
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
        for attr, (w, name, integer) in self._numeric.items():
            if w.isHidden() or not w.isEnabledTo(self.params):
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
            numbers(self.sync.text())
            if not (self._only_2d or self.skip.isChecked())
            else self.settings.sync_times_seconds
        )
        if self._only_2d:
            active = {
                "pose_model",
                "speed_preset",
                "tracking_mode",
                "detection_interval",
                "pose_confidence",
                "save_overlay_video",
                "multi_person",
                "skip_synchronization",
            }
            data = {key: value for key, value in data.items() if key in active}
        return data
