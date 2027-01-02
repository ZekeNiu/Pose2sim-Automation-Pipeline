"""OpenSim result inspector and optional, model-gated ForcePose controls."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (QSlider, QWidget, QVBoxLayout, QTableWidget, QTableWidgetItem, QHeaderView,
                               QAbstractItemView, QStyledItemDelegate, QStackedWidget, QGraphicsDropShadowEffect)
from .lab_ui import box, col, label, btn, note, combo, line, form, edit, scroll, help_btn, tabs
from .lab_canvas import Trace, curve_style
from .lab_metrics import paired_model
from .report_metrics import summarize, marker_fit, rom_difference
from .report_subframe import alignment_record
from .live_sources import pairing_warnings
from .report_space import origin_series
from .mot import read_mot
from .forcepose_bridge import ForcePoseSettings, load_settings, result_root, run_forcepose, trial_videos
from .lab_force_view import ForcePanel, ForceReader, zoom_buttons
from .lab_muscle_report import MusclePanel
from .forcepose_runtime import ForcePoseProcess, check_forcepose_environment, WEIGHTS_PATH
from .forcepose_report import export_opensim_bundle
from .lab_forms import numbers, scalar
from .lab_studio import number


def marker_quality(path: Path, times):
    fit = marker_fit(path, times)
    return fit_text(fit) if fit else ""


def fit_text(fit):
    return f"标记拟合误差　平均 RMS  {fit[0]:.2f} cm　　最大值  {fit[1]:.2f} cm"


def fmt(value, digits=1):
    return f"{value:.{digits}f}" if value is not None and np.isfinite(value) else "—"


class ReportTrace(Trace):
    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        if event.button() == Qt.LeftButton:
            self.seek(event.position().x())

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if event.buttons() & Qt.LeftButton:
            self.seek(event.position().x())


class RangeDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        super().paint(painter, option, index)
        ratio = index.data(Qt.UserRole)
        if ratio:
            r = option.rect
            painter.fillRect(r.left()+7, r.bottom()-6, int((r.width()-14)*ratio), 3,
                             QColor("#167c70" if index.column() == 1 else "#be5a2e"))


def grid(headers, widths):
    w = QTableWidget(0, len(headers))
    w.setHorizontalHeaderLabels(headers)
    w.verticalHeader().hide()
    w.verticalHeader().setDefaultSectionSize(38)
    w.horizontalHeader().setMinimumSectionSize(40)
    for i, width in enumerate(widths):
        if width:
            w.setColumnWidth(i, width)
        else:
            w.horizontalHeader().setSectionResizeMode(i, QHeaderView.Stretch)
    w.setEditTriggers(QAbstractItemView.NoEditTriggers)
    w.setSelectionBehavior(QAbstractItemView.SelectRows)
    w.setSelectionMode(QAbstractItemView.SingleSelection)
    w.setShowGrid(False)
    w.setWordWrap(False)
    w.setStyleSheet("""
        QTableWidget{background:white;border:0;padding:0;selection-background-color:#e9eee8;selection-color:#252522}
        QTableWidget::item{padding:2px 5px;border-bottom:1px solid #edeee9}
        QHeaderView::section{background:#f4f5f1;color:#565951;border:0;padding:6px 2px;font-size:12px}
    """)
    return w


def row(table, values):
    n = table.rowCount()
    table.insertRow(n)
    for i, v in enumerate(values):
        cell = QTableWidgetItem(str(v))
        cell.setTextAlignment(Qt.AlignVCenter | (Qt.AlignRight if i else Qt.AlignLeft))
        cell.setToolTip(str(v))
        table.setItem(n, i, cell)


def report_card(widget):
    widget.setObjectName("reportCard")
    widget.setStyleSheet("#reportCard {background:white; border:1px solid #e4e5e0; border-radius:12px}")
    shadow = QGraphicsDropShadowEffect(widget)
    shadow.setOffset(0, 3)
    shadow.setBlurRadius(13)
    shadow.setColor(QColor(38, 41, 29, 18))
    widget.setGraphicsEffect(shadow)
    return widget


class Results(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.motion = combo([])
        self.joint = combo([])
        self.measure = combo([("角度", "angle"), ("角速度", "speed")])
        self.measure.setFixedWidth(106)
        self.warning = label("", "status", True)
        self.warning.setStyleSheet("color:#77501c;background:#fbf6ea;padding:5px 10px;border-radius:5px")
        self.side = label("", "number")
        self.stat, self.unit = label("—", "number"), label("", "unit")
        self.other = label("", "number")
        self.current_time = label("", "status")
        self.defn = note("")
        self.trace = ReportTrace()
        self.trace.setToolTip("单击或拖动定位，滚轮缩放，右键平移，双击还原")
        self.trace.setCursor(Qt.CrossCursor)
        self.trace.seek = self.seek
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("采样时刻")
        self.slider.valueChanged.connect(self.scrub)
        self.preview_btn = btn("回看 OpenSim", lambda: host.preview("osim"), "play")
        self.web = btn("网页报告", lambda: self.export(0), "open", True)
        self.xls = btn("Excel", lambda: self.export(1))
        for b in (self.web, self.xls):
            b.setToolTip("为当前运动文件生成并打开独立报告，不包含录像")
        self.data = self.summary = None
        self.axes = {}
        self.trial = None
        self.panels = QStackedWidget()
        view, self.buttons = tabs(["运动概览", "空间运动", "指标明细", "数据质量", "受力估算", "肌肉长度"], self.set_view)
        self.buttons[4].hide()
        self.buttons[5].hide()
        self.buttons[5].setToolTip("查看肌肉各分束的长度和相对中立位变化，打开后可随报告导出")
        self.tiles = []
        tiles = []
        for title in ("记录时长", "运动样本", "双侧指标", "标记拟合 RMS"):
            value = label("—", "number")
            value.setStyleSheet('font:600 22px "Microsoft YaHei UI"')
            tiles.append((report_card(col(label(title, "status"), value, gap=2, margins=(16, 10, 10, 9))), 1))
            self.tiles.append(value)
        self.tiles[-1].setToolTip("逐帧标记拟合均方根误差的平均值。缺少可配对的拟合记录时留空。")
        ribbon = box(*tiles, gap=14)
        self.pair_group = combo([])
        self.pair_group.setMaximumWidth(120)
        self.pair_group.currentIndexChanged.connect(self.pair_rows)
        self.pairs = grid(["指标", "左侧 °", "右侧 °", "绝对差 °"], [0, 59, 59, 64])
        self.pairs.setItemDelegate(RangeDelegate(self.pairs))
        self.pairs.setAccessibleName("双侧活动范围，单位为度")
        self.pairs.cellClicked.connect(self.pick_pair)
        self.pairs.cellActivated.connect(self.pick_pair)
        self.explain = note("")
        self.pairs.setToolTip("活动范围采用相同尺度。两侧绝对差按未舍入的数值计算。")
        left = col(box(label("双侧活动范围", "heading"), None, self.pair_group),
                   (self.pairs, 1), self.explain, gap=13, margins=(14, 14, 14, 12))
        left.setMinimumWidth(342)
        self.events = []
        for i in range(3):
            b = btn("", lambda n=i: self.event_at(n))
            b.setStyleSheet("QPushButton{padding:6px 3px;text-align:center;font-size:13px;border:0;background:#f6f7f4} QPushButton:hover{background:#eeefea}")
            self.events.append(b)
        right = col(box((self.joint, 1), self.measure, gap=7),
                    box(self.side, self.stat, self.unit, 2, self.other, None, self.current_time, gap=5),
                    (self.trace, 1), box((self.slider, 1), zoom_buttons(self.trace)),
                    box(*[(b, 1) for b in self.events], gap=7), gap=8, margins=(15, 14, 15, 13))
        self.panels.addWidget(col(ribbon, (box((report_card(left), 4), (report_card(right), 6), gap=14), 1),
                                  margins=(5, 4, 5, 7), gap=14))
        self.space = None
        self.spatial_field = combo([("位移大小 · m", "displacement"), ("速率 · m/s", "speed")])
        self.spatial_field.setFixedWidth(172)
        self.spatial_field.currentIndexChanged.connect(self.spatial_chart)
        self.spatial_plot = ReportTrace()
        self.spatial_plot.setCursor(Qt.CrossCursor)
        self.spatial_plot.seek = lambda x: self.seek(x, self.spatial_plot)
        self.spatial_value = label("", "heading")
        self.spatial_xyz = label("", "status")
        self.spatial_peak = btn("定位最大值", self.locate_space)
        self.spatial_slider = QSlider(Qt.Horizontal)
        self.spatial_slider.setAccessibleName("空间运动采样时刻")
        self.spatial_slider.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.spatial_slider.setValue)
        self.panels.addWidget(col(box(label("骨盆原点", "heading"), self.spatial_field, None, self.spatial_peak),
                                  box(self.spatial_value, None, self.spatial_xyz), (self.spatial_plot, 1),
                                  box((self.spatial_slider, 1), zoom_buttons(self.spatial_plot)),
                                  margins=(8, 10, 8, 5), gap=14))
        self.search = edit("", "检索指标名称或 OpenSim 坐标名")
        self.area = combo([])
        self.search.textChanged.connect(self.filter_rows)
        self.area.currentIndexChanged.connect(self.filter_rows)
        self.table = grid(["指标", "最小值 °", "最大值 °", "均值 °", "范围 °", "峰值 °/s", "峰值时刻 s", "有效帧"],
                          [0, 75, 76, 68, 68, 85, 94, 68])
        self.table.setAccessibleName("运动学指标明细")
        self.table.cellClicked.connect(self.inspect)
        self.table.cellActivated.connect(self.inspect)
        self.panels.addWidget(col(box((self.search, 3), (self.area, 2)), (self.table, 1),
                                  note("峰值指角速度绝对值的最大值。选择一行查看对应曲线。")))
        self.details = col(gap=12, margins=(1, 4, 18, 10))
        self.panels.addWidget(scroll(self.details))
        self.force_panel = ForcePanel(self.preview_force, linked=True)
        self._syncing_force = False
        self.force_panel.selected.connect(self._force_to_motion)
        self.slider.valueChanged.connect(self._motion_to_force)
        self.panels.addWidget(self.force_panel)
        self.muscle_panel = MusclePanel(self.slider, self.preview_muscle)
        self.panels.addWidget(self.muscle_panel)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(box(view, (self.motion, 1), self.xls, self.web, gap=8))
        layout.addWidget(self.warning)
        layout.addWidget(self.panels, 1)
        layout.addWidget(box((self.defn, 1), self.preview_btn, margins=(6, 0, 5, 0)))
        self.motion.currentIndexChanged.connect(self.read)
        self.joint.currentIndexChanged.connect(self.update_chart)
        self.measure.currentIndexChanged.connect(self.update_chart)
        self._controls(False)

    def set_view(self, i):
        if ((i == 1 and not self.space) or (i == 4 and not self.force_panel.data)
                or (i == 5 and not self.muscle_panel.source)):
            return
        self.panels.setCurrentIndex(i)
        self.buttons[i].setChecked(True)
        if i == 3 and self.summary is not None:
            self.describe()
        self.preview_btn.setVisible(i in (0, 1))
        self.defn.setVisible(i in (0, 1) or self.summary is None)
        if self.summary and i == 0:
            self.update_chart()
        if i == 1:
            self.defn.setText("位移相对各连续区段起点计算。模型骨盆原点与全身质心的定义不同。")
        if i == 5:
            anatomy = getattr(getattr(self.host, "studio", None), "anatomy", None)
            skin = getattr(anatomy, "skin", None)
            self.muscle_panel.load(getattr(skin, "tracks", None))

    def _controls(self, enabled):
        for widget in (self.measure, self.joint, self.slider, self.preview_btn, self.web,
                       self.xls, self.panels, *self.buttons):
            widget.setEnabled(enabled)

    def refresh(self, trial):
        self.trial = trial
        alignment = alignment_record(trial)
        self.motion.blockSignals(True)
        self.motion.clear()
        self.motion.setPlaceholderText("尚未生成 OpenSim 运动文件")
        for path in sorted((trial / "kinematics").glob("*.mot")):
            self.motion.addItem(f"{alignment.label}　·　{path.stem}" if alignment else path.stem, str(path))
            self.motion.setItemData(self.motion.count()-1, path.name, Qt.ToolTipRole)
        if self.motion.count():
            self.motion.setCurrentIndex(0)
        self.motion.blockSignals(False)
        self.motion.setEnabled(bool(self.motion.count()))
        self.read()

    def read(self):
        self.muscle_panel.clear()
        self.buttons[5].hide()
        self.trace.set_range(None)
        self.spatial_plot.set_range(None)
        self.set_force(None)
        if getattr(self.host, "force", None) and self.trial == self.host.force.trial:
            self.host.force.read_result()
        self._controls(False)
        self.data = self.summary = self.space = None
        self.axes = {}
        self.set_view(0)
        self.warning.clear()
        self.warning.hide()
        self.slider.setValue(0)
        self.joint.clear()
        self.search.clear()
        self.table.setRowCount(0)
        self.pairs.setRowCount(0)
        self.pair_group.clear()
        self.area.clear()
        self.other.clear()
        self.current_time.clear()
        self.stat.setText("—")
        self.side.clear()
        self.unit.clear()
        self.trace.samples, self.trace.overlays, self.trace.cursor = [], [], None
        self.trace.update()
        for tile in [*self.tiles, *self.events]:
            tile.setText("—")
        self.defn.setText("在「处理录像」生成运动文件后，可在这里查看结果。")
        if not self.motion.currentData():
            return
        try:
            data = read_mot(Path(self.motion.currentData()))
            s = summarize(data)
        except (TypeError, ValueError, OSError, KeyError) as exc:
            self.defn.setText(f"无法读取所选运动文件。{exc}")
            return
        self.data, self.summary = data, s
        self.motion.setToolTip(data.path.name)
        self.warnings = pairing_warnings(self.trial)
        if self.warnings:
            self.warning.setText("帧号对应异常　" + "　".join(f"{k}  {v}" for k, v in self.warnings.items())
                                 + "。请复核录像版本与同步记录。")
            self.warning.show()
        self.axes = {k: c.axis for k, c in s.channels.items()}
        self.slider.setRange(0, len(s.times)-1)
        for tile, value in zip(self.tiles, (f"{s.duration:.3f} s", f"{len(s.times):,} 帧",
                                            f"{len(s.pairs)} 组", f"{s.fit[0]:.2f} cm" if s.fit else "—")):
            tile.setText(value)
        self.joint.blockSignals(True)
        for key, item in self.axes.items():
            self.joint.addItem(item.label, key)
            self.joint.setItemData(self.joint.count()-1, key, Qt.ToolTipRole)
        self.joint.setCurrentIndex(max(0, self.joint.findData("knee_angle_r")))
        self.joint.blockSignals(False)
        self.pair_group.addItems(list(dict.fromkeys(c.axis.group for c, _ in s.pairs)))
        self.pair_group.setVisible(self.pair_group.count() > 1)
        self.pair_rows()
        self.area.addItems(["全部区域", *dict.fromkeys(a.group for a in self.axes.values())])
        for c in s.channels.values():
            v = c.degrees
            row(self.table, [c.axis.label, fmt(v[c.low]), fmt(v[c.high]),
                             fmt(None if c.wrap else np.nanmean(v)), fmt(c.rom),
                             fmt(abs(c.speed[c.peak]) if c.peak is not None else None),
                             fmt(s.times[c.peak] if c.peak is not None else None, 3), c.count])
            self.table.item(self.table.rowCount()-1, 0).setToolTip(c.key + "\n" + c.axis.detail)
        self._controls(True)
        self.update_chart()
        self.space = origin_series(data)
        self.buttons[1].setEnabled(self.space is not None)
        self.buttons[1].setToolTip("" if self.space else "需要连续有效的骨盆三轴平移坐标")
        self.spatial_slider.setRange(0, len(s.times)-1)
        self.spatial_chart()
        self.preview_btn.setEnabled(paired_model(data.path) is not None)
        self.preview_btn.setToolTip("" if self.preview_btn.isEnabled() else "需要配套的 .osim 模型")
        self.buttons[5].setVisible(self.muscle_panel.prepare(data.path, s.times, s.gaps))

    def preview_muscle(self):
        panel = self.muscle_panel
        if not panel.data or not panel.active:
            return
        if not panel.data.matches(self.data.path, self.summary.times):
            self.host.message("模型或运动文件有更新，请重新载入报告。")
            return
        self.host.preview("osim")
        self.host.studio.focus_muscle(panel.active.unit.key, panel.mode.currentData(), panel.source, panel.data.tracks)

    def set_force(self, data):
        if not data or not data.linked or not self.summary:
            data = None
            if self.panels.currentIndex() == 4:
                self.set_view(0)
        self.buttons[4].setVisible(data is not None)
        self.force_panel.bind(data, self.trial.name if self.trial else "", bool(data and paired_model(self.data.path)),
                              motion_times=self.summary.times if data else None)
        if data:
            self._motion_to_force(self.slider.value())

    def _motion_to_force(self, i):
        if not self._syncing_force and self.force_panel.data and self.summary:
            self.force_panel.seek(self.summary.times[i], notify=False)

    def _force_to_motion(self, stamp):
        series = self.force_panel.data
        i = series.motion_index(self.summary.times, stamp) if series else None
        if i is None:
            return False
        # Preserve the selected force timestamp when the motion clock has a different rate.
        self._syncing_force = True
        try:
            self.slider.setValue(i)
        finally:
            self._syncing_force = False
        return True

    def preview_force(self, stamp):
        if not self._force_to_motion(stamp):
            return
        series = self.force_panel.data
        self.force_panel.seek(stamp, notify=False)
        self.host.studio.want_force = True
        self.host.preview("osim")
        self.host.studio.chart.show()
        self.host.studio.focus_sample(stamp, series)

    def pair_rows(self):
        self.pairs.setRowCount(0)
        self.pair_keys = []
        if self.summary is None:
            return
        pairs = [(a, b) for a, b in self.summary.pairs if a.axis.group == self.pair_group.currentText()]
        scale = max([c.rom or 0 for pair in pairs for c in pair]+[1])
        for left, right in pairs:
            i = len(self.pair_keys)
            self.pair_keys.append((left.key, right.key))
            row(self.pairs, [left.axis.title[1:].replace(" · ", "").replace(" / ", ""),
                             fmt(left.rom), fmt(right.rom), fmt(rom_difference(left, right))])
            for j, (c, color) in enumerate(((left, "#10766b"), (right, "#b64e22")), 1):
                cell = self.pairs.item(i, j)
                cell.setForeground(QColor(color))
                cell.setData(Qt.UserRole, (c.rom or 0) / scale)
        self.explain.setText("本记录缺少可配对的双侧坐标。")
        self.explain.setVisible(not pairs)

    def pick_pair(self, i, col):
        keys = self.pair_keys[i]
        self.joint.setCurrentIndex(self.joint.findData(keys[int(col == 2)]))

    def filter_rows(self):
        term = self.search.text().casefold().strip()
        for i, (k, a) in enumerate(self.axes.items()):
            if i < self.table.rowCount():
                match = self.area.currentIndex() <= 0 or self.area.currentText() == a.group
                self.table.setRowHidden(i, not (match and term in (a.label+k).casefold()))

    def inspect(self, i, column):
        self.joint.setCurrentIndex(i)
        self.set_view(0)
        if column in (1, 2, 5, 6):
            self.event_at({1: 0, 2: 1}.get(column, 2))

    def event_at(self, i):
        if self.summary:
            c = self.summary.channels[self.joint.currentData()]
            target = (c.low, c.high, c.peak)[i]
            if target is not None:
                self.measure.setCurrentIndex(int(i == 2))
                self.slider.setValue(target)

    def spatial_chart(self):
        if not self.space:
            return
        field = self.spatial_field.currentData()
        samples = list(zip(self.summary.times, self.space[field]))
        for idx in reversed(self.space["starts"]):
            if idx:
                samples.insert(idx, (self.summary.times[idx], None))
        self.spatial_plot.samples = samples
        peak = field == "speed"
        idx = self.space["peak" if peak else "far"]
        self.spatial_peak.setEnabled(idx is not None)
        unit = " m/s" if peak else " m"
        self.spatial_peak.setText("最大值　"+fmt(self.space[field][idx], 3)+unit if idx is not None else "无有效速率")
        self.scrub(self.slider.value())

    def locate_space(self):
        if self.space:
            idx = self.space["peak" if self.spatial_field.currentData() == "speed" else "far"]
            if idx is not None:
                self.slider.setValue(idx)

    def seek(self, x, plot=None):
        if self.summary:
            times = self.summary.times
            t = (plot or self.trace).time_at(x)
            self.slider.setValue(int(np.argmin(abs(times-t))))

    def update_chart(self):
        key = self.joint.currentData()
        if self.summary is None or not key:
            return
        s = self.summary
        c = s.channels[key]
        other = s.channels.get(c.opposite)
        speed = self.measure.currentData() == "speed"
        self.trace.styles = tuple(curve_style(v.axis) for v in (c, other) if v)

        def points(v):
            samples = list(zip(s.times, v.speed if speed else v.degrees))
            breaks = set(s.gaps)
            if not speed:
                breaks.update(np.flatnonzero(np.abs(np.diff(v.degrees)) > 180)+1)
            for i in sorted(breaks, reverse=True):
                samples.insert(i, (s.times[i], np.nan))
            return samples

        self.trace.samples = points(c)
        self.trace.overlays = [points(other)] if other else []
        self.unit.setText("°/s" if speed else "°")
        self.pairs.clearSelection()
        if other:
            self.pair_group.setCurrentText(c.axis.group)
            for i, keys in enumerate(self.pair_keys):
                if key in keys:
                    self.pairs.selectRow(i)
        self.defn.setText(c.axis.detail + ("　角速度的正负表示坐标增减方向。" if speed else "")
                          + ("　角度跨界，未计算活动范围。" if c.wrap else ""))
        for b, name, val, unit, index in zip(self.events, ("最小角度", "最大角度", "峰值角速率"),
                (c.degrees[c.low], c.degrees[c.high], abs(c.speed[c.peak]) if c.peak is not None else None),
                ("°","°","°/s"), (c.low, c.high, c.peak)):
            b.setText(f"{name}\n{fmt(val)}{unit}" if index is not None else f"{name}\n—")
            b.setEnabled(index is not None)
            b.setToolTip(f"{c.axis.label}　{float(s.times[index]):.3f} s" if index is not None else "有效样本不足")
        self.scrub(self.slider.value())

    def scrub(self, i):
        if self.summary is None or not self.joint.currentData():
            return
        s = self.summary
        c = s.channels[self.joint.currentData()]
        other = s.channels.get(c.opposite)
        field = "speed" if self.measure.currentData() == "speed" else "degrees"
        self.trace.cursor = s.times[i]
        self.trace.reveal(s.times[i])
        self.trace.update()
        self.stat.setText(number(getattr(c, field)[i]))
        self.stat.setStyleSheet(f"color:{self.trace.styles[0].color}")
        self.side.setText(c.side)
        self.side.setStyleSheet(self.stat.styleSheet())
        self.unit.setText("°/s" if field == "speed" else "°")
        self.other.setText("")
        if other:
            self.other.setStyleSheet(f"color:{self.trace.styles[1].color}")
            self.other.setText(f"  {other.side}  {number(getattr(other, field)[i])}"+("°/s" if field == "speed" else "°"))
        self.current_time.setText(f"{s.times[i]:.3f} s")
        if self.space:
            field = self.spatial_field.currentData()
            unit = " m/s" if field == "speed" else " m"
            self.spatial_plot.cursor = s.times[i]
            self.spatial_plot.reveal(s.times[i])
            self.spatial_plot.update()
            self.spatial_value.setText(f"{s.times[i]:.3f} s　　 {fmt(self.space[field][i], 3)}{unit}")
            self.spatial_xyz.setText("　　".join(f"{k.upper()}  {fmt(self.space[k][i], 3)} m" for k in "xyz"))

    def describe(self):
        from .report import quality_diagnostics_for_project
        layout = self.details.layout()
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
        s = self.summary
        layout.addWidget(label("记录与拟合", "heading"))
        layout.addWidget(label(f"{self.data.path.name}　·　{s.times[0]:.3f} 至 {s.times[-1]:.3f} s", "status", True))
        layout.addWidget(note(f"报告坐标 {len(s.channels)} 项，时间间断 {len(s.gaps)} 处，角度数据完整率 {s.coverage:.2%}。"
                              "完整率包含插值和模型约束坐标。"))
        layout.addWidget(note((fit_text(s.fit) + "。标记拟合反映模型标记与输入轨迹之间的距离。")
                              if s.fit else "缺少与当前运动文件唯一对应且时间一致的标记拟合记录。"))
        layout.addWidget(line())
        layout.addWidget(label("试次质量记录", "heading"))
        diagnosis = quality_diagnostics_for_project(self.trial)
        for _, r in diagnosis.table.iterrows():
            layout.addWidget(label(f"{r['类别']}　·　{r['指标']}　　 {r['当前值']}", "status", True))
            if r["解释"] or r["建议"]:
                layout.addWidget(note(r["解释"] + r["建议"]))
        layout.addWidget(line())
        layout.addWidget(label("指标计算", "heading"))
        layout.addWidget(note("活动范围为有效样本极差。绝对差为两侧活动范围之差的绝对值。有效时刻不同、受模型约束或角度跨界时，绝对差留空。"))
        layout.addWidget(note("角速度按实际采样时刻计算，峰值角速率为其绝对值的最大值。时刻取自运动文件。重投影残差及折算距离不能直接代表真实空间误差。"))
        if getattr(self.host, "workspace", None) and any(p.parent.name == "reports" for p in self.host.workspace.output_dir.rglob("*关节活动度.html")):
            layout.addWidget(box(btn("打开已存试次报告", lambda: self.host.open_report(".html"), "open"), None))
        layout.addStretch()

    def export(self, which):
        if self.data is None:
            return
        from .report import generate_reports
        trial, path = self.trial, self.data.path
        w = self.host.need()
        destination = w.output_dir / trial.relative_to(w.project_dir)
        focus = (self.joint.currentData(), self.measure.currentData(), self.slider.value())
        # An export started during the background read must verify the same
        # inputs, even if the Force tab has not yet become visible.
        try:
            settings = self.host.force.settings()
        except (AttributeError, ValueError):
            settings = False
        muscles, selection = self.muscle_panel.export()
        self.host.run_task(lambda log: generate_reports(
            trial, destination, selected=path, focus=focus, only=which, force_settings=settings,
            muscle_data=muscles, muscle_focus=selection,
        )[which], self.host.open_path)


class ForceInputs:
    """The optional pipeline step and the standalone estimator use identical settings."""
    def __init__(self):
        self.trial = None
        self.camera = combo([])
        self.mass = edit("", "本次体重")
        self.start = edit("", "开始")
        self.end = edit("", "结束")
        self.fields = box((col(label("视频机位", "status"), self.camera, gap=4), 3),
                          (col(label("实测体重 · kg", "status"), self.mass, gap=4), 2),
                          (col(label("时间范围 · s", "status"), box(self.start, self.end), gap=4), 4))
        self.camera.currentIndexChanged.connect(self.restore)

    def refresh(self, trial):
        self.trial = trial
        saved = load_settings(trial)
        with QSignalBlocker(self.camera):
            self.camera.clear()
            from .lab_trial_view import display_views
            files = list(trial_videos(trial))
            for name, p in zip(display_views(trial, len(files)), files):
                self.camera.addItem(name, p.name)
                self.camera.setItemData(self.camera.count() - 1, p.name, Qt.ToolTipRole)
            if self.camera.count() and isinstance(saved, dict):
                self.camera.setCurrentIndex(max(0, self.camera.findData(saved.get("camera"))))
        self.restore()

    def restore(self):
        from .lab_force import settings_for_camera
        camera = self.camera.currentData()
        self.fill(settings_for_camera(self.trial, camera) if self.trial and camera else None)

    def fill(self, item):
        if item:
            with QSignalBlocker(self.camera):
                self.camera.setCurrentIndex(self.camera.findData(item.camera))
        for field, attr in zip((self.mass, self.start, self.end), ("mass_kg", "start_seconds", "end_seconds")):
            value = getattr(item, attr, None)
            with QSignalBlocker(field):
                field.setText("" if value is None else str(value))

    def settings(self):
        a, b = numbers(self.start.text()), numbers(self.end.text())
        if len(a) > 1 or len(b) > 1:
            raise ValueError("每个时间框仅填一个数。")
        item = ForcePoseSettings(
            self.camera.currentData() or "", scalar(self.mass), a[0] if a else None, b[0] if b else None
        )
        item.validate()
        return item


class ForceControls(ForceInputs):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.status = note("")
        self.runbtn = btn("开始估算", self.run, "play", True)
        self.ready = False
        self.trial = self.data = self.motion = None
        self.showbtn = btn("独立网页", self.show, "open")
        self.exportbtn = btn("导出 OpenSim 数据包", self.export)
        self.panel = ForcePanel(self.preview)
        self.panel.setMinimumHeight(445)
        self.panel.hide()
        self.reader = ForceReader(self.panel, self.received)
        self.message = note("")
        for field in (self.mass, self.start, self.end):
            field.textChanged.connect(self.read_result)
        self.widget = scroll(col(
            box(label("单机位受力估算", "heading"),
                help_btn(host, "估算受力",
                    "选择能看清全身的单人录像，填写本次实测体重。时间范围留空即可估算全程。"
                    "左右侧估算可在同一张图查看，也可切换总力。按住 Ctrl 多选方向，点击峰值或曲线定位。滚轮缩放时间，双击还原。"
                    "表中补帧指模型在片段边缘使用了填充样本。"),
                None, btn("检查组件", self.probe, kind="flat"),
                btn("导入官方模型", self.install, kind="flat"),
                btn("安装或修复", lambda: self.install(False), kind="flat")),
            self.fields,
            box(self.runbtn, self.showbtn, self.exportbtn, None),
            self.message, line(), self.panel, self.status, None,
            gap=12, margins=(3, 6, 15, 8)))
        self.status.hide()
        self.update_actions()

    def fill(self, item):
        super().fill(item)
        self.read_result()

    def checked(self, status):
        self.ready = bool(status is not None and status.ready)
        self.status.setText(status.message if status is not None else "")
        self.status.setVisible(bool(status and not self.ready))
        self.update_actions()
        if self.trial:
            self.read_result()

    def update_actions(self):
        try:
            self.settings()
            reason = ""
        except ValueError as error:
            reason = str(error)
        # run_forcepose performs its own preflight. Displaying an existing
        # result never needs to start the inference interpreter.
        usable = self.ready or WEIGHTS_PATH.is_file()
        self.runbtn.setEnabled(not reason and usable)
        self.runbtn.setToolTip(reason if usable else "请先检查组件和官方模型")
        self.showbtn.setEnabled(self.data is not None)
        self.exportbtn.setEnabled(bool(self.data and self.data.current))

    def read_result(self):
        self.reader.clear()
        self.received(None)
        self.message.hide()
        try:
            item = self.settings()
            if not (result_root(self.trial, item.camera) / "latest.json").is_file():
                return
        except (ValueError, OSError):
            return
        reports = getattr(self.host, "reports", None)
        motion = reports.motion.currentData() if reports and reports.trial == self.trial else None
        self.motion = Path(motion) if motion else None
        self.message.setText("正在读取受力数据…")
        self.message.show()
        self.reader.request(self.trial, item, self.motion)

    def received(self, data):
        self.data = data
        self.update_actions()
        self.message.setVisible(data is None)
        self.message.setText("当前设置没有可用结果。")
        reports = getattr(self.host, "reports", None)
        if reports:
            reports.set_force(data)
        studio = getattr(self.host, "studio", None)
        if studio:
            studio.refresh_force(data, self.motion)
        can_preview = bool(reports and reports.force_panel.data and reports.force_panel.can_preview)
        self.panel.bind(data, self.trial.name if self.trial else "", can_preview,
                        motion_times=reports.summary.times if can_preview else None)
        self.panel.setVisible(data is not None)

    def preview(self, stamp):
        self.host.reports.preview_force(stamp)

    def probe(self):
        self.host.run_task(lambda log: check_forcepose_environment(), self.checked)

    def install(self, local=True):
        self.host.readiness.install_force(local=local)

    def run(self, *, after_motion=False):
        settings, trial = self.settings(), self.trial
        job = ForcePoseProcess()

        def finished(result):
            if self.trial == trial:
                self.read_result()
                self.host.message(f"估算完成　·　{result.sample_count} 个采样点")

        def estimate(log):
            try:
                return run_forcepose(trial, settings, job, log)
            except Exception as exc:
                if after_motion:
                    raise RuntimeError(f"运动学已保存。可在「估算受力」单独重试。\n{exc}") from exc
                raise

        self.host.run_task(estimate, finished, cancel=job.cancel)

    def show(self):
        if self.data:
            from .forcepose_report import export_saved_reports
            series = self.data
            self.host.run_task(lambda log: export_saved_reports(series), self.host.open_path)

    def export(self):
        if self.data and self.data.current:
            trial, result, settings = self.trial, self.data.result, self.settings()
            self.host.run_task(lambda log: export_opensim_bundle(trial, result, settings), self.host.open_path)
