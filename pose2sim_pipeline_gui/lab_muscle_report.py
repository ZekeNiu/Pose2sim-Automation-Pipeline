"""On-demand muscle measurements for the native motion report."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
from PySide6.QtCore import QSignalBlocker, QTimer, Qt
from PySide6.QtWidgets import (
    QApplication, QAbstractItemView, QHeaderView, QSlider, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from .lab_canvas import CurveLegend, CurveStyle
from .lab_force_view import SeekTrace, zoom_buttons
from .lab_ui import box, btn, check, col, combo, edit, label
from .report_muscles import load_muscles, muscle_source


_POOL = ThreadPoolExecutor(1, thread_name_prefix="report-muscle")
_STYLE = {"l": CurveStyle("#11786e", 0), "r": CurveStyle("#bb5428", 0)}
_REGIONS = ("下肢", "上肢", "躯干")


def _reading(value, mode):
    if not np.isfinite(value):
        return "—"
    if mode == "neutral":
        return f"{value:+.1f} %" if abs(value) >= .05 else "0.0 %"
    return f"{value:.1f} mm"


class MusclePanel(QWidget):
    def __init__(self, clock, preview):
        super().__init__()
        self.clock = clock
        self.path = self.source = self.data = self.job = self.active = None
        self.poll = QTimer(self)
        self.poll.setInterval(50)
        self.poll.timeout.connect(self.receive)
        QApplication.instance().aboutToQuit.connect(self.cancel)
        self.pages = QStackedWidget()
        self.message = label("", "status", True)
        self.retry = btn("重新读取", self.load)
        self.pages.addWidget(col(None, box(None, self.message, self.retry, None), None))
        self.include = check("导出包含肌肉长度", True)
        self.search = edit("", "搜索肌肉、分束或模型路径名")
        self.search.setClearButtonEnabled(True)
        self.region = combo([])
        self.group = combo([])
        self.region.setAccessibleName("肌肉区域")
        self.group.setAccessibleName("肌群")
        self.count = label("", "status")
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["肌肉与分束", "范围 mm"])
        self.table.horizontalHeaderItem(1).setToolTip("最长值与最短值之差")
        self.table.setAccessibleName("肌肉与分束长度范围")
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setColumnWidth(1, 79)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(31)
        self.table.setShowGrid(False)
        self.table.setStyleSheet("QTableWidget{border:0;background:white;selection-background-color:#e7f1ee;"
                                 "selection-color:#202520;font-size:13px} QHeaderView::section{border:0;"
                                 "background:#f5f6f3;padding:4px;font-size:12px}")
        self.table.currentCellChanged.connect(self.pick)
        self.search.textChanged.connect(self.filter_rows)
        self.group.currentIndexChanged.connect(self.filter_rows)
        self.region.currentIndexChanged.connect(self.groups)
        left = col(box((self.region, 2), (self.group, 3)), self.search, (self.table, 1), self.count, gap=7)
        left.setMinimumWidth(269)
        self.name = label("", "heading", True)
        self.mode = combo([("长度 mm", "natural"), ("相对中立位 %", "neutral")])
        self.mode.setAccessibleName("肌肉长度显示方式")
        self.mode.setFixedWidth(150)
        self.mode.currentIndexChanged.connect(self.chart)
        self.compare = check("双侧对照", True)
        self.compare.toggled.connect(self.chart)
        self.reference = label("", "status", True)
        self.reference.setToolTip("长度范围为最长值与最短值之差。相对中立位变化以各分束的中立位长度为基准。")
        self.legend = CurveLegend()
        self.time = label("", "status")
        self.trace = SeekTrace()
        self.trace.setCursor(Qt.CrossCursor)
        self.trace.selected.connect(self.seek)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setAccessibleName("肌肉长度采样时刻")
        self.slider.valueChanged.connect(clock.setValue)
        clock.valueChanged.connect(self.scrub)
        self.events = [btn("", lambda n=j: self.locate(n)) for j in range(2)]
        for button in self.events:
            button.setMinimumHeight(52)
            button.setStyleSheet("QPushButton{padding:7px 3px;font-size:13px;border:0;background:#f6f7f4}"
                                 "QPushButton:hover{background:#eeefea}")
        self.preview = btn("回看此刻", preview, "play")
        self.content = col(box((self.name, 1), self.compare, self.mode, gap=8),
                           self.reference, box((self.legend, 1), self.time),
                           (self.trace, 1), box((self.slider, 1), zoom_buttons(self.trace)),
                           box(*[(button, 1) for button in self.events]),
                           box(None, self.preview), gap=9)
        self.pages.addWidget(box((left, 4), (self.content, 6), gap=24))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 5, 6, 5)
        layout.addWidget(box(label("肌肉肌腱单元长度", "heading"), None, self.include))
        layout.addWidget(self.pages, 1)
        self.clear()

    def cancel(self):
        self.poll.stop()
        if self.job:
            future, stop = self.job
            stop.set()
            future.cancel()
            self.job = None

    def clear(self):
        self.cancel()
        self.path = self.source = self.data = self.active = None
        self.lines, self.items = [], []
        self.pages.setCurrentIndex(0)
        self.message.clear()
        self.message.setToolTip("")
        self.retry.hide()
        self.include.setChecked(True)
        self.trace.set_range(None)
        self.trace.samples, self.trace.overlays = [], []
        self.legend.set_entries([])
        with QSignalBlocker(self.table):
            self.table.setRowCount(0)
        self.search.clear()

    def prepare(self, path, times, gaps):
        self.path, self.source = path, muscle_source(path)
        self.times, self.gaps = times, gaps
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, len(times) - 1)
        return self.source is not None

    def load(self, tracks=None):
        if not self.source or self.data or self.job:
            return
        self.message.setText("正在计算各分束长度…")
        self.retry.hide()
        stop = Event()
        future = _POOL.submit(load_muscles, self.path, stop, self.source, self.times, tracks)
        self.job = future, stop
        self.poll.start()

    def receive(self):
        if not self.job or not self.job[0].done():
            return
        future, _ = self.job
        self.poll.stop()
        self.job = None
        try:
            self.data = future.result()
        except Exception as exc:
            self.message.setText("未能读取肌肉长度。")
            self.message.setToolTip(str(exc))
            self.retry.show()
            return
        if self.data is None:
            self.message.setText("此运动没有可显示的分束长度。")
            self.retry.show()
            return
        self.pages.setCurrentIndex(1)
        self.items = list(self.data.bundles.values())
        with QSignalBlocker(self.table):
            self.table.setRowCount(len(self.items))
            for row, bundle in enumerate(self.items):
                name = QTableWidgetItem(bundle.unit.label)
                name.setToolTip(f"{bundle.unit.label}　·　{bundle.unit.key}")
                extent = QTableWidgetItem(f"{bundle.excursion:.1f}")
                extent.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, 0, name)
                self.table.setItem(row, 1, extent)
        regions = {b.unit.region for b in self.items}
        with QSignalBlocker(self.region):
            self.region.clear()
            self.region.addItem("全身", "")
            for region in _REGIONS:
                if region in regions:
                    self.region.addItem(region, region)
        self.groups()

    def groups(self):
        if not self.data:
            return
        region = self.region.currentData()
        names = dict.fromkeys(b.unit.group for b in self.items if not region or b.unit.region == region)
        with QSignalBlocker(self.group):
            self.group.clear()
            self.group.addItem("全部肌群", "")
            for group in names:
                self.group.addItem(group, group)
        self.filter_rows()

    def filter_rows(self):
        if not self.data:
            return
        region, group, query = self.region.currentData(), self.group.currentData(), self.search.text().strip().casefold()
        visible = []
        with QSignalBlocker(self.table):
            for row, bundle in enumerate(self.items):
                unit = bundle.unit
                match = ((not region or unit.region == region) and (not group or unit.group == group)
                         and query in (unit.label + unit.key).casefold())
                self.table.setRowHidden(row, not match)
                if match:
                    visible.append(row)
            row = self.table.currentRow()
            if row not in visible:
                row = visible[0] if visible else -1
            self.table.setCurrentCell(row, 0)
        self.count.setText(f"共 {len(visible)} 条分束" if visible else "未找到符合条件的分束。")
        self.content.setVisible(bool(visible))
        self.pick(row)

    def pick(self, row, *_):
        self.active = self.items[row] if self.data and row >= 0 else None
        if not self.active:
            return
        b = self.active
        self.name.setText(b.unit.label)
        self.name.setToolTip(b.unit.key)
        with QSignalBlocker(self.mode):
            self.mode.model().item(1).setEnabled(b.neutral is not None)
            if b.neutral is None:
                self.mode.setCurrentIndex(0)
        self.chart()

    def chart(self):
        b = self.active
        if not b:
            return
        mode = self.mode.currentData()
        peer = self.data.bundles.get(b.opposite)
        can_compare = bool(peer and (mode == "natural" or peer.neutral is not None))
        self.compare.setVisible(can_compare)
        series = [b, peer] if can_compare and self.compare.isChecked() else [b]
        self.lines = [(item.unit.side, item.values(mode)) for item in sorted(series, key=lambda x: x.unit.side)]
        self.trace.styles = tuple(_STYLE[side] for side, _ in self.lines)
        lines = []
        for _, values in self.lines:
            line = list(zip(self.times, values))
            for i in reversed(self.gaps):
                line.insert(i, (self.times[i], None))
            lines.append(line)
        self.trace.samples, self.trace.overlays = lines[0], lines[1:]
        self.trace.include_zero = mode == "neutral"
        summary = [f"长度范围 {b.excursion:.1f} mm", f"有效帧 {b.count} / {len(self.times)}"]
        if b.neutral is not None:
            summary.insert(0, f"中立位 {b.neutral:.1f} mm")
        self.reference.setText("　·　".join(summary))
        selected = b.values(mode)
        for button, title, i in zip(self.events, ("最短", "最长"), (b.low, b.high)):
            value = _reading(selected[i], mode)
            button.setText(f"{'左' if b.unit.side == 'l' else '右'}侧{title}　{value}\n{self.times[i]:.3f} s")
        self.scrub(self.clock.value())

    def scrub(self, i):
        if not self.active:
            return
        with QSignalBlocker(self.slider):
            self.slider.setValue(i)
        self.time.setText(f"{self.times[i]:.3f} s")
        entries = [("左" if side == "l" else "右", _reading(values[i], self.mode.currentData()))
                   for side, values in self.lines]
        self.legend.set_entries(entries, self.trace.styles)
        self.trace.cursor = self.times[i]
        self.trace.reveal(self.times[i])
        self.trace.update()
        self.preview.setEnabled(bool(np.isfinite(self.active.mm[i])))

    def locate(self, which):
        if self.active:
            self.clock.setValue((self.active.low, self.active.high)[which])

    def seek(self, stamp):
        if self.active:
            self.clock.setValue(int(np.argmin(abs(self.times - stamp))))

    def export(self):
        if not self.include.isChecked():
            return None, None
        request = self.data or (self.job[0] if self.job else None)
        focus = (self.active.unit.key, self.mode.currentData(), self.compare.isChecked()) if self.active else None
        return request, focus
