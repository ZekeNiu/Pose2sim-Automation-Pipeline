"""Native ForcePose views. Keep measurement times even when the motion clock differs."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal, QAbstractTableModel, QModelIndex
from PySide6.QtWidgets import QWidget, QVBoxLayout, QTableView, QHeaderView, QAbstractItemView, QApplication

from .lab_canvas import Trace, CurveStyle, CurveLegend
from .lab_ui import box, btn, label

_WORKERS = ThreadPoolExecutor(2, thread_name_prefix="force-reader")
STYLES = tuple(CurveStyle(color) for color in
               ("#16669b", "#a95c22", "#187e76", "#973e58", "#635399", "#906413"))
_AXES = ("内外侧 X", "垂直 Y", "前后 Z")


class Segments(QWidget):
    changed = Signal()

    def __init__(self, options, title, multiple=False):
        super().__init__()
        self.buttons = {key: btn(text, lambda k=key: self.choose(k)) for key, text in options}
        self.multiple = multiple
        self.keys = [next(iter(self.buttons))]
        self.setAccessibleName(title)
        self.setStyleSheet("""
            QWidget#group {background:#efefec;border-radius:7px}
            QPushButton {background:transparent;color:#55554f;border:1px solid transparent;
                         font-size:12px;border-radius:5px;padding:1px 6px;min-height:18px}
            QPushButton:checked {background:white;color:#242421;border-color:#dbdbd5;font-weight:600}
            QPushButton:hover {border-color:#bebab4}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(box(*self.buttons.values(), gap=1, margins=(2,2,2,2), name="group"))
        for key, button in self.buttons.items():
            button.setCheckable(True)
            button.setChecked(key in self.keys)
            button.setToolTip(title + (" · 按住 Ctrl 多选方向" if multiple else ""))

    def choose(self, key):
        if self.multiple and QApplication.keyboardModifiers() & Qt.ControlModifier:
            if key not in self.keys:
                self.keys.append(key)
            elif len(self.keys) > 1:
                self.keys.remove(key)
        else:
            self.keys = [key]
        for value, button in self.buttons.items():
            button.setChecked(value in self.keys)
        self.changed.emit()

    def currentData(self):
        return self.keys[0]


def zoom_buttons(trace):
    buttons = []
    for title, hint, factor in (("−", "缩小时间轴", 1.6), ("＋", "放大时间轴", .625), ("复位", "还原时间范围", None)):
        b = btn(title, lambda f=factor: trace.zoom(f) if f else trace.reset_range(), kind="flat")
        b.setToolTip(hint)
        b.setAccessibleName(hint)
        b.setFixedWidth(38 if factor is None else 24)
        b.setStyleSheet("QPushButton#flat {padding:0;min-height:21px;font-size:13px}")
        buttons.append(b)
    return box(*buttons, gap=0)


class ForceReader(QObject):
    """Only poll the most recent request. Superseded futures hold no Qt callback."""

    def __init__(self, parent, done):
        super().__init__(parent)
        self.done = done
        self.job = None
        self.poll = QTimer(self)
        self.poll.timeout.connect(self._poll)
        self.delay = QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self._start)

    def clear(self):
        self.delay.stop()
        self.poll.stop()
        if self.job:
            self.job[1].set()
            self.job[0].cancel()
            self.job = None

    def request(self, trial, settings, motion=None):
        self.clear()
        self.args = trial, settings, motion
        self.delay.start(140)

    def _start(self):
        from .lab_force import load_force
        trial, settings, motion = self.args
        stop = Event()
        self.job = _WORKERS.submit(load_force, trial, settings, motion=motion, stop=stop), stop
        self.poll.start(40)

    def _poll(self):
        if self.job and self.job[0].done():
            future = self.job[0]
            self.job = None
            self.poll.stop()
            if future.exception():
                import logging
                logging.getLogger(__name__).warning("ForcePose read failed: %s", future.exception())
                self.done(None)
            else:
                self.done(future.result())


class SeekTrace(Trace):
    selected = Signal(float)

    def mousePressEvent(self, event):
        super().mousePressEvent(event)
        if event.button() == Qt.LeftButton and self.samples:
            self._drag(event.position().x())

    def mouseMoveEvent(self, event):
        super().mouseMoveEvent(event)
        if event.buttons() & Qt.LeftButton:
            self._drag(event.position().x())

    def _drag(self, x):
        if self.samples:
            self.selected.emit(self.time_at(x))


def sample_lines(data, unit, axis, window=None, *, total=False):
    """Trace takes its abscissa from first/last sample. Anchor empty margins explicitly."""
    values = data.values(unit)
    linked = window is not None
    a, b = window if linked else (data.times[0], data.times[-1])
    lines = [[(a, None)] for _ in range(1 if total else 2)]
    for left, right in data.intervals if linked else [(a, b)]:
        lo = np.searchsorted(data.times, max(a, left) - 1e-8)
        hi = np.searchsorted(data.times, min(b, right) + 1e-8, side="right")
        if lo >= hi:
            continue
        for j, line in enumerate(lines):
            line.append((data.times[lo], None))
            for i in range(lo, hi):
                if i > lo and data.segments[i] != data.segments[i-1]:
                    line.append((data.times[i], None))
                v = values[i, axis + 3*j]
                line.append((data.times[i], v + values[i, axis+3] if total else v))
    for line in lines:
        line.append((b, None))
    return lines


class ForcePlot(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        self.data = self.window_range = self.stamp = self.sample_time = None
        self.axis = Segments([(i, _AXES[i]) for i in (1, 0, 2)], "受力方向", multiple=True)
        self.detail = Segments([(False, "分侧"), (True, "总力")], "受力显示")
        self.unit = Segments([(v, v) for v in ("N", "N/kg")], "受力单位")
        self.trace = SeekTrace()
        self.trace.setCursor(Qt.CrossCursor)
        self.clock = label("", "status")
        self.caption = label("受力", "status")
        self.legend = CurveLegend()
        self.zoom = zoom_buttons(self.trace)
        self.header = box(self.caption, self.axis, self.detail, self.unit, (self.legend, 1),
                          self.clock, self.zoom, gap=6)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.header)
        layout.addWidget(self.trace, 1)
        for control in (self.axis, self.unit, self.detail):
            control.changed.connect(self.redraw)

    def bind(self, data):
        self.data = data
        self.trace.set_range(None)
        self.stamp = self.window_range = self.sample_time = None
        self.redraw()

    def redraw(self):
        if self.data is None:
            self.trace.samples, self.trace.overlays = [], []
        else:
            lines = []
            for axis in self.axis.keys:
                lines.extend(sample_lines(self.data, self.unit.currentData(), axis, self.window_range,
                                          total=self.detail.currentData()))
            self.trace.samples, self.trace.overlays = lines[0], lines[1:]
            self.trace.styles = STYLES[:len(lines)]
        self.move_cursor(self.stamp, sample_time=self.sample_time)
        self.changed.emit()

    def move_cursor(self, stamp, window=None, *, sample_time=None):
        self.stamp, self.sample_time = stamp, sample_time
        if window is not None and window != self.window_range:
            self.window_range = window
            self.redraw()
            return
        self.trace.cursor = stamp
        self.trace.update()
        data = self.data
        t = stamp if sample_time is None else sample_time
        i = data.index_at(t, linked=self.window_range is not None) if data is not None and t is not None else None
        self.trace.marker_time = None if i is None else data.times[i]
        self.clock.setText("" if i is None else f"{data.times[i]:.3f} s")
        self.clock.setToolTip("受力采样时刻" if i is None or not data.edge[i] else "受力采样时刻 · 边界补帧")
        entries = []
        unit = self.unit.currentData()
        for axis in self.axis.keys if data else ():
            total = self.detail.currentData()
            for side, name in enumerate(("总力",) if total else ("左侧估算", "右侧估算")):
                if len(self.axis.keys) > 1:
                    name = name[:1] + "XYZ"[axis]
                v = "—"
                if i is not None:
                    x = data.values(unit)[i]
                    value = x[axis] + x[axis+3] if total else x[axis + 3*side]
                    v = f"{value:.{1 if unit=='N' else 3}f}"
                entries.append((name, v))
        self.legend.set_entries(entries, self.trace.styles)


class SampleTable(QAbstractTableModel):
    def __init__(self, parent):
        super().__init__(parent)
        self.series = None
        self.rows = []

    def bind(self, data, rows, unit):
        self.beginResetModel()
        self.series, self.rows, self.unit = data, rows, unit
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else 10

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return ("时间 · s", "左 X", "左 Y", "左 Z", "右 X", "右 Y", "右 Z", "片段", "原帧", "补帧")[section]
        if role == Qt.ToolTipRole and orientation == Qt.Horizontal and 1 <= section <= 6:
            return f"{'左' if section <= 3 else '右'}侧估算 · {_AXES[(section-1)%3]} · {self.unit}"

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return
        if role == Qt.TextAlignmentRole:
            return Qt.AlignCenter
        if role != Qt.DisplayRole:
            return
        i, c = self.rows[index.row()], index.column()
        data = self.series
        if c == 0:
            return f"{data.times[i]:.3f}"
        if c < 7:
            return f"{data.values(self.unit)[i, c-1]:.3f}"
        if c == 7:
            return str(data.segments[i])
        if c == 8:
            frame = data.source_frames[i]
            return f"{frame:.2f}" if frame is not None and np.isfinite(frame) else "—"
        return "是" if data.edge[i] else ""


class ForcePanel(QWidget):
    """A standalone result uses all its samples. A motion report uses the verified intervals."""
    selected = Signal(float)

    def __init__(self, preview, *, linked=False):
        super().__init__()
        self.linked = linked
        self.info = label("", "status", True)
        self.title = label("地面反作用力估算", "heading")
        self.plot = ForcePlot()
        self.plot.trace.setMinimumHeight(140)
        self.plot.trace.selected.connect(self.seek)
        self.plot.changed.connect(self.refresh)
        self.index = None
        self.data = None
        self.peaks = [btn("", lambda n=j: self.select(self.peak_indices[n])) for j in range(2)]
        self.peak_indices = []
        for b in self.peaks:
            b.setEnabled(False)
        self.view = btn("回看此刻", lambda: preview(float(self.data.times[self.index])), "play")
        self.table = QTableView()
        self.samples = SampleTable(self.table)
        self.table.setModel(self.samples)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(118)
        self.table.setStyleSheet("QTableView{border:0;background:white;selection-background-color:#ebf1ef;selection-color:#202520;font-size:13px} QHeaderView::section{background:#f5f6f3;border:0;padding:5px;font-size:12px}")
        self.table.clicked.connect(lambda ix: self.select(self.rows[ix.row()]))
        self.table.activated.connect(lambda ix: self.select(self.rows[ix.row()]))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 6, 4, 5)
        layout.setSpacing(9)
        layout.addWidget(box(self.title, None, self.view))
        layout.addWidget(self.info)
        layout.addWidget(self.plot, 3)
        layout.addWidget(box(*[(b, 1) for b in self.peaks]))
        layout.addWidget(self.table, 2)
        self.bind(None)

    def bind(self, data, trial="", can_preview=False, *, motion_times=None):
        if self.linked and data and not data.linked:
            data = None
        self.data, self.can_preview = data, can_preview
        self.motion_times = motion_times
        self.index = None
        self.view.setVisible(can_preview and bool(data and data.linked))
        self.view.setEnabled(False)
        if data:
            self.title.setText(("" if data.current else "历史记录　·　") + "地面反作用力估算")
            self.rows = np.arange(len(data.times))
            if self.linked:
                self.rows = np.concatenate([np.arange(a, b) for a, b in data.linked_slices])
            spans = "　".join(f"{data.times[g[0]]:.3f}–{data.times[g[-1]]:.3f} s" for g in np.split(
                self.rows, np.flatnonzero((np.diff(data.segments[self.rows]) != 0) | (np.diff(self.rows) > 1))+1) if len(g))
            self.info.setText(f"{trial}　·　{data.settings.camera}　·　{data.settings.mass_kg:g} kg　·　{len(self.rows)} 点　·　{spans}")
        else:
            self.title.setText("地面反作用力估算")
            self.rows = []
            self.info.clear()
        self.plot.bind(data)
        if data and len(self.rows):
            if self.linked:
                self.plot.move_cursor(None, (data.intervals[0][0], data.intervals[-1][1]))
            self.select(self.rows[0], notify=False)

    def refresh(self):
        unit = self.plot.unit.currentData()
        self.samples.bind(self.data, self.rows, unit)
        self.peak_indices = []
        if self.data is None:
            for b in self.peaks:
                b.setEnabled(False)
                b.setText("")
                b.setToolTip("")
            return
        axis = self.plot.axis.currentData()
        total = self.plot.detail.currentData()
        self.peaks[1].setVisible(not total)
        for j, b in enumerate(self.peaks):
            if j and total:
                break
            c = axis + 3*j
            values = self.data.values(unit)[:, c]
            if total:
                values = values + self.data.values(unit)[:, c + 3]
            i = self.rows[np.argmax(values[self.rows])] if len(self.rows) else None
            self.peak_indices.append(i)
            b.setEnabled(i is not None)
            if i is None:
                b.setText("—")
                continue
            value = values[i]
            name = "峰值" if axis == 1 else "最大值"
            side = "总力" if total else ("左侧估算", "右侧估算")[j]
            b.setText(f"{side} · {_AXES[axis]} {name}　{value:.{2 if unit=='N' else 3}f} {unit}　·　{self.data.times[i]:.3f} s")
            b.setToolTip("定位最大值" + (" · 边界补帧" if self.data.edge[i] else ""))
        if self.index is not None:
            self.select(self.index, notify=False)

    def seek(self, t, *, notify=True):
        i = self.data.index_at(t, linked=self.linked) if self.data else None
        if i is None:
            self.index = None
            self.plot.move_cursor(t)
            self.view.setEnabled(False)
            self.table.clearSelection()
            return
        self.select(i, notify=notify)

    def select(self, i, *, notify=True):
        if self.data is None or i is None:
            return
        self.index = i
        stamp = self.data.times[i]
        self.plot.trace.reveal(stamp)
        self.plot.move_cursor(stamp)
        can_replay = self.can_preview and self.data.index_at(stamp, linked=True) is not None
        if can_replay and self.motion_times is not None:
            can_replay = self.data.motion_index(self.motion_times, stamp) is not None
        self.view.setEnabled(can_replay)
        self.table.selectRow(int(np.searchsorted(self.rows, i)))
        if self.linked and notify:
            self.selected.emit(float(stamp))
