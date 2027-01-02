"""Read-only playback timelines and explicit live acquisition for MotionLab."""

from __future__ import annotations

from collections import deque, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer, QSignalBlocker, QEvent
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QWidget, QSlider, QVBoxLayout, QStyle, QSizePolicy, QStackedWidget

from .lab_ui import btn, box, col, combo, label, check, help_btn, icon
from .lab_projects import videos
from .lab_metrics import paired_model
from .lab_canvas import Trace, CurveLegend
from .lab_force_view import ForcePlot, ForceReader, zoom_buttons
from .lab_anatomy_view import AnatomyView
from .lab_deck import ViewDeck, split
from .lab_observer import Observer
from .lab_watch import Watch
from .lab_study import StudyPanel
from .lab_metric_dialog import MetricDialog, metric_kinds
from .lab_replay import Decoder, nearest_index, recording, version
from .lab_metrics import angular_velocity as angular_velocity


def number(value, fmt=".1f"):
    return "—" if value is None or not np.isfinite(value) else format(value, fmt)


def trend_samples(points, fields):
    """Preserve a common timeline, with gaps on each channel and shared source changes."""
    series = [[] for _ in fields]
    for i, (t, metrics, valid) in enumerate(points):
        if i and (points[i - 1][2] != valid or t - points[i - 1][0] > 0.25):
            for samples in series:
                samples.append((t, None))
        for field, samples in zip(fields, series):
            samples.append((t, metrics.get(field)))
    return series


class Scrubber(QSlider):
    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.setSliderDown(True)
            self.move_to(event)
            return
        super().mousePressEvent(event)

    def move_to(self, event):
        x = round(event.position().x())
        self.setValue(
            QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), x - 7, max(1, self.width() - 14))
        )

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self.move_to(event)
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.isSliderDown():
            self.move_to(event)
            self.setSliderDown(False)
            return
        super().mouseReleaseEvent(event)


def stream(opts, stop, pause, log, queue):
    from .live import iter_live_frames

    start = t0 = None
    for frame in iter_live_frames(opts, stop, log):
        if stop.is_set():
            break
        if t0 is None:
            t0, start = frame.time_s, time.monotonic()
        if opts.mode != "camera":
            while pause.is_set() and not stop.is_set():
                before = time.monotonic()
                stop.wait(0.035)
                start += time.monotonic() - before
            if stop.wait(max(0, start + frame.time_s - t0 - time.monotonic())):
                break
        queue.append(frame)


def export_metrics(options, stop, log):
    from .live import iter_live_frames

    for _ in iter_live_frames(options, stop, log):
        if stop.is_set():
            break
    return options.metrics_dir


class Studio(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.trial = None
        self.previous_trial = None
        self.displayed = None
        self.pool = ThreadPoolExecutor(2, thread_name_prefix="motionlab-preview")
        self.cache = OrderedDict()
        self.decoder = self.pending = self.record = self.model = None
        self.export = None
        self.seek_time = None
        self.pending_coordinate = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.queue = deque(maxlen=3)
        self.logs = deque()
        self.history = []
        self.playing = self.paused = False
        self.stream_job = None
        self.closed = False
        self.index = 0
        self.last = None
        self.times = deque(maxlen=40)
        self.mode = combo(
            [("关键点骨架", "trc"), ("OpenSim 模型", "osim"), ("视频重算", "video"), ("现场采集", "camera")]
        )
        self.mode.setFixedWidth(171)
        self.source = combo([])
        self.source.setMinimumWidth(89)
        self.save_csv = check("保存指标")
        self.export_btn = btn("导出指标", self.export_csv, "save", kind="flat")
        self.layout_btn = btn("画面", self.show_menu, "layout")
        self.play_btn = btn("播放", self.toggle_play, "play", True)
        self.end_btn = btn("停止重算", self.stop_stream, "stop")
        self.prev = btn("", lambda: self.step(-1), "prev", kind="flat")
        self.next = btn("", lambda: self.step(1), "next", kind="flat")
        self.prev.setToolTip("上一帧  ←")
        self.next.setToolTip("下一帧  →")
        self.clock = label("—", "status")
        self.clock.setMinimumWidth(105)
        self.clock.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.slider = Scrubber(Qt.Horizontal)
        self.slider.setAccessibleName("运动时间轴")
        self.slider.sliderPressed.connect(self.pause_playback)
        self.slider.valueChanged.connect(self.seek)
        self.status = label("", "muted")
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.stats = label("", "muted")
        self.status_row = box((self.status, 1), self.stats)
        self.deck = ViewDeck()
        self.bones, self.sticks = self.deck.bones, self.deck.sticks
        self.observer = Observer()
        self.observer.setMinimumWidth(240)
        self.sidebar = QStackedWidget()
        self.study = StudyPanel()
        self.sidebar.addWidget(self.observer)
        self.sidebar.addWidget(self.study)
        self.anatomy = AnatomyView(self)
        self.watch = Watch(self)
        self.muscle_request = None
        self.graph = Trace()
        self.muscle_graph = Trace()
        self.kin_toggle = check("运动学", True)
        self.muscle_toggle = check("肌肉长度")
        self.muscle_toggle.hide()
        self.kin_toggle.toggled.connect(self.toggle_kin)
        self.muscle_toggle.toggled.connect(self.toggle_muscle)
        self.overlay_pair = None
        self.manual_range = None
        self.want_force = True
        self.force_focus = None
        self.force_toggle = check("受力", True)
        self.force_toggle.hide()
        self.force_toggle.toggled.connect(self.toggle_force)
        self.force_plot = ForcePlot()
        self.force_plot.hide()
        self.force_plot.trace.selected.connect(self.seek_force)
        self.traces = (self.graph, self.muscle_graph, self.force_plot.trace)
        for trace in self.traces:
            trace.rangeChanged.connect(self.zoom_time)
        self.force_plot.changed.connect(self.force_changed)
        self.force_reader = ForceReader(self, self.set_force)
        self.chart_title = label("", "status")
        self.chart_title.setMaximumWidth(350)
        self.legend = CurveLegend()
        self.compare_btn = btn("选择指标", lambda: self.select_metrics(chart=0), "tune", kind="flat")
        self.compare_btn.setToolTip("选择一条或多条同一单位的曲线")
        self.compare_btn.setEnabled(False)
        a = self.anatomy
        self.headers = (box(self.chart_title, (self.legend, 1), gap=6),
                        box(a.title, a.unit, (a.legend, 1), gap=6), self.force_plot.header)
        self.force_choose = btn("选择指标", lambda: self.select_metrics(chart=2), "tune", kind="flat")
        selectors = (self.compare_btn, a.choose, self.force_choose)
        for control in (self.force_plot.axis, self.force_plot.detail, self.force_plot.unit):
            control.hide()
        self.force_changed()
        self.overlay_buttons = tuple(btn("叠加对比", lambda j=i: self.toggle_overlay(j), kind="flat")
                                     for i in range(3))
        self.toggles = (self.kin_toggle, self.muscle_toggle, self.force_toggle)
        self.axes = tuple(label("", "muted") for _ in self.traces)
        self.zoomers = (zoom_buttons(self.graph), zoom_buttons(self.muscle_graph), self.force_plot.zoom)
        self.rows = (col(self.headers[0], (self.graph, 1), gap=1),
                     col(self.headers[1], (self.muscle_graph, 1), gap=1), self.force_plot)
        self.chart = col(*[(row, 1) for row in self.rows], gap=3)
        self.rows[1].hide()
        self.arrangement = None
        self.chart.installEventFilter(self)
        for i, (header, toggle, axis) in enumerate(zip(self.headers, self.toggles, self.axes)):
            axis.hide()
            header.layout().insertWidget(0, axis)
            close = btn("", toggle.click, "close", kind="help")
            close.setFixedSize(22, 22)
            close.setToolTip(f"关闭{toggle.text()}图")
            close.setAccessibleName(close.toolTip())
            if i < 2:
                header.layout().addWidget(self.zoomers[i])
                self.traces[i].installEventFilter(self)
                self.traces[i].setCursor(Qt.CrossCursor)
            header.layout().addWidget(selectors[i])
            header.layout().addWidget(self.overlay_buttons[i])
            header.layout().addWidget(close)
        self.viewer = split(self.deck, self.sidebar, sizes=[760, 282])
        self.viewer.setStretchFactor(0, 1)
        self.viewer.setStretchFactor(1, 0)
        self.transport = box(
            self.play_btn, self.end_btn, self.prev, (self.slider, 1), self.next, self.clock, gap=6
        )
        self.chart_tools = box(label("曲线", "muted"), *self.toggles, None, gap=14)
        self.splitter = split(
            col((self.viewer, 1), self.transport, self.chart_tools, gap=4), self.chart, vertical=True, sizes=[490, 148]
        )
        self.help = help_btn(
            self,
            "回放和画面布局",
            "选择已有的轨迹或模型会自动显示第一帧。拖动时间轴、点击下方曲线或按左右方向键逐帧检查，空格播放或暂停。\n\n"
            "按住骨架拖动可旋转，滚轮缩放，双击复位。旋转时暂停动作，便于观察同一姿势。\n\n"
            "点每张图的「选择指标」，可以选择一条或多条同单位的曲线。\n\n"
            "在 OpenSim 画面右上角打开图层。选中肌肉后可查看各束长度，或用「肌肉长度」跨部位比较。\n\n"
            "点「叠加对比」可选择另一类指标使用右轴，点「取消叠加」恢复上下分图。滚轮缩放时间，右键拖动平移，双击复位。\n\n"
            "拖动画面标题可以交换位置，拖动分隔线调整大小。用「画面」菜单添加或关闭机位、三维视图和曲线。\n\n"
            "原片优先按轨迹、同步和人物匹配记录核对。无法确认帧号时默认留空。可在「画面」里选择按时间估看，未核对的画面不能用于逐帧比较。\n\n"
            "视频重算会重新识别人体。现场采集打开实时监控，关闭窗口后仍可在主窗口停录。",
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(
            box(self.mode, (self.source, 1), self.export_btn, self.save_csv,
                self.layout_btn, self.help, gap=7)
        )
        layout.addWidget(self.status_row)
        layout.addWidget(self.splitter, 1)
        self.mode.currentIndexChanged.connect(self.reload)
        self.source.currentIndexChanged.connect(self.source_changed)
        self.observer.changed.connect(self.replot)
        self.deck.changed.connect(self.request_images)
        for w in (self.sticks, self.bones):
            w.picked.connect(self.observer.pick)
            w.installEventFilter(self)
        for seq, action in (
            ("Space", self.toggle_play),
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
        ):
            key = QShortcut(QKeySequence(seq), self, activated=action)
            key.setContext(Qt.WidgetWithChildrenShortcut)
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.status_row.hide()
        self.end_btn.hide()

    def status_text(self, text=""):
        self.status.setText(text[:82])
        self.status.setToolTip(text)
        self.status_row.setVisible(bool(text or self.stats.text()))

    def seek_force(self, stamp):
        if self.record and self.force_plot.data:
            data = self.force_plot.data
            sample = data.index_at(stamp, linked=True)
            if sample is None:
                return
            stamp = float(data.times[sample])
            i = data.motion_index(self.record.times, stamp)
            if i is None:
                return
            self.pause_playback()
            self.seek(i)
            self.focus_sample(stamp, data)

    def zoom_time(self, window):
        self.manual_range = window
        for graph in self.traces:
            graph.set_range(window)
        self.replot()

    def focus_sample(self, stamp, data):
        self.force_focus = (data.result.output_dir, float(stamp))
        if self.record and self.force_plot.data:
            self.replot()

    def refresh_force(self, data, motion):
        self.force_reader.clear()
        self.set_force(None)
        if self.closed or not self.record or not self.source.currentData() or not data or not data.current:
            return
        source = Path(self.source.currentData())
        if motion == source:
            self.set_force(data)
        else:
            self.force_reader.request(self.trial, data.settings, source)

    def set_force(self, data):
        valid = bool(data and data.linked and self.record)
        if not valid:
            self.watch.reset(force_only=True)
        self.force_plot.bind(data if valid else None)
        self.force_toggle.setVisible(valid)
        if valid:
            self.force_toggle.setToolTip(f"地面反作用力估算 · {data.settings.camera}")
            with QSignalBlocker(self.force_toggle):
                self.force_toggle.setChecked(self.want_force)
        self.arrange(reopen=valid and self.want_force and not self.kin_toggle.isChecked()
                     and not self.muscle_toggle.isChecked())
        if valid:
            self.replot()

    def toggle_force(self, value):
        self.want_force = value
        self.arrange(reopen=value)
        self.replot()

    def toggle_kin(self, value):
        self.arrange(reopen=value)
        self.replot()

    def toggle_muscle(self, value):
        if value and not self.anatomy.curves:
            self.pause_playback()
            self.anatomy.load(compare=True)
        else:
            if not value:
                self.anatomy.want_compare = False
                self.anatomy.follow(False)
            self.show_muscles(value)

    def show_muscles(self, visible):
        with QSignalBlocker(self.muscle_toggle):
            self.muscle_toggle.setChecked(visible)
        self.arrange(reopen=visible)
        self.replot()

    def select_metrics(self, *, chart=None, primary=None):
        from .inline_panel import present_inline

        if not metric_kinds(self, chart=chart, primary=primary):
            return False
        if getattr(self, "metric_editor", None):
            return True
        self.pause_playback()
        self.anatomy.overlay.close_panel()
        self.metric_editor = picker = MetricDialog(self, chart=chart, primary=primary)

        def finish(accepted):
            self.metric_editor = None
            if accepted:
                picker.commit()
            elif chart == 1 and not self.anatomy.curves:
                self.show_muscles(False)

        picker.finished.connect(finish)
        present_inline(self, picker)
        picker.query.setFocus()
        return True

    def toggle_overlay(self, primary):
        if self.overlay_pair and primary == self.overlay_pair[0]:
            self.overlay_pair = None
            self.arrange()
            self.replot()
        else:
            self.select_metrics(primary=primary)

    def set_overlay(self, primary, secondary):
        if primary == secondary or not {primary, secondary} <= {0, 1, 2}:
            raise ValueError("请选择两类不同指标")
        self.overlay_pair = (primary, secondary)
        for i in self.overlay_pair:
            with QSignalBlocker(self.toggles[i]):
                self.toggles[i].setChecked(True)
        if 2 in self.overlay_pair:
            self.want_force = True
        self.arrange(reopen=True)
        self.replot()

    def force_changed(self):
        f = self.force_plot
        direction = {0: "内外侧", 1: "垂直", 2: "前后"}
        name = direction[f.axis.keys[0]] + "受力" if len(f.axis.keys) == 1 else "受力"
        f.caption.setText(f"{name}   {f.unit.currentData()}")
        for trace in self.traces[:2]:
            if trace.secondary is self.force_plot.trace:
                trace.update()

    def arrange(self, *_args, reopen=False):
        shown = [i for i, flag in enumerate(self.toggles) if flag.isChecked() and
                 (i == 0 or (i == 1 and self.anatomy.curves) or (i == 2 and self.force_plot.data))]
        if self.overlay_pair and not set(self.overlay_pair) <= set(shown):
            self.overlay_pair = None
        dual = self.overlay_pair is not None
        if dual:
            shown = [*self.overlay_pair, *(i for i in shown if i not in self.overlay_pair)]
        for i, button in enumerate(self.overlay_buttons):
            button.setVisible(bool(metric_kinds(self, primary=i))
                              and (not dual or i != self.overlay_pair[1]))
            button.setText("取消叠加" if dual and i == self.overlay_pair[0] else "叠加对比")
        layout = (tuple(shown), dual) if shown else None
        old = self.arrangement
        self.arrangement = layout
        if reopen and shown:
            self.chart.show()
        if layout == old and shown:
            return
        primary, secondary = shown[:2] if dual else (-1, -1)
        visible = [i for i in shown if i != secondary]
        # Keep both axis controls directly above the shared plot.
        for i, (header, row) in enumerate(zip(self.headers, self.rows)):
            if header.parentWidget() != row:
                row.layout().insertWidget(0, header)
                header.show()
            row.setVisible(i in visible)
        if dual:
            self.rows[primary].layout().insertWidget(1, self.headers[secondary])
            self.headers[secondary].show()
        for pos, i in enumerate(visible):
            self.chart.layout().insertWidget(pos, self.rows[i], 1)
        for i, (trace, axis) in enumerate(zip(self.traces, self.axes)):
            trace.setVisible(i != secondary)
            trace.show_time = bool(visible) and i == visible[-1]
            trace.secondary = self.traces[secondary] if i == primary else None
            trace.reserve_right = dual
            # At 1060 × 705 the splitter has 478 px for the viewer and plots.
            # Three headers leave only 16 px of data per plot plus its axes.
            if len(visible) == 3:
                trace.setMinimumHeight(54 if trace.show_time else 36)
            else:
                trace.setMinimumHeight(82 if trace.show_time else 57)
            trace.update()
            axis.setVisible(i in (primary, secondary))
            axis.setText("右轴" if i == secondary else "左轴")
            self.zoomers[i].setVisible(bool(shown) and i == shown[0])
        if not shown:
            self.chart.hide()
            return
        if old and len(old[0]) == len(shown) and old[1] == dual:
            return
        a, b = self.splitter.sizes()
        target = (208 if len(shown) == 2 else 295) if dual else (155, 266, 324)[len(shown)-1]
        if a + b > 0:
            self.splitter.setSizes([max(160, a+b-target), target])

    def eventFilter(self, obj, e):
        if obj is self.chart and e.type() == QEvent.Show and self.arrangement is None:
            if not self.kin_toggle.isChecked():
                self.kin_toggle.setChecked(True)
            else:
                self.arrange()
        if hasattr(self, "bones") and obj in (self.bones, self.sticks) and e.type() == QEvent.MouseButtonPress:
            self.pause_playback()
        if obj in (self.graph, self.muscle_graph) and e.type() in (QEvent.MouseButtonPress, QEvent.MouseMove):
            if self.record and e.buttons() & Qt.LeftButton and obj.samples:
                self.pause_playback()
                self.seek(nearest_index(self.record.times, obj.time_at(e.position().x())))
        return super().eventFilter(obj, e)

    def show_menu(self):
        def reset_sizes():
            self.viewer.setSizes([750, 285])
            self.splitter.setSizes([475, 155])

        self.deck.menu(self.layout_btn, self.mode.currentData() in ("trc", "osim"), self.chart, reset_sizes)

    def hideEvent(self, event):
        if getattr(self, "metric_editor", None):
            self.metric_editor.reject()
        self.pause_playback()
        self.stop_stream()
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        if not self.closed and self.trial and not self.record and not self.pending:
            if self.mode.model().item(self.mode.currentIndex()).isEnabled():
                self.source_changed()
            else:
                self.reload()

    def shutdown(self):
        self.closed = True
        self.timer.stop()
        self.stop_stream()
        self.release_file()
        if self.export:
            self.export[1].set()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def release_file(self):
        if getattr(self, "metric_editor", None):
            self.metric_editor.reject()
        self.manual_range = None
        for graph in self.traces:
            graph.set_range(None)
            graph.domain = None
        self.force_focus = None
        self.muscle_request = self.overlay_pair = None
        self.watch.reset()
        self.anatomy.clear()
        self.muscle_toggle.hide()
        with QSignalBlocker(self.muscle_toggle), QSignalBlocker(self.kin_toggle):
            self.muscle_toggle.setChecked(False)
            self.kin_toggle.setChecked(True)
        self.muscle_graph.samples, self.muscle_graph.overlays = [], []
        self.force_reader.clear()
        self.record = self.model = None
        self.set_force(None)
        if self.pending:
            self.pending[1].set()
            self.pending[0].cancel()
            self.pending = None
        if self.decoder:
            self.decoder.close()
            self.decoder = None
        self.displayed = None
        self.playing = False

    def open_mode(self, mode, path=None, stamp=None, coordinate=None):
        with QSignalBlocker(self.mode):
            self.mode.setCurrentIndex(self.mode.findData(mode))
        self.reload(path if isinstance(path, str) else None, stamp, coordinate)

    def reload(self, path=None, stamp=None, coordinate=None):
        if not self.trial or self.closed:
            return
        self.stop_stream()
        changed = self.previous_trial != self.trial
        if changed:
            self.release_file()
            self.cache.clear()
            self.previous_trial = self.trial
            self.seek_time = None
            self.empty("载入中…")
        elif self.record:
            self.seek_time = float(self.record.times[self.index])
        if stamp is not None:
            self.seek_time = stamp
        self.pending_coordinate = coordinate
        sources = {
            "trc": sorted(
                (self.trial / "pose-3d").glob("*.trc"),
                key=lambda p: ("LSTM" in p.name, "filt" not in p.name, p.name),
            ),
            "osim": sorted(p for p in (self.trial / "kinematics").glob("*.mot") if paired_model(p)),
        }
        files = videos(self.trial)
        with QSignalBlocker(self.mode):
            for index, key in enumerate(("trc", "osim", "video")):
                self.mode.model().item(index).setEnabled(bool(files if key == "video" else sources[key]))
            if not self.mode.model().item(self.mode.currentIndex()).isEnabled():
                self.mode.setCurrentIndex(
                    next((i for i in range(4) if self.mode.model().item(i).isEnabled()), 3)
                )
        mode = self.mode.currentData()
        with QSignalBlocker(self.source):
            self.source.clear()
            for p in sources.get(mode, []):
                self.source.addItem(p.stem, str(p))
            if mode == "video":
                self.source.addItem(f"原始录像 · {len(files)} 个机位")
            if mode == "camera":
                self.source.addItem("使用「视频」页已添加的设备")
            self.source.setEnabled(len(sources.get(mode, [])) > 1)
            self.source.setCurrentIndex(max(0, self.source.findData(path)) if path else 0)
        from .lab_trial_view import display_views
        self.deck.configure(display_views(self.trial, len(files)) if mode != "camera" else [], reset=changed)
        self.source_changed()

    def source_changed(self):
        if self.closed or self.trial is None:
            return
        if self.record and self.seek_time is None:
            self.seek_time = float(self.record.times[self.index])
        self.stop_stream()
        self.release_file()
        self.index = 0
        self.last = None
        self.history = []
        self.graph.samples = []
        self.graph.overlays = []
        self.graph.cursor = None
        self.graph.update()
        self.chart_title.clear()
        self.legend.set_entries([])
        self.compare_btn.setEnabled(False)
        self.stats.clear()
        self.clock.clear()
        self.sticks.center = None
        mode = self.mode.currentData()
        file_mode = mode in ("trc", "osim")
        self.save_csv.setVisible(not file_mode)
        self.export_btn.setVisible(mode == "trc")
        self.export_btn.setEnabled(False)
        self.slider.setVisible(file_mode)
        for w in (self.prev, self.next):
            w.setVisible(file_mode)
            w.setEnabled(False)
        self.play_btn.setEnabled(False)
        self.slider.setEnabled(False)
        self.layout_btn.setEnabled(True)
        self.source.setToolTip(self.source.currentText())
        self.observer.update_values({})
        self.caption = "OpenSim 模型" if mode == "osim" else "关键点骨架"
        self.deck.main.header.text.setText(self.caption)
        self.set_play_label("播放" if file_mode else "连接设备" if mode == "camera" else "重算")
        self.status_text()
        if not file_mode:
            self.empty(
                "请在视频页添加设备"
                if mode == "camera" and not self.host.addresses.toPlainText().strip()
                else "等待采集"
                if mode == "camera"
                else "准备重算"
            )
            self.play_btn.setEnabled(mode != "camera" or bool(self.host.addresses.toPlainText().strip()))
            self.observer.use_points(allow_space=mode == "camera" or len(self.deck.tiles) >= 2)
            self.replot()
            if mode == "video" and self.isVisible():
                self.decoder = Decoder(self.trial, None)
                self.request_images()
            return
        if not self.isVisible():
            return
        if not self.source.currentData():
            self.empty("未找到可用运动数据")
            return
        self.clear_camera_views()
        path = Path(self.source.currentData())
        try:
            key = version(path)
            if key in self.cache:
                self.ready(self.cache[key])
                return
            stop = threading.Event()
            self.pending = (self.pool.submit(recording, path, stop), stop, key)
            self.deck.main.header.text.setText("载入" + self.caption + "…")
            self.locating()
        except Exception as e:
            self.empty(str(e))

    def empty(self, message):
        self.sticks.points = {}
        self.sticks.message = message
        self.sticks.update()
        self.deck.canvas.setCurrentWidget(self.sticks)
        self.clear_camera_views()

    def clear_camera_views(self):
        self.deck.show_images({})
        for i, tile in enumerate(self.deck.tiles):
            tile.header.text.setText(self.deck.names[i])
            tile.view.setToolTip("")
            tile.view.setAccessibleDescription("")

    def focus_muscle(self, key, mode, source, tracks):
        if self.pending:
            self.muscle_request = key, mode, source, tracks
            return
        if (not self.record or not self.model or self.model["source"] != source
                or not np.array_equal(self.record.times, tracks["times"])):
            self.host.message("运动文件或模型有变化，请重新打开肌肉长度报告。")
            return
        self.anatomy.load(on_ready=lambda: self.anatomy.show_track(key, mode), tracks=tracks)

    def ready(self, data):
        if data is None:
            return
        self.record = data
        for graph in self.traces:
            graph.domain = (data.times[0], data.times[-1])
        self.model = data.model
        self.history = data.history
        if data.model is not None:
            self.bones.load(data.model)
            self.anatomy.overlay.show()
            self.muscle_toggle.show()
            self.deck.canvas.setCurrentWidget(self.bones)
            self.observer.use_mot(data.mot, prepared=(data.catalog, data.history))
            if self.pending_coordinate:
                self.observer.select_coordinate(*self.pending_coordinate)
        else:
            self.observer.use_points({m for frame in data.points for m in frame})
            self.deck.canvas.setCurrentWidget(self.sticks)
        self.pending_coordinate = None
        self.arrange()
        self.deck.main.header.text.setText(self.caption)
        self.status_text()
        self.play_btn.setEnabled(True)
        self.slider.setEnabled(True)
        self.export_btn.setEnabled(not self.export)
        self.decoder = Decoder(self.trial, data.track) if self.deck.tiles else None
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, len(data.times) - 1)
        i = nearest_index(data.times, self.seek_time) if self.seek_time is not None else 0
        self.seek_time = None
        self.index = i
        self.seek(i)
        if self.muscle_request:
            request, self.muscle_request = self.muscle_request, None
            self.focus_muscle(*request)
        force = getattr(self.host, "force", None)
        if force and force.trial == self.trial and force.data and force.data.current:
            # The same filename may have been replaced by a new reconstruction.
            self.force_reader.request(self.trial, force.data.settings, Path(self.source.currentData()))

    def locating(self):
        for i in self.deck.visible:
            checking = self.decoder and self.decoder.track and i not in self.decoder.checks
            self.deck.tiles[i].header.text.setText(self.deck.names[i] + (" · 正在核对录像" if checking else " · 定位中"))

    def request_images(self):
        if self.record and self.decoder and self.index < len(self.record.times):
            self.decoder.request(
                self.index,
                float(self.record.times[self.index]),
                self.record.raw_ids[self.index],
                self.deck.visible,
                self.deck.unsynced,
            )
            if not self.playing and self.displayed != self.decoder.last_key:
                self.locating()
        elif self.decoder and self.mode.currentData() == "video":
            self.decoder.request(0, 0, None, self.deck.visible, True)
        elif self.last:
            self.paint_live(self.last)

    def seek(self, i):
        if self.record is None:
            return
        if self.index != i:
            self.force_focus = None
        i = self.index = max(0, min(len(self.history) - 1, int(i)))
        if self.manual_range:
            a, b = self.manual_range
            t = self.record.times[i]
            if not a <= t <= b:
                left = max(self.record.times[0], min(t-(b-a)*.5, self.record.times[-1]-(b-a)))
                self.manual_range = (left, left + b-a)
        with QSignalBlocker(self.slider):
            self.slider.setValue(i)
        self.prev.setEnabled(i > 0)
        self.next.setEnabled(i < len(self.history) - 1)
        self.clock.setText(f"{i + 1}/{len(self.history)}　{self.record.times[i]:.3f} s")
        if self.model is not None:
            self.bones.index = i
            self.bones.update()
        else:
            self.sticks.points = self.record.points[i]
            self.sticks.message = "此帧轨迹缺测"
            self.sticks.update()
        self.request_images()
        self.replot()

    def step(self, delta):
        if self.record:
            self.pause_playback()
            self.seek(self.index + delta)

    def set_play_label(self, text, symbol="play"):
        self.play_btn.setText(text)
        self.play_btn.setIcon(icon(symbol, "white"))

    def toggle_play(self):
        if not self.play_btn.isEnabled():
            return
        if self.record is not None:
            if self.playing:
                self.pause_playback()
                return
            if self.index == len(self.history) - 1:
                self.seek(0)
            self.origin = time.monotonic() - self.record.times[self.index]
            self.playing = True
            self.set_play_label("暂停", "pause")
        elif self.stream_job:
            if self.mode.currentData() == "camera":
                self.stop_stream()
                self.status_text("已断开，录像文件将在释放设备后写完。")
            elif self.pause_event.is_set():
                self.pause_event.clear()
                self.set_play_label("暂停", "pause")
            else:
                self.pause_event.set()
                self.set_play_label("继续")
        else:
            self.start_stream()

    def pause_playback(self):
        if self.record:
            self.playing = False
            self.set_play_label("播放")
            self.request_images()

    def start_stream(self):
        mode = self.mode.currentData()
        if mode == "camera":
            self.host.open_monitor(project=True, sources=self.host.device_picker.capture_sources(),
                                   with_data=self.save_csv.isChecked())
            return
        if mode not in ("video", "camera"):
            return
        opts = self.host.preview_options(mode, self.trial, None, self.save_csv.isChecked())
        ids = opts.validate()
        self.release_file()
        from .lab_trial_view import display_views
        self.stream_keys = list(ids)
        self.deck.configure(display_views(self.trial, len(ids)))
        self.deck.show_images({})
        self.observer.use_points(allow_space=len(ids) > 1)
        self.history = deque(maxlen=1800)
        self.replot()
        self.queue = deque(maxlen=3)
        self.times.clear()
        self.last = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.sticks.center = None
        self.empty("正在准备画面…")
        self.status_text("正在连接设备…" if mode == "camera" else "正在载入姿态模型…")
        self.save_csv.setEnabled(False)
        self.end_btn.setVisible(mode == "video")
        self.set_play_label("断开设备", "stop") if mode == "camera" else self.set_play_label("暂停", "pause")
        self.stream_job = self.pool.submit(
            stream, opts, self.stop_event, self.pause_event, self.logs.append, self.queue
        )

    def stop_stream(self):
        if self.stream_job is None:
            return
        self.stop_event.set()
        self.pause_event.clear()
        self.stream_job = None
        self.end_btn.hide()
        self.save_csv.setEnabled(True)
        self.set_play_label("连接设备" if self.mode.currentData() == "camera" else "重算")

    def paint_live(self, frame):
        keys = self.stream_keys
        self.deck.show_images(
            {i: (self.deck.names[i], frame.images.get(k)) for i, k in enumerate(keys)},
            {i: frame.points2d.get(k, {}) for i, k in enumerate(keys)},
        )

    def tick_stream(self):
        if self.queue:
            while self.queue:
                frame = self.queue.popleft()
                self.history.append((frame.time_s, frame.metrics, frame.trusted))
                self.last = frame
                self.times.append(time.monotonic())
            self.sticks.points = frame.points3d
            self.sticks.message = "当前只有二维画面" if not frame.trusted else "缺少三维关键点"
            self.paint_live(frame)
            self.clock.setText(f"{frame.time_s:.3f} s")
            rate = (len(self.times) - 1) / max(0.001, self.times[-1] - self.times[0])
            quality = f"　{frame.reprojection_px:.1f} px" if frame.reprojection_px is not None else ""
            if frame.skew_ms is not None:
                quality += f"　时差 {frame.skew_ms:.1f} ms"
            self.stats.setText(f"{frame.backend}　{rate:.1f} 帧/秒" + quality)
            self.status_text(frame.status)
            self.replot()
        if self.stream_job.done():
            error = self.stream_job.exception()
            self.stop_stream()
            if error:
                self.host.message(str(error))
                self.status_text(str(error))
                self.empty("请检查输入和姿态模型")
            elif not self.last:
                self.status_text("未收到有效画面，请检查视频或设备。")

    def export_csv(self):
        if self.export or not self.record or self.model is not None:
            return
        opts = self.host.preview_options("trc", self.trial, self.source.currentData(), True)
        stop = threading.Event()
        self.export_btn.setEnabled(False)
        self.export = (self.pool.submit(export_metrics, opts, stop, self.logs.append), stop)
        self.host.message("正在导出当前轨迹的逐帧指标…")

    def tick(self):
        if self.closed:
            return
        self.anatomy.poll()
        while self.logs:
            self.host.message(self.logs.popleft())
        if self.export and self.export[0].done():
            job, self.export = self.export[0], None
            self.export_btn.setEnabled(self.record is not None)
            if job.exception():
                self.host.alert(str(job.exception()))
            else:
                self.host.message(f"逐帧指标已保存到 {job.result()}")
        if self.stream_job:
            self.tick_stream()
        if self.pending and self.pending[0].done():
            job, _, key = self.pending
            self.pending = None
            try:
                result = job.result()
                if result is not None:
                    self.cache[key] = result
                    while len(self.cache) > 3:
                        self.cache.popitem(last=False)
                    self.ready(result)
            except Exception as exc:
                self.release_file()
                self.deck.main.header.text.setText(self.caption)
                self.empty("无法读取文件")
                self.status_text(str(exc))
                self.host.message(str(exc))
        if self.decoder:
            try:
                decoded = self.decoder.poll()
                if decoded:
                    key, images = decoded
                    if key == self.decoder.last_key or (self.playing and key[3:] == self.decoder.last_key[3:]):
                        self.displayed = key
                        self.deck.show_images(images)
                        for i, tile in enumerate(self.deck.tiles):
                            name, image = images.get(i, ("", None))
                            explanation = self.decoder.guidance(i, key[2]) if self.record else ""
                            tile.view.setToolTip(explanation)
                            tile.view.setAccessibleDescription(explanation)
                            if image is not None:
                                suffix = "首帧" if self.mode.currentData() == "video" else name.partition("·")[2].strip()
                                name = self.deck.names[i] + (f" · {suffix}" if suffix else "")
                            tile.header.text.setText(name if image is not None else self.deck.names[i])
            except Exception as exc:
                self.decoder.close()
                self.decoder = None
                self.clear_camera_views()
                self.status_text("原片解码失败，仍可查看骨架。")
                self.host.message(str(exc))
        if self.playing and self.record:
            stamp = time.monotonic() - self.origin
            i = max(0, int(np.searchsorted(self.record.times, stamp, side="right") - 1))
            if i != self.index:
                self.seek(i)
            if i == len(self.history) - 1:
                self.pause_playback()

    def replot(self):
        joints = self.observer.joints
        self.sticks.joints = set()
        self.bones.joints = joints if self.anatomy.picker.joints else set()
        self.sticks.update()
        if self.model is not None:
            self.bones.update()
        if not self.history:
            points = []
            current = {}
            self.graph.cursor = None
        elif self.record:
            now = self.record.times[self.index]
            times = self.record.times
            start = min(max(times[0], now - 5), max(times[0], times[-1] - 10))
            a, b = np.searchsorted(times, [start, start + 10 + 1e-6])
            if self.manual_range:
                a = max(0, int(times.searchsorted(self.manual_range[0]))-1)
                b = min(len(times), int(times.searchsorted(self.manual_range[1], side="right"))+1)
                for trace in self.traces:
                    trace.set_range(self.manual_range)
            points = self.history[a:b]
            current = self.history[self.index][1]
            self.graph.cursor = self.muscle_graph.cursor = now
            if self.force_plot.data is not None and points:
                force_stamp = now
                if self.force_focus:
                    run, stamp = self.force_focus
                    data = self.force_plot.data
                    if run == data.result.output_dir and data.motion_index(times, stamp) == self.index:
                        force_stamp = stamp
                self.force_plot.move_cursor(now, (points[0][0], points[-1][0]), sample_time=force_stamp)
        else:
            recent = list(self.history)
            points = [p for p in recent if p[0] >= recent[-1][0] - 10]
            current = recent[-1][1]
            self.graph.cursor = None
        self.observer.update_values(current)
        self.watch.update()
        if self.anatomy.curves and self.record and self.history and self.muscle_toggle.isChecked():
            self.anatomy.plot(a, b)
        comparing = bool(self.observer.comparison)
        self.compare_btn.setEnabled(bool(self.observer._catalog))
        if comparing:
            title, entries = self.observer.comparison_labels(current)
        else:
            unit = self.observer.unit
            value = number(current.get(self.observer.field), ".1f" if unit.startswith("°") else ".2f")
            title = f"{self.observer.title}   {value} {unit}" if self.observer.field else ""
            entries = []
        self.chart_title.setText(title)
        self.chart_title.setToolTip(title)
        self.graph.styles = self.observer.plot_styles
        tone = self.graph.styles[0].color if not comparing and self.graph.styles else ""
        if tone != getattr(self, "_chart_tone", ""):
            self._chart_tone = tone
            self.chart_title.setStyleSheet(f"color:{tone};font-weight:600" if tone else "")
        self.legend.set_entries(entries, self.graph.styles if entries else ())
        series = trend_samples(points, self.observer.plot_fields)
        self.graph.samples = series[0] if series else []
        self.graph.overlays = series[1:]
        self.graph.update()
