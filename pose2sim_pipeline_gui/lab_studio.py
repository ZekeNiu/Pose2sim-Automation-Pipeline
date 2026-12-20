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
from PySide6.QtWidgets import QWidget, QSlider, QVBoxLayout, QStyle, QSizePolicy

from .lab_ui import btn, box, col, combo, label, check, help_btn, icon
from .lab_projects import videos
from .lab_metrics import paired_model
from .lab_canvas import Trace, CurveLegend
from .lab_deck import ViewDeck, split
from .lab_observer import Observer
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
            [("关键点骨架", "trc"), ("OpenSim 骨骼", "osim"), ("视频重算", "video"), ("现场采集", "camera")]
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
        self.graph = Trace()
        self.chart_title = label("", "status")
        self.chart_title.setMaximumWidth(350)
        self.legend = CurveLegend()
        self.compare_btn = btn("比较曲线", self.observer.choose_comparison, "tune", kind="flat")
        self.compare_btn.setToolTip("独立选择 2 至 4 条同一单位的曲线")
        self.compare_btn.setEnabled(False)
        self.follow_btn = btn("跟随读数", lambda: self.observer.set_comparison(()), kind="flat")
        self.follow_btn.setToolTip("结束比较，恢复点击读数切换单条曲线")
        self.follow_btn.hide()
        self.chart = col(
            box(self.chart_title, (self.legend, 1), self.follow_btn, self.compare_btn, gap=6), self.graph, gap=2
        )
        self.graph.installEventFilter(self)
        self.graph.setCursor(Qt.PointingHandCursor)
        self.viewer = split(self.deck, self.observer, sizes=[760, 282])
        self.viewer.setStretchFactor(0, 1)
        self.viewer.setStretchFactor(1, 0)
        self.transport = box(
            self.play_btn, self.end_btn, self.prev, (self.slider, 1), self.next, self.clock, gap=6
        )
        self.splitter = split(
            col((self.viewer, 1), self.transport, gap=5), self.chart, vertical=True, sizes=[490, 148]
        )
        self.help = help_btn(
            self,
            "回放和画面布局",
            "选择已有的轨迹或模型会自动显示第一帧。拖动时间轴、点击下方曲线或按左右方向键逐帧检查，空格播放或暂停。\n\n"
            "按住骨架拖动可旋转，滚轮缩放，双击复位。旋转时暂停动作，便于观察同一姿势。\n\n"
            "默认点击读数切换下方曲线。点「比较曲线」独立选择 2 至 4 条同一单位的曲线。点「跟随读数」恢复单条显示。\n\n"
            "拖动画面标题可以交换位置，拖动分隔线调整大小。用「画面」菜单添加或关闭机位、三维视图和曲线。\n\n"
            "原片优先按轨迹、同步和人物匹配记录核对。无法确认帧号时默认留空。可在「画面」里选择按时间估看，未核对的画面不能用于逐帧比较。\n\n"
            "视频重算会重新识别每帧人体。现场采集需要先在视频页添加设备。切换模式或离开页面会结束采集并关闭录像。",
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(
            box(self.mode, (self.source, 1), self.export_btn, self.save_csv, self.layout_btn, self.help, gap=7)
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

    def eventFilter(self, obj, e):
        if hasattr(self, "bones") and obj in (self.bones, self.sticks) and e.type() == QEvent.MouseButtonPress:
            self.pause_playback()
        if obj is getattr(self, "graph", None) and e.type() in (QEvent.MouseButtonPress, QEvent.MouseMove):
            if self.record and e.buttons() & Qt.LeftButton and self.graph.samples:
                self.pause_playback()
                k = max(0, min(1, (e.position().x() - 56) / max(1, self.graph.width() - 80)))
                a, b = self.graph.samples[0][0], self.graph.samples[-1][0]
                self.seek(nearest_index(self.record.times, a + k * (b - a)))
        return super().eventFilter(obj, e)

    def show_menu(self):
        def reset_sizes():
            self.viewer.setSizes([750, 285])
            self.splitter.setSizes([475, 155])

        self.deck.menu(self.layout_btn, self.mode.currentData() in ("trc", "osim"), self.chart, reset_sizes)

    def hideEvent(self, event):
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
        if self.pending:
            self.pending[1].set()
            self.pending[0].cancel()
            self.pending = None
        if self.decoder:
            self.decoder.close()
            self.decoder = None
        self.displayed = None
        self.playing = False
        self.record = self.model = None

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
        self.deck.configure([p.stem for p in files] if mode != "camera" else [], reset=changed)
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
        self.follow_btn.hide()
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
        self.caption = "OpenSim 骨骼" if mode == "osim" else "关键点骨架"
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
        self.deck.show_images({})
        for i, tile in enumerate(self.deck.tiles):
            tile.header.text.setText(self.deck.names[i])

    def ready(self, data):
        if data is None:
            return
        self.record = data
        self.model = data.model
        self.history = data.history
        if data.model is not None:
            self.bones.load(data.model)
            self.deck.canvas.setCurrentWidget(self.bones)
            self.observer.use_mot(data.mot, prepared=(data.catalog, data.history))
            if self.pending_coordinate:
                self.observer.select_coordinate(*self.pending_coordinate)
        else:
            self.observer.use_points({m for frame in data.points for m in frame})
            self.deck.canvas.setCurrentWidget(self.sticks)
        self.pending_coordinate = None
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
        self.seek(i)

    def locating(self):
        for i in self.deck.visible:
            self.deck.tiles[i].header.text.setText(self.deck.names[i] + " · 定位中")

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
        i = self.index = max(0, min(len(self.history) - 1, int(i)))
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
        if mode not in ("video", "camera"):
            return
        opts = self.host.preview_options(mode, self.trial, None, self.save_csv.isChecked())
        ids = opts.validate()
        self.release_file()
        self.deck.configure(list(ids))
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
        keys = self.deck.names
        self.deck.show_images(
            {i: (k, frame.images.get(k)) for i, k in enumerate(keys)},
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
                            if self.mode.currentData() == "video" and image is not None:
                                name = self.deck.names[i] + " · 首帧"
                            tile.header.text.setText(name if image is not None else self.deck.names[i])
            except Exception as exc:
                self.decoder.close()
                self.decoder = None
                self.deck.show_images({})
                for i, tile in enumerate(self.deck.tiles):
                    tile.header.text.setText(self.deck.names[i])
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
        self.sticks.joints = self.bones.joints = joints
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
            points = self.history[a:b]
            current = self.history[self.index][1]
            self.graph.cursor = now
        else:
            recent = list(self.history)
            points = [p for p in recent if p[0] >= recent[-1][0] - 10]
            current = recent[-1][1]
            self.graph.cursor = None
        self.observer.update_values(current)
        comparing = bool(self.observer.comparison)
        self.follow_btn.setVisible(comparing)
        self.compare_btn.setEnabled(self.observer.can_compare)
        self.compare_btn.setText("编辑曲线" if comparing else "比较曲线")
        if comparing:
            title, entries = self.observer.comparison_labels(current)
        else:
            title = f"{self.observer.title}   {self.observer.unit}" if self.observer.field else ""
            entries = []
        self.chart_title.setText(title)
        self.chart_title.setToolTip(title)
        self.legend.set_entries(entries)
        series = trend_samples(points, self.observer.plot_fields)
        self.graph.samples = series[0] if series else []
        self.graph.overlays = series[1:]
        self.graph.update()
