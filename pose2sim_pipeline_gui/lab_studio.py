"""Preview and inspect recorded motion without blocking Qt's event loop."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import os
import subprocess
import tempfile
import threading
import time

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QWidget, QStackedWidget, QSlider, QVBoxLayout

from .lab_ui import btn, box, col, combo, label, line, note, check
from .lab_canvas import CameraView, ModelView, StickView, Trace
from .lab_projects import videos
from .mot import read_mot
from .paths import SPORTS3D_PYTHON, CODE_ROOT


def model_data(mot: Path, log):
    model = mot.with_suffix(".osim")
    if not model.exists():
        candidates = list(mot.parent.glob("*.osim"))
        if len(candidates) != 1:
            raise ValueError("未找到唯一配对的 OpenSim 模型。请将同名 .osim 和 .mot 放入 kinematics 目录。")
        model = candidates[0]
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / "motion.npz"
        env = dict(os.environ, PYTHONPATH=str(CODE_ROOT), PYTHONIOENCODING="utf-8")
        cmd = [str(SPORTS3D_PYTHON), "-m", "pose2sim_pipeline_gui.lab_osim", str(model), str(mot), str(target)]
        log("正在读取 OpenSim 骨骼几何和运动坐标…")
        ret = subprocess.run(
            cmd,
            env=env,
            cwd=work,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            timeout=300,
        )
        if ret.returncode:
            raise RuntimeError(ret.stderr[-700:] or "OpenSim 未能加载模型。")
        with np.load(target, allow_pickle=False) as archive:
            data = dict(archive)
    return data, read_mot(mot)


def number(value, fmt=".1f"):
    return "—" if value is None or not np.isfinite(value) else format(value, fmt)


def angular_velocity(degrees, times):
    """Differentiate inside continuous runs, never across dropouts."""
    result = np.full(len(times), np.nan)
    if len(times) < 2:
        return result
    delta = np.diff(times)
    if not np.isfinite(times).all() or (delta <= 0).any():
        return result
    result[:] = np.gradient(degrees, times)
    result[~np.isfinite(degrees)] = np.nan
    gaps = np.where(delta > 2 * np.median(delta))[0]
    result[gaps] = result[gaps + 1] = np.nan
    return result


class Studio(QWidget):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.trial = None
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.frames = deque(maxlen=2)
        self.history = deque(maxlen=2500)
        self.times = deque(maxlen=45)
        self.playing = False
        self.paused = False
        self.model = None
        self.last = None
        self.mode = combo(
            [
                ("关键点骨架  ·  轨迹回放", "trc"),
                ("OpenSim 骨骼  ·  模型回放", "osim"),
                ("关键点骨架  ·  视频重算", "video"),
                ("关键点骨架  ·  现场采集", "camera"),
            ]
        )
        self.mode.setMinimumWidth(225)
        self.source = combo([])
        self.source.setMinimumWidth(100)
        self.joint = combo(
            [("右膝", "right_knee"), ("左膝", "left_knee"), ("右肘", "right_elbow"), ("左肘", "left_elbow")]
        )
        self.joint.setFixedWidth(95)
        self.metric = combo(
            [
                ("屈伸角速度", "deg_s"),
                ("屈曲角", "deg"),
                ("骨盆中点速率", "pelvis_speed_m_s"),
                ("骨盆中点位移", "pelvis_displacement_m"),
                ("竖直速度", "pelvis_vy_m_s"),
                ("髋标记点速率", "hip_marker_speed_m_s"),
            ]
        )
        self.save_csv = check("保存指标")
        self.save_csv.setToolTip("将每一帧的角度、速度及质量诊断写入此试次的 CSV")
        self.start_btn = btn("开始", self.start, "play", True)
        self.pause_btn = btn("暂停", self.pause, "pause")
        self.stop_btn = btn("停止", self.stop, "stop")
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self.angle, self.velocity, self.pelvis = [label("—", "number") for _ in range(3)]
        self.big = label("—", "metric")
        self.unit = label("°/s", "unit")
        self.status = note("")
        self.status.setMinimumHeight(24)
        self.clock = label("0.00 s", "status")
        self.stats = label("", "muted")
        self.cameras = [CameraView(), CameraView()]
        self.channel = combo([])
        self.channel.currentIndexChanged.connect(self.refresh_images)
        self.side = col((self.cameras[0], 1), (self.cameras[1], 1), self.channel, gap=7)
        self.sticks = StickView()
        self.sticks.picked.connect(lambda name: self.joint.setCurrentIndex(self.joint.findData(name)))
        self.canvas = QStackedWidget()
        self.canvas.addWidget(self.sticks)
        self.bones = None
        self.graph = Trace()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setVisible(False)
        self.slider.sliderMoved.connect(self.seek)
        self.legend = note("点击关节切换指标。拖动旋转，滚轮缩放，双击复位。")
        self.space = label("几何估计", "muted")
        self.pelvis_label = label("骨盆中点速率", "muted")
        data = col(
            box(label("观察关节", "heading"), None, self.joint),
            self.metric,
            box(self.big, self.unit, None),
            line(),
            box(label("角度", "muted"), None, self.angle),
            box(label("角速度", "muted"), None, self.velocity),
            box(self.pelvis_label, None, self.pelvis),
            None,
            self.space,
            self.legend,
            gap=8,
        )
        data.setFixedWidth(214)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(11)
        layout.addWidget(
            box(
                self.mode, (self.source, 1), self.save_csv, self.start_btn, self.pause_btn, self.stop_btn, gap=7
            )
        )
        layout.addWidget(box((self.side, 2), (self.canvas, 4), line(True), data, gap=16), 5)
        layout.addWidget(self.slider)
        layout.addWidget(line())
        layout.addWidget(box((self.status, 1), self.stats, self.clock))
        layout.addWidget(self.graph, 2)
        self.mode.currentIndexChanged.connect(self.reload)
        self.source.currentIndexChanged.connect(self.source_changed)
        self.joint.currentIndexChanged.connect(self.replot)
        self.metric.currentIndexChanged.connect(self.replot)
        self.timer = QTimer(self)
        self.timer.setInterval(16)
        self.timer.timeout.connect(self.tick)
        self.timer.start()

    def source_changed(self):
        if self.playing:
            return
        self.start_frame = 0
        self.model = None
        if self.bones is not None:
            self.bones.model = None
        self.canvas.setCurrentIndex(0)
        self.slider.hide()
        self.sticks.center = None
        self.sticks.points = {}
        self.sticks.update()
        self.history = deque(maxlen=2500)
        self.frames.clear()
        self.last = None
        self.clock.setText("0.00 s")
        self.stats.clear()
        self.replot()
        self.refresh_images()

    def reload(self):
        if self.trial is None or self.playing:
            return
        self.source_changed()
        mode = self.mode.currentData()
        self.source.clear()
        files = videos(self.trial)
        self.channel.clear()
        self.channel.addItem("机位 01 – 02", 0)
        self.channel.hide()
        self.save_csv.setVisible(mode != "osim")
        self.side.setVisible(mode != "osim" and (bool(files) or mode == "camera"))
        self.status.setText("请在视频页核对同步与机位顺序。" if mode in ("video", "camera") else "准备回放")
        self.sticks.message = "选择运动文件并开始回放" if mode == "osim" else "开始后显示骨架"
        self.legend.setText("点击膝或肘切换关节。拖动旋转，滚轮缩放，双击复位。")
        self.space.setText("OpenSim 模型坐标" if mode == "osim" else "关键点几何估计")
        if mode == "osim":
            for path in sorted((self.trial / "kinematics").glob("*.mot")):
                self.source.addItem(path.stem, str(path))
        elif mode == "trc":
            paths = list((self.trial / "pose-3d").glob("*.trc"))
            for path in sorted(paths, key=lambda p: ("LSTM" in p.name, "filt" not in p.name, p.name)):
                self.source.addItem(path.stem, str(path))
        else:
            self.source.addItem(
                f"原始视频　·　{len(files)} 个机位" if mode == "video" else "使用视频页的设备与录制选项"
            )
        if not self.source.count():
            self.source.setPlaceholderText("暂无结果，请先完成离线分析")
        else:
            self.source.setCurrentIndex(0)
        self.metric.setCurrentIndex(0)
        for i in range(2, self.metric.count()):
            self.metric.model().item(i).setEnabled(mode != "osim")
        self.pelvis.setVisible(mode != "osim")
        self.pelvis_label.setVisible(mode != "osim")
        self.start_btn.setEnabled(self.source.count() > 0)

    def start(self):
        if self.playing or self.host.busy:
            return
        frame = getattr(self, "start_frame", 0)
        self.source_changed()
        mode = self.mode.currentData()
        if mode == "osim":
            self.start_frame = frame
            path = self.source.currentData()
            if not path:
                return
            self.status.setText("加载匹配的模型和运动数据…")
            for widget in (self.start_btn, self.mode, self.source):
                widget.setEnabled(False)

            def loaded():
                if not self.playing:
                    self.mark_playing(False)
                    self.status.setText("模型未能载入，请检查日志。")

            self.host.run_task(lambda log: model_data(Path(path), log), self.load_model, loaded)
            return
        from .live import iter_live_frames

        opts = self.host.preview_options(mode, self.trial, self.source.currentData(), self.save_csv.isChecked())
        if not opts:
            return
        self.stop_event.clear()
        self.pause_event.clear()
        self.times.clear()
        self.mark_playing(True)
        self.status.setText("正在初始化预览…")

        def stream(log):
            origin = first = None
            for frame in iter_live_frames(opts, self.stop_event, log):
                if first is None:
                    first, origin = frame.time_s, time.perf_counter()
                while self.pause_event.is_set() and not self.stop_event.is_set():
                    before = time.perf_counter()
                    self.stop_event.wait(0.04)
                    origin += time.perf_counter() - before
                if self.stop_event.is_set():
                    break
                if mode != "camera":
                    target = origin + frame.time_s - first
                    if self.stop_event.wait(max(0, target - time.perf_counter())):
                        break
                self.times.append(time.perf_counter())
                self.frames.append(frame)
            return first

        self.host.run_task(stream, self.stream_done, self.finish, self.stop)

    def stream_done(self, first):
        self.tick()
        if first is None:
            self.status.setText("未收到有效画面。请检查视频或相机。")

    def load_model(self, result):
        self.model, mot = result
        if self.bones is None:
            self.bones = ModelView()
            self.bones.picked.connect(lambda name: self.joint.setCurrentIndex(self.joint.findData(name)))
            self.canvas.addWidget(self.bones)
        self.bones.load(self.model)
        self.canvas.setCurrentWidget(self.bones)
        self.slider.setRange(0, len(self.model["times"]) - 1)
        self.slider.show()
        times = self.model["times"]
        self.history = [(float(t), {}, True) for t in times]
        for key, colname in (
            ("right_knee", "knee_angle_r"),
            ("left_knee", "knee_angle_l"),
            ("right_elbow", "elbow_flex_r"),
            ("left_elbow", "elbow_flex_l"),
        ):
            if colname not in mot.frame:
                continue
            deg = mot.frame[colname].to_numpy(float)
            if not mot.in_degrees:
                deg = np.rad2deg(deg)
            slope = angular_velocity(deg, times)
            for (_, metrics, _), a, b in zip(self.history, deg, slope):
                metrics[key + "_deg"] = a
                metrics[key + "_deg_s"] = b
        self.status.setText("OpenSim 骨骼回放　·　运动文件中的模型坐标")
        self.stats.setText(f"{len(times)} 帧")
        self.host.message("已加载 OpenSim 模型和运动坐标。")
        self.mark_playing(True)
        self.seek(min(self.start_frame, len(times) - 1))
        self.start_frame = 0

    def seek(self, i):
        if self.model is None:
            return
        self.origin = time.perf_counter() - self.model["times"][i]
        self.display_model(i)

    def display_model(self, i):
        self.bones.index = i
        self.bones.update()
        self.slider.setValue(i)
        self.clock.setText(f"{self.model['times'][i]:.2f} s")
        self.replot()

    def tick(self):
        if not self.playing or self.paused:
            return
        if self.model is not None:
            t = time.perf_counter() - self.origin
            times = self.model["times"]
            i = max(0, int(np.searchsorted(times, t, side="right") - 1))
            if i != self.bones.index:
                self.display_model(i)
            if i == len(times) - 1:
                self.finish()
            return
        if not self.frames:
            return
        while self.frames:
            frame = self.frames.popleft()
            self.history.append((frame.time_s, frame.metrics, frame.trusted))
            self.last = frame
        self.sticks.points = frame.points3d
        self.sticks.message = (
            "当前仅有二维画面" if not frame.trusted and self.mode.currentData() != "trc" else "缺少三维关键点"
        )
        self.sticks.update()
        self.refresh_images()
        self.status.setText(frame.status)
        self.space.setText(
            "三维几何估计"
            if frame.trusted
            else "轨迹缺测"
            if self.mode.currentData() == "trc"
            else "首机位二维投影角"
        )
        self.clock.setText(f"{frame.time_s:.2f} s")
        times = list(self.times)
        rate = (len(times) - 1) / max(0.001, times[-1] - times[0]) if len(times) > 1 else 0.0
        quality = f"　{frame.reprojection_px:.1f} px" if frame.reprojection_px is not None else ""
        if frame.skew_ms is not None:
            quality += f"　时差 {frame.skew_ms:.1f} ms"
        self.stats.setText(f"{frame.backend}　{rate:.1f} 帧/秒" + quality)
        self.replot()

    def refresh_images(self):
        images = list(self.last.images.items()) if self.last else []
        pages = max(1, (len(images) + 1) // 2)
        if pages != self.channel.count():
            self.channel.blockSignals(True)
            self.channel.clear()
            for i in range(pages):
                self.channel.addItem(f"机位 {i * 2 + 1:02} – {min(i * 2 + 2, len(images)):02}", i)
            self.channel.blockSignals(False)
        self.channel.setVisible(pages > 1)
        start = max(0, self.channel.currentIndex()) * 2
        for i, w in enumerate(self.cameras):
            if i + start < len(images):
                name, img = images[i + start]
                w.show_frame(name, img, self.last.points2d.get(name, {}))
                w.show()
            else:
                w.show_frame("无已核对的画面" if self.last else "等待画面", None)
                w.setVisible(i == 0)

    def replot(self):
        key = self.joint.currentData()
        target = self.metric.currentData()
        if key is None or target is None:
            return
        self.sticks.joint = key
        self.sticks.update()
        if self.model is not None:
            self.bones.joint = key
            self.bones.update()
        field = key + "_" + target if target in ("deg", "deg_s") else target
        units = {"deg": "°", "deg_s": "°/s", "pelvis_displacement_m": "m"}
        self.unit.setText(units.get(target, "m/s"))
        t = self.model["times"][self.bones.index] if self.model is not None else None
        self.graph.cursor = t
        if t is not None:
            a, b = np.searchsorted(self.model["times"], [t - 5, t + 5])
            pts = self.history[a:b]
        else:
            pts = list(self.history)
        if t is None and pts:
            pts = [v for v in pts if v[0] >= pts[-1][0] - 10]
        current = {}
        samples = []
        for i, (stamp, m, trusted) in enumerate(pts):
            if t is None or abs(stamp - t) < 1e-7:
                current = m
            if i and (pts[i - 1][2] != trusted or stamp - pts[i - 1][0] > 0.25):
                samples.append((stamp, None))
            samples.append((stamp, m.get(field)))
        self.graph.samples = samples
        self.graph.update()
        self.big.setText(number(current.get(field), ".2f" if target not in ("deg", "deg_s") else ".0f"))
        self.angle.setText(number(current.get(key + "_deg")) + " °")
        self.velocity.setText(number(current.get(key + "_deg_s")) + " °/s")
        self.pelvis.setText(number(current.get("pelvis_speed_m_s"), ".2f") + " m/s")

    def mark_playing(self, active):
        self.playing = active
        for w in (self.host.trials, self.host.project_picker, self.host.save_button):
            w.setEnabled(not active)
        self.paused = False
        self.mode.setEnabled(not active)
        self.source.setEnabled(not active)
        self.start_btn.setEnabled(not active)
        self.save_csv.setEnabled(not active)
        self.stop_btn.setEnabled(active)
        self.pause_btn.setEnabled(active and self.mode.currentData() != "camera")
        self.pause_btn.setText("暂停")

    def finish(self):
        self.mark_playing(False)
        self.host.message("预览已结束。")
        if self.stop_event.is_set() and self.model is None:
            self.status.setText("已停止预览。")

    def pause(self):
        self.paused = not self.paused
        self.pause_btn.setText("继续" if self.paused else "暂停")
        if self.paused:
            self.pause_event.set()
        else:
            self.pause_event.clear()
            if self.model is not None:
                self.seek(self.bones.index)

    def stop(self):
        self.stop_event.set()
        self.pause_event.clear()
        if self.model is not None:
            self.finish()
        else:
            self.status.setText("正在结束预览并关闭输入…")
