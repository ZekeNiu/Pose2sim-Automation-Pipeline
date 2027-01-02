"""Read-only measurement review and explicitly requested derivative exports."""

from __future__ import annotations

from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np
from PySide6.QtCore import Qt, QEvent, QTimer, QSignalBlocker
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QDialog, QFileDialog, QSlider, QSplitter, QVBoxLayout

from . import __version__, paths, trial_recordings
from .capture_store import _identifier, _manifest, _session
from .lab_canvas import LINKS
from .lab_ui import box, btn, check, col, combo, label
from .realtime_capture import Frame
from .realtime_records import Measurement
from .realtime_views import MetricPanel, Picture, Skeleton, source_text
from .realtime_metrics import CSV_METRICS
from .realtime_vision import Vision


def _size(item, name):
    view = item["result"].get("quality", {}).get("views", {}).get(name, {})
    meta = item["frames"].get(name, {}).get("meta", {})
    w, h = view.get("size", (meta.get("width"), meta.get("height")))
    if "size" not in view and meta.get("rotation") in (90, 270):
        w, h = h, w
    if not all(type(x) is int and 0 < x <= 16384 for x in (w, h)):
        return None
    return w, h


def _stopped(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("已取消。")


class VerifiedVideo:
    """Resolve original by trial, device and digest, then pair by exact per-frame evidence."""

    def __init__(self, measurement, name, cancel=None):
        import av

        meta = measurement.meta
        if not meta.get("raw"):
            raise ValueError("本次仅保存运动数据。")
        project = measurement.root.parents[2]
        capture = _identifier(meta["capture"])
        device = _identifier(meta["sources"][name]["device"])
        evidence = paths.workspace_path(project / "source/captures" / capture)
        session = _session(evidence / "session.json", capture)
        sheet = trial_recordings.read_sheet(project)
        number = session["cameras"].get(device)
        if (
            not sheet.trial_id
            or sheet.trial_id != meta["trial"]
            or sheet.trial_id != session["trial_id"]
            or type(number) is not int
            or name != f"cam{number:02d}"
        ):
            raise ValueError("原片与试次或机位不符，已保留运动数据。")
        slot = session["devices"][device]
        if slot["state"] != "published":
            raise ValueError("原片尚未核收，请先完成回传。")
        files = {item["name"]: item["sha256"] for item in _manifest(slot["files"])}
        matches = [r for r in sheet.recordings if r.camera == number and r.digest == files["video.mp4"]]
        if len(matches) != 1:
            raise ValueError("无法唯一确认本次原片。")
        self.path = paths.workspace_path(matches[0].path)
        folder = paths.workspace_path(evidence / device)
        source = paths.workspace_path(folder / "frames.jsonl")
        for file, key in ((source, "frames.jsonl"), (self.path, "video.mp4")):
            _stopped(cancel)
            if trial_recordings._digest(file) != files[key]:
                raise ValueError("原片或逐帧记录内容已改变，无法核对。")
        self.name, self.phone = name, meta["sources"][name]["kind"] == "phone"
        self.rotation = slot["meta"].get("config", {}).get("rotation", 0) if self.phone else 0
        self.file_stamp = trial_recordings._stamp(self.path)
        self.pts, self.row_at = {}, {}
        self.base = Fraction(slot["media"]["time_base"])
        sensors = {}
        samples = []
        with source.open("rb") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("kind") == "sample":
                    samples.append(row)
                elif row.get("kind") == "sensor":
                    stamp = row.get("sensor_ns")
                    sensors[stamp] = row.get("frame") if stamp not in sensors else None
        if not samples or len(samples) != slot["media"]["frames"]:
            raise ValueError("原片与时间表帧数不符。")
        first = prev = None
        with paths.workspace_path(folder / "raw_pts.jsonl").open("rb") as stream:
            for i, line in enumerate(stream):
                _stopped(cancel)
                row = json.loads(line)
                pts = row["pts"]
                if (
                    i >= len(samples)
                    or i != row["index"]
                    or type(pts) is not int
                    or (prev is not None and pts <= prev)
                ):
                    raise ValueError("原片时间表存在缺失或重复。")
                sample = samples[i]
                first = pts if first is None else first
                prev = pts
                if (
                    abs((pts - first) * self.base * 1e6 - (sample["pts_us"] - samples[0]["pts_us"]))
                    > 1 + self.base * 1e6
                ):
                    raise ValueError("编码帧时间与原片不符。")
                self.row_at[pts] = i, None
                if self.phone:
                    stamp, idx = row.get("sensor_ns"), row.get("frame")
                    if (
                        not slot["media"].get("clock_verified")
                        or type(stamp) is not int
                        or sensors.get(stamp) != idx
                        or abs(sample["encoder_us"] * 1000 - stamp) > 999
                    ):
                        continue
                else:
                    stamp, idx = sample.get("host_ns"), sample.get("index")
                    if stamp != row.get("host_ns"):
                        continue
                if type(stamp) is int and type(idx) is int and stamp > 0:
                    key = stamp, idx
                    self.pts[key] = pts if key not in self.pts else None
                    self.row_at[pts] = i, key
        if len(self.row_at) != len(samples) or not self.pts:
            raise ValueError("缺少唯一可核对的帧时间。")
        self.reader = av.open(str(self.path), format="mov", options={"err_detect": "explode"})
        self.stream = self.reader.streams.video[0]
        if self.stream.time_base != self.base:
            self.close()
            raise ValueError("原片时间基不符。")
        self.decoder, self.last = None, None

    def match(self, item):
        frame = item["frames"].get(self.name, {})
        meta = frame.get("meta", {})
        if self.phone and (not meta.get("matched") or meta.get("frame") != frame.get("index")):
            return None
        key = meta.get("sensor_ns" if self.phone else "host_ns"), frame.get("index")
        return self.pts.get(key)

    def _image(self, frame):
        if frame.is_corrupt or frame.pts not in self.row_at:
            raise ValueError("原片解码错误或帧时间不符。")
        image = frame.to_ndarray(format="bgr24")
        if self.rotation in (90, 180, 270):
            image = np.ascontiguousarray(np.rot90(image, -(self.rotation // 90)))
        return image

    def at(self, item):
        if trial_recordings._stamp(self.path) != self.file_stamp:
            raise ValueError("原片在回放期间已改变，请重新打开记录。")
        pts = self.match(item)
        if pts is None:
            return None, False
        if self.decoder is None or pts <= self.last or (pts - self.last) * self.base > 1:
            self.reader.seek(pts, stream=self.stream, backward=True)
            self.decoder = self.reader.decode(self.stream)
        for frame in self.decoder:
            self.last = frame.pts
            if frame.pts == pts:
                image = self._image(frame)
                # Two Camera2 surfaces may have different optical crops even for
                # the same sensor timestamp. Never project across an unverified crop.
                aligned = not self.phone and image.shape[1::-1] == _size(item, self.name)
                return image, aligned
            if frame.pts is None or frame.pts > pts:
                break
        self.decoder = None
        return None, False

    def close(self):
        self.reader.close()


@contextmanager
def _new_export(path):
    """Publish only the completed file. Never replace an existing destination."""
    target = Path(path)
    if target.exists():
        raise FileExistsError("文件已存在，请另选文件名。")
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        yield staged
        if os.name == "nt":
            staged.rename(target)  # Windows rejects an existing target, including on exFAT.
        else:
            os.link(staged, target)


def _canvas(item, name, background=None):
    """Make a 960 × 720 derivative. Coordinates always refer to the selected preview."""
    import cv2

    image = np.full((720, 960, 3), 237, np.uint8)
    size = _size(item, name)
    pose = item["result"]["points2d"].get(name, {})
    if size and pose:
        w, h = size
        scale = min(960 / w, 682 / h)
        width, height = round(w * scale), round(h * scale)
        left, top = (960 - width) // 2, (682 - height) // 2
        if background is not None:
            if background.shape[1::-1] != size:
                raise ValueError("原片与预览范围未核对。")
            image[top : top + height, left : left + width] = cv2.resize(background, (width, height))
        coords = {
            k: (round(left + x * scale), round(top + y * scale))
            for k, (x, y) in pose.items()
            if 0 <= x < w and 0 <= y < h
        }
        for a, b in LINKS:
            if a in coords and b in coords:
                cv2.line(image, coords[a], coords[b], (52, 51, 50), 4, cv2.LINE_AA)
                cv2.line(image, coords[a], coords[b], (253, 252, 248), 2, cv2.LINE_AA)
        for key, xy in coords.items():
            cv2.circle(image, xy, 5, (60, 98, 205) if key.startswith("R") else (119, 128, 34), -1, cv2.LINE_AA)
    idx = item["frames"].get(name, {}).get("index", "-")
    text = f"MotionLab   {name}   2D   {item['t']:.3f} s   #{idx}"
    cv2.putText(image, text, (22, 707), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (59, 58, 55), 1, cv2.LINE_AA)
    return image


def export_skeleton(measurement, name, target, cancel=None, raw=False):
    """VFR MP4. Preserve recorded intervals, reject clock resets and unverified overlays."""
    import av

    measurement = measurement.for_camera(name)
    video = VerifiedVideo(measurement, name, cancel) if raw else None
    try:
        if video and video.phone:
            raise ValueError("手机预览和原片视场未核对，请导出纯骨架。")
        with _new_export(target) as stage:
            with av.open(str(stage), mode="w", format="mp4") as file:
                stream = file.add_stream("mpeg4", rate=30)
                stream.width, stream.height, stream.pix_fmt = 960, 720, "yuv420p"
                base = Fraction(1, 60000)
                stream.codec_context.time_base = base
                stream.codec_context.max_b_frames = 0
                stream.bit_rate = 4_000_000
                last = None
                shown = 0
                for i in range(len(measurement.data)):
                    _stopped(cancel)
                    item = measurement.at(i)
                    pts = round((item["t"] - measurement.times[0]) * 60000)
                    if last is not None and pts <= last:
                        raise ValueError("记录包含时间跳变或重复，已保留原始时间，请导出 CSV 核对。")
                    last = pts
                    image, valid = video.at(item) if video else (None, False)
                    if video and name in item["frames"] and not valid:
                        raise ValueError("部分原片无法核对，请导出纯骨架。")
                    if item["result"]["points2d"].get(name) and _size(item, name):
                        shown += 1
                    frame = av.VideoFrame.from_ndarray(_canvas(item, name, image), format="bgr24")
                    frame.pts, frame.time_base = pts, base
                    for packet in stream.encode(frame):
                        file.mux(packet)
                for packet in stream.encode(None):
                    file.mux(packet)
                if not shown:
                    raise ValueError("该机位没有可显示的二维骨架，请切换机位。")
            with av.open(str(stage), format="mov") as reader:
                count = 0
                for frame in reader.decode(video=0):
                    _stopped(cancel)
                    if frame.is_corrupt:
                        raise ValueError("派生录像解码异常。")
                    count += 1
                if count != len(measurement.data):
                    raise ValueError("派生录像帧数不一致。")
        return f"已导出 {shown}/{count} 帧有效骨架"
    finally:
        if video:
            video.close()


def recalculate(measurement, name, target, cancel=None):
    """Independent pass over every original frame. Compare only time-matched projected angles."""
    measurement = measurement.for_camera(name)
    with closing(VerifiedVideo(measurement, name, cancel)) as video:
        refs = {}
        for i in range(len(measurement.data)):
            _stopped(cancel)
            item = measurement.at(i)
            pts = video.match(item)
            if pts is not None:
                refs[pts] = None if pts in refs else i
        if not any(v is not None for v in refs.values()):
            raise ValueError("没有能与实时记录唯一配对的原片帧。")
        fields = [
            k for k in CSV_METRICS if k.endswith("_deg") and k.startswith(("left_", "right_")) and "_index_" not in k
        ]
        with _new_export(target) as stage, closing(Vision("2d", "balanced")) as engine:
            compared = count = 0
            with stage.open("x", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                writer.writerow(
                    [
                        "试次",
                        "采集编号",
                        "机位",
                        "原片帧序号",
                        "原片 PTS",
                        "时间基",
                        "实时相对秒",
                        "重算软件版本",
                        "重算模型",
                        "实时模型",
                        "投影对应",
                        *[
                            f"{CSV_METRICS[key][0]}（°）{label}"
                            for key in fields
                            for label in ("实时", "重算", "重算减实时")
                        ],
                    ]
                )
                for frame in video.reader.decode(video.stream):
                    _stopped(cancel)
                    image = video._image(frame)
                    if video.row_at[frame.pts][0] != count:
                        raise ValueError("原片帧与时间记录不一致。")
                    fresh = engine.process(
                        {name: image}, {name: float(frame.pts * video.base)}, {name: count}, {}, name, {name}
                    )
                    i = refs.get(frame.pts)
                    row = measurement.at(i) if i is not None else None
                    aligned = row and not video.phone and image.shape[1::-1] == _size(row, name)
                    live = row["result"] if row else {}
                    past = live.get("metrics2d", {}).get(name, {})
                    values = []
                    for key in fields:
                        a, b = past.get(key), fresh["metrics"].get(key)
                        values += [a, b, b - a if aligned and a is not None and b is not None else None]
                    if aligned:
                        compared += 1
                    writer.writerow(
                        [
                            measurement.meta["trial"],
                            measurement.meta["capture"],
                            name,
                            count,
                            frame.pts,
                            str(video.base),
                            row["t"] if row else None,
                            __version__,
                            engine.model["pose"],
                            live.get("quality", {}).get("model", {}).get("pose"),
                            "同帧同画幅" if aligned else "同帧，视场待核对" if row else "未配对",
                            *values,
                        ]
                    )
                    count += 1
                if count != len(video.row_at) or trial_recordings._stamp(video.path) != video.file_stamp:
                    raise ValueError("原片数量或内容在重算期间发生变化。")
        return f"已重算 {count} 帧，{compared} 帧具备同画幅对照条件"


def export_csv(measurement, target):
    with _new_export(target) as stage:
        measurement.export(stage, CSV_METRICS)
    return "已导出运动指标"


class ReviewDialog(QDialog):
    """Keep time on the acquisition axis. Decode at most one outstanding original frame."""

    def __init__(self, parent, session: Path):
        super().__init__(parent, Qt.Window)
        self.setWindowTitle("运动回看 · MotionLab")
        self.resize(1200, 810)
        self.setMinimumSize(870, 610)
        self.session = Path(session)
        self.measurement = self.video = self.decode = self.export = None
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="MotionLab replay")
        self.cancel = threading.Event()
        self.loading = self.pool.submit(Measurement, self.session)
        self.playing = False
        self.index = -1
        self.status = label("正在读取运动记录…", "muted", True)
        self.title = label("运动记录", "heading")
        self.source = combo([])
        self.source.setMinimumWidth(118)
        self.projection = check("该机位二维")
        self.projection.setToolTip("按所选机位的真实帧时间回看和导出二维指标。取消后查看当时的主读数。")
        self.projection.hide()
        self.raw = check("查看原片")
        self.overlay = check("骨架", True)
        self.show3d = check("三维", True)
        self.picture, self.original = Picture(), Picture()
        self.original.waiting = "正在核对原片和帧时间…"
        self.skeleton = Skeleton(replay=True)
        self.skeleton.message = "该时刻没有可用的三维骨架"
        self.panel = self.skeleton.panel()
        self.metrics = MetricPanel()
        self.metrics.bind_picture(self.picture, "review")
        self.metrics.select.clicked.connect(self.pause)
        self.metrics.graph.installEventFilter(self)
        self.slider = QSlider(Qt.Horizontal)
        self.play = btn("播放", self.toggle, primary=True)
        self.play.setMinimumWidth(64)
        self.mark = label("0.000 s", "muted")
        self.mark.setMinimumWidth(138)
        self.comparison = btn("原片重算对照", lambda: self.save("compare"))
        self.comparison.setToolTip("逐帧重算所选机位的二维角度。只比较同帧、同画幅的投影角。")
        self.csv = btn("导出指标", lambda: self.save("csv"))
        self.render = btn("导出骨架视频", lambda: self.save("video"))
        self.render.setToolTip("另存该机位的二维骨架。查看已核对的电脑原片时同时导出画面。")
        self.video_title = label("二维骨架", "muted")
        self.raw_title = label("原片", "muted")
        self.images = QSplitter(Qt.Horizontal)
        self.image_panel = col(self.video_title, (self.picture, 1), gap=2)
        self.raw_panel = col(self.raw_title, (self.original, 1), gap=2)
        for pane in (self.image_panel, self.raw_panel, self.panel):
            self.images.addWidget(pane)
        self.images.setChildrenCollapsible(False)
        self.raw_panel.hide()
        self.images.setSizes([530, 530, 480])
        self.show3d.toggled.connect(self.panel.setVisible)
        self.slider.valueChanged.connect(self.seek)
        self.slider.sliderPressed.connect(self.pause)
        self.source.currentIndexChanged.connect(self._source_changed)
        self.projection.toggled.connect(self._source_changed)
        self.raw.toggled.connect(self._redraw)
        self.overlay.toggled.connect(self._redraw)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 15, 20, 15)
        layout.setSpacing(8)
        layout.addWidget(box(self.title, None, self.source, self.projection, self.raw, self.overlay, self.show3d))
        layout.addWidget(self.images, 1)
        layout.addWidget(
            box(
                btn("上一帧", lambda: self.step(-1)),
                self.play,
                btn("下一帧", lambda: self.step(1)),
                (self.slider, 1),
                self.mark,
            )
        )
        layout.addWidget(self.metrics)
        layout.addWidget(box((self.status, 1), self.comparison, self.csv, self.render, btn("关闭", self.close)))
        for key, fn in (("Space", self.toggle), ("Left", lambda: self.step(-1)), ("Right", lambda: self.step(1))):
            QShortcut(QKeySequence(key), self, activated=fn)
        self._controls(False)
        self.raw.setEnabled(False)
        self.tick = QTimer(self)
        self.tick.timeout.connect(self._poll)
        self.tick.start(16)

    def _controls(self, on):
        for widget in (self.play, self.slider, self.csv, self.render, self.source):
            widget.setEnabled(on)
        self.projection.setEnabled(
            on and self.measurement is not None and self.measurement.events > self.measurement.auxiliary
        )
        self.comparison.setEnabled(bool(on and self.measurement and self.measurement.meta.get("raw")))

    def _ready(self):
        m = self.loading.result()
        position = self.measurement.times[self.index] if self.index >= 0 else m.times[0]
        self.measurement = m
        first_open = not self.source.count()
        if first_open:
            for number, name in enumerate(m.meta["sources"], 1):
                if name in m.views:
                    self.source.addItem(f"机位 {number}", name)
            self.projection.setVisible(bool(m.auxiliary))
        if not self.source.count():
            raise ValueError("缺少机位信息。")
        with QSignalBlocker(self.projection), QSignalBlocker(self.source):
            self.projection.setChecked(m.camera is not None)
            if m.camera is not None:
                self.source.setCurrentIndex(self.source.findData(m.camera))
            elif first_open:
                self.source.setCurrentIndex(max(0, self.source.findData(m.data[0][3])))
        self.title.setText("运动回看")
        self.title.setToolTip(f"采集编号 {m.meta['capture']}\n共 {len(m.data)} 帧")
        self.index = -1
        self.metrics.clear()
        self.skeleton.center = None
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, len(m.data) - 1)
            self.slider.setValue(m.nearest(position))
        self._controls(True)
        self.raw.setEnabled(bool(m.meta.get("raw")))
        self.raw.setToolTip("核对时间与原片后联看" if m.meta.get("raw") else "本次仅保存运动数据")
        self.status.setText(
            "记录未完整结束，当前只显示可读取的部分。"
            if m.partial
            else f"采集于 {m.meta.get('started', '')[:19].replace('T', ' ')}"
        )
        self.show3d.setChecked(any(s != "2d" for _, s, _, _ in m.data))
        self.csv.setText("导出机位二维" if m.camera else "导出指标")
        self.seek(self.slider.value())

    def _poll(self):
        if self.loading is not None:
            if self.loading.done():
                try:
                    self._ready()
                except Exception as exc:
                    self._controls(self.measurement is not None and self.index >= 0)
                    self.status.setText(f"记录未能打开，请核对资料是否完整。{exc}")
                    if self.measurement is not None:
                        with QSignalBlocker(self.projection), QSignalBlocker(self.source):
                            self.projection.setChecked(self.measurement.camera is not None)
                            if self.measurement.camera:
                                self.source.setCurrentIndex(self.source.findData(self.measurement.camera))
                self.loading = None
            return
        if self.export and self.export.done():
            try:
                self.status.setText(f"{self.export.result()}  ·  {self.destination.name}")
                self.status.setToolTip(str(self.destination))
            except Exception as exc:
                self.status.setText(f"未能导出，请核对来源、保存位置和剩余空间。{exc}")
            self.export = None
            self._controls(True)
        if self.decode and self.decode.done():
            try:
                item, name, image, aligned = self.decode.result()
                if self.raw.isChecked() and item is self.item and name == self.source.currentData():
                    self._draw(image, aligned)
                elif self.raw.isChecked():
                    self.decode = None
                    self._request()
                    return
            except Exception as exc:
                self.status.setText(f"暂时无法核对原片。{exc}")
                self.raw.setChecked(False)
            self.decode = None
        if self.playing and self.decode is None:
            stamp = time.perf_counter() - self.origin
            idx = self.measurement.nearest(stamp)
            if idx != self.index:
                self.slider.setValue(idx)
            if stamp >= self.measurement.times[-1]:
                self.pause()

    def _source_changed(self, *_):
        if self.index < 0:
            return
        self.pause()
        camera = self.source.currentData() if self.projection.isChecked() else None
        if camera != self.measurement.camera:
            self._controls(False)
            self.status.setText("正在读取所选时间线…")
            self.loading = self.pool.submit(Measurement, self.session, camera=camera)
            return
        self._redraw()

    def _redraw(self, *_):
        if self.index >= 0:
            self.picture.show_frame(None)
            self.original.show_frame(None)
            self._draw()
            self._request()

    def _request(self):
        if self.raw.isChecked() and self.decode is None:
            self.decode = self.pool.submit(self._frame, self.source.currentData(), self.item)

    def _frame(self, name, item):
        if self.video and self.video.name != name:
            self.video.close()
            self.video = None
        if self.video is None:
            self.video = VerifiedVideo(self.measurement, name, self.cancel)
        return item, name, *self.video.at(item)

    def _draw(self, image=None, aligned=False):
        item = self.item
        result, name, t = item["result"], self.source.currentData(), item["t"]
        raw = self.raw.isChecked()
        include_image = raw and self.measurement.meta["sources"][name]["kind"] != "phone"
        self.render.setText("导出原片叠加视频" if include_image else "导出骨架视频")
        pts = result["points2d"].get(name, {})
        size = _size(item, name)
        self.raw_panel.setVisible(raw and not aligned)
        self.image_panel.setVisible(not raw or aligned or self.overlay.isChecked())
        self.original.waiting = "无对应原片帧" if raw else ""
        self.video_title.setText("同帧原片" if aligned else "画面骨架")
        self.raw_title.setText("原片（视场待核对）" if image is not None else "原片")
        self.picture.show_frame(None)
        self.original.show_frame(None)
        if raw and not aligned and image is not None:
            self.original.show_frame(Frame(name, self.index, t, t, name, image))
        if aligned or (size and pts and self.overlay.isChecked()):
            if not aligned:
                w, h = size
                factor = min(1.0, 960 / max(w, h))
                image = np.full((max(1, round(h * factor)), max(1, round(w * factor)), 3), 237, np.uint8)
                pts = {k: (x * factor, y * factor) for k, (x, y) in pts.items()}
            frame = Frame(name, self.index, t, t, name, image)
            self.picture.show_frame(
                frame, pts if self.overlay.isChecked() else {}, result.get("scores", {}).get(name)
            )
        elif name not in item["frames"] and self.projection.isVisible() and not self.projection.isChecked():
            self.picture.waiting = "本次主读数没有该机位的帧。勾选「该机位二维」可查看该路记录。"
        else:
            self.picture.waiting = "该时刻没有可用的二维骨架" if self.overlay.isChecked() else "骨架已隐藏"

    def _chart(self, idx, result, ref):
        m, panel = self.measurement, self.metrics
        breaks = getattr(m, "breaks", set())
        if idx != self.index + 1 or idx in breaks:
            panel.rows.clear()
            lo = max(0, bisect_left(m.times, m.times[idx] - 60), idx - panel.rows.maxlen + 1)
            for i in range(idx - 1, lo - 1, -1):
                t, space, values, r = m.data[i]
                if (
                    i + 1 in breaks
                    or t >= m.data[i + 1][0]
                    or space != result["space"]
                    or (space != "3d" and r != ref)
                ):
                    break
                if m.data[i + 1][0] - t > 0.25:
                    panel.rows.appendleft((m.data[i + 1][0] - 1e-6, panel.GAP))
                panel.rows.appendleft((t, values))
            panel.scope = (result["space"], ref if result["space"] != "3d" else "", result.get("backend", ""))
        panel.graph.cursor = m.data[idx][0]
        panel.add(m.data[idx][0], result, ref)

    def seek(self, index):
        if self.measurement is None:
            return
        try:
            item = self.measurement.at(index)
            result, ref, t = item["result"], item["reference"], item["t"]
            self._chart(index, result, ref)
            self.index, self.item = index, item
            self._redraw()
            self.skeleton.set_result(result, index=index, playing=self.playing)
            if result.get("quality", {}).get("segment_changed") or not self.skeleton.points:
                self.skeleton.center = None
            self.skeleton.update()
            self.mark.setText(f"{t:.3f} s")
            self.mark.setToolTip(f"第 {index + 1} 帧\n{source_text(result, ref)}\n{result.get('backend', '')}")
        except Exception as exc:
            self.pause()
            self.status.setText(f"当前记录无法读取，请重新打开。{exc}")

    def eventFilter(self, watched, event):
        if (
            watched is self.metrics.graph
            and event.type() == QEvent.MouseButtonPress
            and event.button() == Qt.LeftButton
            and self.measurement is not None
        ):
            self.pause()
            self.slider.setValue(self.measurement.nearest(watched.time_at(event.position().x())))
            return True
        return super().eventFilter(watched, event)

    def pause(self):
        self.playing = False
        self.skeleton.pause_playback()
        self.play.setText("播放")

    def toggle(self):
        if self.playing or self.index < 0:
            self.pause()
        else:
            if self.index >= len(self.measurement.data) - 1:
                self.slider.setValue(0)
            self.origin = time.perf_counter() - self.measurement.times[self.slider.value()]
            self.playing = True
            self.play.setText("暂停")

    def step(self, delta):
        self.pause()
        if self.index >= 0:
            self.slider.setValue(self.index + delta)

    def save(self, kind):
        if self.export is not None or self.index < 0:
            return
        self.pause()
        name = self.source.currentData()
        desc, ext = {
            "video": (self.render.text().removeprefix("导出"), "mp4"),
            "csv": ("运动指标", "csv"),
            "compare": ("原片二维重算对照", "csv"),
        }[kind]
        path, _ = QFileDialog.getSaveFileName(
            self, f"导出{desc}", f"{self.measurement.meta['capture'][:8]}_{name}_{desc}.{ext}", f"{desc} (*.{ext})"
        )
        if not path:
            return
        self.destination = Path(path)
        if self.destination.suffix.lower() != "." + ext:
            self.destination = self.destination.with_name(self.destination.name + "." + ext)
        self._controls(False)
        if kind == "video":
            overlay = self.raw.isChecked() and self.measurement.meta["sources"][name]["kind"] != "phone"
            self.export = self.pool.submit(
                export_skeleton, self.measurement, name, self.destination, self.cancel, overlay
            )
        elif kind == "compare":
            self.export = self.pool.submit(recalculate, self.measurement, name, self.destination, self.cancel)
        else:
            self.export = self.pool.submit(export_csv, self.measurement, self.destination)
        self.status.setText(f"正在导出{desc}…")

    def done(self, code):
        self.tick.stop()
        self.cancel.set()
        if self.decode:
            self.decode.add_done_callback(lambda _: self.video.close() if self.video else None)
        elif self.video:
            self.video.close()
        self.pool.shutdown(wait=False, cancel_futures=True)
        super().done(code)
