"""Compare per-camera timing on published originals without changing the recorded clocks."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import threading
import time
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QRectF, QSignalBlocker, Qt, QTimer
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtWidgets import (
    QDialog, QPlainTextEdit, QPushButton, QSizePolicy, QSlider, QStackedWidget, QVBoxLayout, QWidget,
)

from . import __version__, paths, trial_recordings
from .capture_media import ClockHistory, _records
from .capture_store import CaptureStore, _identifier, _manifest
from .lab_ui import box, btn, check, col, combo, edit, label, line, note


@dataclass
class Track:
    name: str
    pts: list[float]  # raw PTS, relative milliseconds
    clock: list[dict]  # mapped sensor timestamps OR explicitly labelled host receipt times
    evidence: dict
    # Private playback handles stay out of exported evidence and revision signatures.
    first_tick: int = 0
    source: Path | None = None
    stamp: tuple | None = None

    @property
    def step(self):
        return median(y - x for x, y in zip(self.pts, self.pts[1:]))

    def runs(self):
        """Do not connect across a gap or a reversal, even when the phone ID is unchanged."""
        previous = {}
        first = 0
        limit = max(100.0, 1.5 * self.step) * 1e6
        for i, row in enumerate([*self.clock, {}]):
            if previous and (
                not row
                or row["segment"] != previous["segment"]
                or not 0 < row["host_ns"] - previous["host_ns"] <= limit
            ):
                yield first, i
                previous = {}
            if row and not previous:
                first = i
            previous = row


def load_track(folder, slot, title):
    """Also support 0.13.x/0.14.0, whose raw_pts.jsonl only contains index and PTS."""
    media = slot["media"]
    digest = {f["name"]: f["sha256"] for f in _manifest(slot["files"])}
    frame_file = paths.workspace_path(folder / "frames.jsonl")
    pts_file = paths.workspace_path(folder / "raw_pts.jsonl")
    if trial_recordings._digest(frame_file) != digest["frames.jsonl"]:
        raise ValueError(f"{title} 的时间记录与核收时不同，请恢复原记录。")
    samples, sensors = [], []
    for row in _records(frame_file):
        if row.get("kind") == "sample":
            samples.append((row["pts_us"], row.get("encoder_us"), row.get("host_ns")))
        elif row.get("kind") == "sensor" and type(row.get("sensor_ns")) is int:
            sensors.append(row["sensor_ns"])
    sensors.sort()
    if len(samples) < 2 or len(samples) != media["frames"]:
        raise ValueError(f"{title} 的时间记录不完整。")
    clock = ClockHistory(slot["events"])
    scale = float(Fraction(media["time_base"])) * 1000
    if not 0 < scale < math.inf:
        raise ValueError(f"{title} 没有可用的原片时间基。")
    comparable = slot["meta"].get("timeSource") == "sensor_realtime"
    host_receipt = (
        slot["meta"].get("timeSource") == "host_receive" and slot["meta"].get("clock") == "perf_counter_ns"
    )
    playback, mapped = [], []
    last_sensor = -1
    for i, row in enumerate(_records(pts_file)):
        tick = row.get("pts")
        if i >= len(samples) or i != row["index"] or type(tick) is not int:
            raise ValueError(f"{title} 的原片帧号或时间戳缺失。")
        if i == 0:
            start = tick
        ms = (tick - start) * scale
        us, encoder, host_ns = samples[i]
        if (playback and ms <= playback[-1]) or abs(ms - (us - samples[0][0]) / 1000) > scale + 0.001:
            raise ValueError(f"{title} 的原片时间与编码帧不一致。")
        playback.append(ms)
        timing = {}
        if host_receipt and type(host_ns) is int and host_ns > 0:
            # Host receipt is the time *after* acquisition and decoding. Preserve
            # the original time base. There is no estimate of exposure uncertainty.
            if row.get("host_ns") != host_ns or row.get("timeSource") != "host_receive":
                raise ValueError(f"{title} 主机收帧记录与原片时间表不符，请恢复核收记录。")
            timing = dict(host_ns=host_ns, segment="host_receive", uncertainty_ns=None)
        elif comparable and type(encoder) is int and encoder > 0:
            ns = encoder * 1000
            j = bisect_left(sensors, ns - 999)
            if j > last_sensor and bisect_right(sensors, ns + 999) == j + 1:
                last_sensor = j
                timing = clock.map(sensors[j])
        mapped.append(timing)
    if len(playback) != len(samples):
        raise ValueError(f"{title} 的原片和编码帧数量不一致。")
    return Track(
        title,
        playback,
        mapped,
        dict(
            files=digest,
            raw_pts=trial_recordings._digest(pts_file),
            timeSource=slot["meta"].get("timeSource"),
            time_base=media["time_base"],
            clocks=hashlib.sha256(json.dumps(slot["events"], sort_keys=True).encode()).hexdigest(),
        ),
        first_tick=start,
    )


def load_capture(workspace, record):
    if record.get("historical"):
        raise ValueError("项目中的原片已更换，请在对应的原始试次核对。")
    sheet = trial_recordings.read_sheet(workspace.project_dir)
    if not sheet.trial_id or sheet.trial_id != record["trial_id"]:
        raise ValueError("试次与原始拍摄记录不符。")
    root = CaptureStore().evidence(workspace, record["capture"])
    tracks = []
    for device, number in sorted(record["cameras"].items(), key=lambda item: item[1]):
        slot = record["devices"][device]
        if slot["state"] != "published":
            continue
        title = f"{number:02d} · {record['plan'][number - 1]}"
        if slot["meta"].get("timeSource") == "host_receive" and device not in record["data"].get("local", {}):
            raise ValueError(f"{title} 未登记为本次电脑录像，无法确认主机收帧时间来源。")
        matches = [r for r in sheet.recordings if r.camera == number and r.digest == slot["files"][0]["sha256"]]
        if len(matches) != 1:
            raise ValueError(f"{title} 原片与核收记录不符，请检查文件。")
        source = paths.workspace_path(matches[0].path)
        stamp = trial_recordings._stamp(source)
        if trial_recordings._digest(source) != matches[0].digest or trial_recordings._stamp(source) != stamp:
            raise ValueError(f"{title} 原片与核收记录不符，请检查文件。")
        track = load_track(root / _identifier(device), slot, title)
        track.source, track.stamp = source, stamp
        track.evidence.update(device=device, camera=number)
        tracks.append(track)
    if len(tracks) < 2:
        raise ValueError("至少需要两路已核收的原片。")
    return tracks


def windows(tracks):
    """Intersect continuous per-device segments. A window only establishes time coverage."""
    runs = [iter(t.runs()) for t in tracks]
    spans = [next(r, None) for r in runs]
    overlap = []
    while all(spans):
        start = max(t.clock[a]["host_ns"] for t, (a, b) in zip(tracks, spans))
        ends = [t.clock[b - 1]["host_ns"] for t, (a, b) in zip(tracks, spans)]
        end = min(ends)
        if start <= end:
            overlap.append(
                dict(
                    start_ns=start,
                    end_ns=end,
                    ranges=[[a + 1, b] for a, b in spans],
                    segments=[t.clock[a]["segment"] for t, (a, b) in zip(tracks, spans)],
                )
            )
        for i, stop in enumerate(ends):
            if stop == end:
                spans[i] = next(runs[i], None)
    return overlap


def parse_events(text):
    rows = []
    try:
        for row in text.splitlines():
            if row.strip():
                rows.append([int(v) for v in row.replace("，", " ").replace(",", " ").split()])
    except ValueError:
        raise ValueError("每行填写同一事件的整数帧号，以空格或逗号分隔。") from None
    return rows


def correction(points):
    # The reference camera's PTS defines the display axis. Fit device PTS to it, never use holdouts.
    if not points:
        return {}
    x, y = np.array(points, dtype=float).T
    result = dict(offset_ms=float(np.median(y - x)), samples=len(points))
    if len(points) >= 2:
        centered = x - x.mean()
        slope = float(np.dot(centered, y - y.mean()) / np.dot(centered, centered))
        result.update(origin_ms=float(x.mean()), reference_ms=float(y.mean()), drift_ppm=(slope - 1) * 1e6)
    return result


def nearest(t, bounds, tick):
    lo, hi = bounds
    if not t.clock[lo - 1]["host_ns"] <= tick <= t.clock[hi - 1]["host_ns"]:
        return None
    pos = bisect_left(t.clock, tick, lo - 1, hi, key=lambda v: v["host_ns"])
    return min(range(max(lo - 1, pos - 1), min(hi, pos + 1)), key=lambda j: abs(t.clock[j]["host_ns"] - tick))


def baseline(ref, t, k, spans):
    """Compare timestamp mismatch for equal ordinal frames and nearest samples on the same support."""
    errors = []
    for span in spans:
        a, b = span["ranges"][0]
        lo, hi = span["ranges"][k]
        for j in range(max(a, lo) - 1, min(b, hi)):
            tick = ref.clock[j]["host_ns"]
            if not span["start_ns"] <= tick <= span["end_ns"]:
                continue
            n = nearest(t, (lo, hi), tick)
            if n is not None:
                errors.append([abs(t.clock[x]["host_ns"] - tick) / 1e6 for x in (j, n)])
    if not errors:
        return None
    p50, p95 = np.percentile(errors, [50, 95], axis=0)
    return dict(
        count=len(errors), same_ms=[float(p50[0]), float(p95[0])], nearest_ms=[float(p50[1]), float(p95[1])]
    )


def compare(tracks, fit, held, resolution_ms=None, source=""):
    if len(tracks) < 2:
        raise ValueError("至少需要两路已核收的原片。")
    if resolution_ms is not None and not (0 < resolution_ms < math.inf):
        raise ValueError("事件参照的分辨率应为正数，不清楚可留空。")
    spans = windows(tracks)
    ref = tracks[0]
    events = []
    previous = [0] * len(tracks)
    for frames, role in sorted([(f, "fit") for f in fit] + [(f, "held") for f in held]):
        if len(frames) != len(tracks) or any(
            type(f) is not int or not 1 <= f <= len(t.pts) for t, f in zip(tracks, frames)
        ):
            raise ValueError("每行按机位顺序各填一个原片帧号，从 1 开始，不能超过该路总帧数。")
        if any(f <= prior for f, prior in zip(frames, previous)):
            raise ValueError("同一帧不能重复使用，各机位事件的先后顺序须一致。")
        previous = frames
        ms = [t.pts[f - 1] for t, f in zip(tracks, frames)]
        idx = next(
            (i for i, span in enumerate(spans) if all(a <= f <= b for f, (a, b) in zip(frames, span["ranges"]))),
            None,
        )
        if idx is None and role == "fit":
            raise ValueError(f"校时事件 {frames} 不在同一连续时钟区间，请更换事件。")
        events.append(dict(frames=list(frames), role=role, ms=ms, window=idx))
    results = []
    for k, t in enumerate(tracks[1:], 1):
        uses_receipt = any(track.evidence.get("timeSource") == "host_receive" for track in (ref, t))
        models = []
        for i in range(len(spans)):
            models.append(
                correction([(e["ms"][k], e["ms"][0]) for e in events if e["role"] == "fit" and e["window"] == i])
            )
        checks = []
        for event in events:
            if event["role"] != "held":
                continue
            i = event["window"]
            r, other = event["frames"][0] - 1, event["frames"][k] - 1
            x, y = event["ms"][k], event["ms"][0]
            phase = min(2, int(3 * y / ref.pts[-1]))
            check = dict(frames=[r + 1, other + 1], third=phase, window=i, start_ms=x - y)
            checks.append(check)
            if i is None:
                continue
            rt, ot = ref.clock[r], t.clock[other]
            tick = rt["host_ns"]
            if uses_receipt:
                check.update(receipt_ms=(ot["host_ns"] - tick) / 1e6, uncertainty_ms=None)
            else:
                check.update(
                    clock_ms=(ot["host_ns"] - tick) / 1e6,
                    uncertainty_ms=(ot["uncertainty_ns"] + rt["uncertainty_ns"]) / 1e6,
                )
            closest = nearest(t, spans[i]["ranges"][k], tick)
            if closest is not None:
                check.update(
                    nearest_frame=closest + 1,
                    nearest_ms=x - t.pts[closest],
                    pair_ms=(t.clock[closest]["host_ns"] - tick) / 1e6,
                )
            model = models[i]
            if model:
                check["offset_ms"] = x + model["offset_ms"] - y
            if "drift_ppm" in model:
                check["affine_ms"] = (
                    model["reference_ms"] + (x - model["origin_ms"]) * (1 + model["drift_ppm"] * 1e-6) - y
                )
        results.append(
            dict(
                camera=t.name,
                models=models,
                checks=checks,
                baseline=baseline(ref, t, k, spans),
                uses_receipt=uses_receipt,
            )
        )
    return dict(
        version=1,
        software=__version__,
        reference=ref.name,
        resolution_ms=resolution_ms,
        source=source.strip(),
        cameras=[dict(name=t.name, frame_count=len(t.pts), step_ms=t.step, **t.evidence) for t in tracks],
        windows=spans,
        events=events,
        results=results,
    )


def summary(data):
    resolution = data["resolution_ms"]
    title = f"{resolution:g} ms" if resolution else "未知"
    lines = [
        f"参照机位  {data['reference']}　事件参照分辨率  {title}",
        "原片帧间隔中位数（ms）  " + "  /  ".join(f"{t['step_ms']:.2f}" for t in data["cameras"]),
    ]
    intervals = data["windows"]
    if any(t.get("timeSource") == "host_receive" for t in data["cameras"]):
        receivers = "、".join(t["name"] for t in data["cameras"] if t.get("timeSource") == "host_receive")
        lines.append(f"{receivers} 使用主机收帧时间。采集与解码延迟、实际曝光时刻及其误差未知。")
    steps = [t["step_ms"] for t in data["cameras"]]
    if max(steps) > 1.05 * min(steps):
        lines.append("各路帧间隔不同，同序帧的时间差会随帧号变化。请用共同事件核对。")
    if intervals:
        zero = intervals[0]["start_ns"]
        lines.append("共同时间记录（以第一次重叠为零点，尚不能证明同步）")
        for n, span in enumerate(intervals, 1):
            start, end = (span["start_ns"] - zero) / 1e9, (span["end_ns"] - zero) / 1e9
            lines.append(f"  第 {n} 段　{start:.3f} 至 {end:.3f} 秒")
    else:
        lines.append("缺少连续可比的时间记录，只能核对以各自首帧为零的播放时间。")
    if not any(r["checks"] for r in data["results"]):
        lines.append("尚无独立留出事件。填写首、中、末段的共同事件后再判断对齐效果。")
    for result in data["results"]:
        lines.append("\n" + result["camera"] + "　相对参照机位")
        uses_receipt = result.get("uses_receipt", False)
        timing_key = "receipt_ms" if uses_receipt else "clock_ms"
        timing_label = "含收帧" if uses_receipt else "网络"
        if base := result.get("baseline"):
            a, b = base["same_ms"]
            c, d = base["nearest_ms"]
            lines.append(
                f"{'含主机收帧的记录' if uses_receipt else '网络时钟估计的'}绝对时差（中位数 / P95，共 {base['count']} 帧）"
                f"　同序 {a:.2f} / {b:.2f} ms　最近邻 {c:.2f} / {d:.2f} ms"
            )
            lines.append("最近邻按同一时钟选帧，时差变小不能证明真实动作更同步。")
        for i, model in enumerate(result["models"], 1):
            if model:
                drift = f"线性修正 {model['drift_ppm']:+.2f} ppm" if "drift_ppm" in model else "线性修正需两次校时"
                lines.append(
                    f"第 {i} 段　{model['samples']} 次校时　固定修正 {model['offset_ms']:+.2f} ms　{drift}"
                )
        checks = result["checks"]
        if not checks:
            continue
        lines.append("留出事件残差（ms）　正值表示本机位事件较晚")
        for c in checks:
            a, b = c["frames"]
            values = [
                f"{name} {c[k]:+.2f}"
                for name, k in (
                    ("起点", "start_ms"),
                    (timing_label, timing_key),
                    ("固定", "offset_ms"),
                    ("线性", "affine_ms"),
                )
                if k in c
            ]
            lines.append(f"{'首中末'[c['third']]}段　帧 {a} / {b}　" + "　".join(values))
            if "nearest_frame" in c:
                lines.append(
                    f"  最近邻选第 {c['nearest_frame']} 帧　事件相对选帧 {c['nearest_ms']:+.2f} ms"
                    f"　选帧时差估计 {c['pair_ms']:+.2f} ms"
                )
            if "clock_ms" in c:
                lines.append(f"  两机校时不确定度估计之和 {c['uncertainty_ms']:.2f} ms")
            elif "receipt_ms" in c:
                lines.append("  含主机收帧延迟，无法估计曝光时差。")
        for name, field in (("固定", "offset_ms"), ("线性", "affine_ms")):
            same = [c for c in checks if field in c]
            if same:
                values = [float(np.median([abs(c[k]) for c in same])) for k in ("start_ms", timing_key, field)]
                lines.append(
                    f"同组 {len(same)} 次留出事件的绝对残差中位数　"
                    f"起点 {values[0]:.2f}　{timing_label} {values[1]:.2f}　{name} {values[2]:.2f} ms"
                )
        if len({c["third"] for c in checks if timing_key in c}) < 3:
            lines.append("首、中、末段的独立时间证据不完整，无法核对整段漂移。")
    lines.append("\n缺失项没有可用依据。帧级核对不能证明同时曝光。")
    return "\n".join(lines)


def revisions(workspace, capture):
    return paths.workspace_path(workspace.project_dir / "source" / "alignments" / _identifier(capture))


def save_revision(workspace, record, report):
    if record.get("historical") or not report["events"]:
        raise ValueError("请选择当前原片并填写校时或留出事件。")
    current = next(
        (item for item in CaptureStore().list_for(workspace) if item["capture"] == record["capture"]), None
    )
    if not current or current.get("historical") or current["trial_id"] != record["trial_id"]:
        raise ValueError("项目中的试次或原片已经改变，请重新打开。")
    if [t.evidence for t in load_capture(workspace, current)] != [
        {k: v for k, v in t.items() if k not in ("name", "step_ms", "frame_count")} for t in report["cameras"]
    ]:
        raise ValueError("拍摄记录已改变，请重新核对时间。")
    root = revisions(workspace, current["capture"])
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone()
    revision = uuid4().hex
    out = paths.workspace_path(root / f"{stamp:%Y%m%d-%H%M%S}-{revision}.json")
    body = dict(
        report, capture=current["capture"], trial=current["trial_id"], revision=revision, created=stamp.isoformat()
    )
    encoded = json.dumps(body, ensure_ascii=False, allow_nan=False, indent=2).encode()
    with out.open("xb") as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())
    return out


class OriginalFrames:
    """Decode only the requested published frame. All methods run in one worker."""

    def __init__(self):
        self.reader = self.track = self.decoder = None
        self.last = 0

    def close(self):
        if self.reader is not None:
            self.reader.close()
        self.reader = self.track = self.decoder = None
        self.last = 0

    def read(self, track, number):
        import av

        if not 1 <= number <= len(track.pts) or track.source is None:
            raise ValueError("请定位到当前原片范围内的帧。")
        source = paths.workspace_path(track.source)
        if trial_recordings._stamp(source) != track.stamp:
            self.close()
            raise ValueError("原片已改变，请重新打开核对。")
        base = Fraction(track.evidence["time_base"])
        if track is not self.track:
            self.close()
            self.reader = av.open(str(source), format="mov", options={"err_detect": "explode"})
            self.stream = self.reader.streams.video[0]
            if self.stream.time_base != base:
                self.close()
                raise ValueError("原片时间基与核收记录不同。")
            self.track = track
        tick = track.first_tick + round(track.pts[number - 1] / (float(base) * 1000))
        if self.decoder is None or not self.last < number <= self.last + 12:
            self.reader.seek(tick, stream=self.stream, backward=True, any_frame=False)
            self.decoder = self.reader.decode(self.stream)
        for frame in self.decoder:
            if frame.is_corrupt or frame.pts is None or frame.pts > tick:
                break
            if frame.pts != tick:
                continue
            if frame.time_base != base or frame.rotation % 90:
                break
            self.last = number
            pixels = np.rot90(frame.to_ndarray(format="rgb24"), frame.rotation // 90)
            pixels = np.ascontiguousarray(pixels)
            h, w = pixels.shape[:2]
            image = QImage(pixels.data, w, h, pixels.strides[0], QImage.Format_RGB888).copy()
            if trial_recordings._stamp(source) != track.stamp or image.isNull():
                break
            return image
        self.close()
        raise ValueError(f"{track.name} 第 {number} 帧与原片时间表不符，不能选用。")


class _Picture(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(100, 74)
        self.image = QImage()

    def present(self, image):
        self.image = image
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#f1f1ed"))
            if self.image.isNull():
                return
            p.setRenderHint(QPainter.SmoothPixmapTransform)
            scale = min(self.width()/self.image.width(), self.height()/self.image.height())
            w, h = self.image.width()*scale, self.image.height()*scale
            p.drawImage(QRectF((self.width()-w)/2, (self.height()-h)/2, w, h), self.image)


class EventPicker(QWidget):
    """One pending request at most. The user confirms the displayed frame on every camera."""
    def __init__(self, dialog):
        super().__init__(dialog)
        self.dialog = dialog
        self.reader = OriginalFrames()
        self.requested = self.displayed = self.job = None
        self.poll = QTimer(self, interval=12)
        self.poll.timeout.connect(self._ready)
        self.clock = QTimer(self, interval=18)
        self.clock.timeout.connect(self._play)
        self.camera = combo([])
        self.camera.setAccessibleName("当前机位")
        self.camera.currentIndexChanged.connect(self._switch)
        self.title, self.rule = label("", "heading"), note("")
        self.view, self.reference = _Picture(), _Picture()
        self.pinned = label("", "muted")
        self.pinned.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.pinned.setAlignment(Qt.AlignCenter)
        self.left = col((self.reference, 1), self.pinned, gap=4)
        self.timeline = QSlider(Qt.Horizontal)
        self.timeline.setAccessibleName("原片帧号，从第 1 帧开始")
        self.timeline.valueChanged.connect(self._seek)
        self.timeline.sliderPressed.connect(self.pause)
        self.play = btn("播放", self.toggle)
        self.back = btn("上一帧", lambda: self.step(-1))
        self.forward = btn("下一帧", lambda: self.step(1))
        self.position = label("", "muted")
        self.position.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.seconds = edit()
        self.seconds.setFixedWidth(82)
        self.seconds.setAccessibleName("按原片秒数定位")
        self.seconds.editingFinished.connect(self.jump)
        self.mark = btn("选定此帧", self.confirm, primary=True)
        self.manual = btn("按帧号填写", dialog.edit_rows, kind="flat")
        self.sensor = btn("用传感器时间", dialog.recommended)
        self.sensor.hide()
        self.return_step = btn("上一步", self.previous)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(9)
        layout.addWidget(box(self.title, None, (self.camera, 1), self.manual, gap=6))
        layout.addWidget(self.rule)
        self.main = col((self.view, 1), self.position, gap=4)
        self.position.setAlignment(Qt.AlignCenter)
        layout.addWidget(box((self.left, 1), (self.main, 1), gap=8), 1)
        layout.addWidget(self.timeline)
        layout.addWidget(box(self.play, self.back, self.forward, None, self.seconds, label("秒"), gap=6))
        layout.addWidget(line())
        layout.addWidget(box(self.return_step, self.sensor, None, self.mark))
        self.pause()
        self.hide()

    def begin(self, role, start=1, *, more=False):
        self.pause()
        self.tracks = self.dialog.tracks
        self.role, self.more = role, more
        self.selected = [None] * len(self.tracks)
        self.start = start
        self.reference.present(QImage())
        self.return_step.setVisible(more or (role == "held" and bool(self.dialog.fit.toPlainText().strip())))
        self.return_step.setText("返回结果" if more else "重选校时画面")
        self.sensor.setText("按设备时间同步" if self.dialog.sensor_ok else "返回自动结果")
        self.sensor.setVisible(role == "fit" and not more and
                               bool(self.dialog.sensor_ok or self.dialog.auto_events))
        self.title.setText("校时 · 对齐起点" if role == "fit" else "复核 · 检查偏差")
        self.rule.setText(
            "逐路选同一次动作的同一瞬间，例如第一次拍手时双手刚碰到的画面。选完后还需另一次动作复核。"
            if role == "fit" else
            "另选一次动作，例如第二次拍手。各机位选同一瞬间，只检查偏差，不再调整时间。"
        )
        if not self.dialog.can_fit:
            self.title.setText("比较播放时间")
            self.rule.setText("缺少可比的时钟记录。可逐路选择同一瞬间，核对各自的播放时间。")
        with QSignalBlocker(self.camera):
            self.camera.clear()
            for i, track in enumerate(self.tracks):
                self.camera.addItem(track.name, i)
            self.camera.setCurrentIndex(0)
        self._switch(0)

    def previous(self):
        if self.more:
            self.dialog.results()
        else:
            rows = parse_events(self.dialog.fit.toPlainText())
            when = rows[-1][0] if rows else 1
            self.dialog.pick("fit", when, replace=True)

    def _switch(self, index):
        if index < 0:
            return
        self.pause()
        track = self.tracks[index]
        self.left.setVisible(index != 0 and self.selected[0] is not None)
        number = self.selected[index]
        if number is None:
            # Only suggest a nearby playback time. In particular never use the
            # fitted correction to preselect or accept an independent event.
            ref = self.selected[0] or self.start
            number = _by_time(track, self.tracks[0].pts[ref-1])
        with QSignalBlocker(self.timeline):
            self.timeline.setRange(1, len(track.pts))
            self.timeline.setValue(number)
        self._seek(number)

    def _seek(self, number):
        index = self.camera.currentIndex()
        track = self.tracks[index]
        self.seconds.setText(f"{track.pts[number-1]/1000:.3f}")
        title = f"{track.name}　" if self.selected[0] and index else ""
        self.position.setText(f"{title}第 {number} 帧  /  共 {len(track.pts)} 帧")
        self.position.setToolTip(self.position.text())
        self.back.setEnabled(number > 1)
        self.forward.setEnabled(number < len(track.pts))
        self.mark.setEnabled(False)
        self.requested = (index, number)
        self.displayed = None
        if not self.clock.isActive():
            self.view.present(QImage())
        self._decode()

    def _decode(self):
        if self.job is not None or self.requested is None:
            return
        index, number = self.reading = self.requested
        self.job = self.dialog.pool.submit(self.reader.read, self.tracks[index], number)
        self.poll.start()

    def _ready(self):
        if not self.job.done():
            return
        self.poll.stop()
        finished, self.job = self.job, None
        if self.reading != self.requested:
            self._decode()
            return
        try:
            self.view.present(finished.result())
            self.displayed = self.reading
            self.mark.setEnabled(not self.clock.isActive())
            remaining = [i for i, n in enumerate(self.selected) if n is None and i != self.reading[0]]
            self.mark.setText("选定并看下一机位" if remaining else
                              ("选定并查看结果" if self.role == "held" or self.more else "选定并继续复核"))
            if self.dialog.issue.text() != self.dialog.auto_issue:
                self.dialog.issue.clear()
        except (OSError, ValueError, KeyError, RuntimeError, IndexError, TypeError) as exc:
            self.pause()
            self.view.present(QImage())
            self.dialog.issue.setText(f"无法定位原片。{exc}")

    def step(self, offset):
        self.pause()
        self.timeline.setValue(self.timeline.value() + offset)

    def jump(self):
        self.pause()
        track = self.tracks[self.camera.currentIndex()]
        try:
            value = float(self.seconds.text()) * 1000
            if not 0 <= value <= track.pts[-1] + .5:
                raise ValueError
        except ValueError:
            self.dialog.issue.setText(f"请填写 0 至 {track.pts[-1]/1000:.3f} 秒之间的时间。")
            self.seconds.setText(f"{track.pts[self.timeline.value()-1]/1000:.3f}")
            return
        self.timeline.setValue(_by_time(track, value))

    def pause(self):
        self.clock.stop()
        self.play.setText("播放")
        self.mark.setEnabled(self.requested is not None and self.displayed == self.requested)

    def toggle(self):
        if self.clock.isActive():
            self.pause()
            return
        if self.timeline.value() == self.timeline.maximum():
            self.timeline.setValue(1)
        self.play.setText("暂停")
        self.mark.setEnabled(False)
        self.anchor = time.monotonic(), self.tracks[self.camera.currentIndex()].pts[self.timeline.value()-1]
        self.clock.start()

    def _play(self):
        if self.job is not None:
            return
        elapsed = self.anchor[1] + (time.monotonic()-self.anchor[0])*1000
        track = self.tracks[self.camera.currentIndex()]
        self.timeline.setValue(_by_time(track, elapsed))
        if elapsed >= track.pts[-1]:
            self.pause()

    def confirm(self):
        if self.displayed != (self.camera.currentIndex(), self.timeline.value()) or self.clock.isActive():
            return
        i, frame = self.displayed
        for role, editor in (("fit", self.dialog.fit), ("held", self.dialog.held)):
            rows = parse_events(editor.toPlainText())
            if self.dialog.replace and role == self.role:
                rows = rows[:-1]
            if any(i < len(row) and row[i] == frame for row in rows):
                used = "校时" if role == "fit" else "复核"
                self.dialog.issue.setText(f"第 {frame} 帧已用于{used}，不能重复使用。请另选一次动作。")
                return
        self.selected[i] = frame
        if i == 0:
            self.reference.present(self.view.image)
            self.pinned.setText(f"参照  {self.tracks[0].name}　 第 {frame} 帧")
            self.pinned.setToolTip(self.pinned.text())
        self.camera.setItemText(i, f"{self.tracks[i].name}　已选第 {frame} 帧")
        if None in self.selected:
            self.camera.setCurrentIndex(self.selected.index(None))
        else:
            if not self.dialog.add_event(self.role, list(self.selected), self.more):
                self.selected[i] = None
                self.camera.setItemText(i, self.tracks[i].name)

    def stop(self):
        self.pause()
        self.requested = self.displayed = None


def _by_time(track, ms):
    pos = bisect_left(track.pts, ms)
    return min(range(max(0, pos-1), min(len(track.pts), pos+1)), key=lambda i: abs(track.pts[i]-ms)) + 1


class AlignmentDialog(QDialog):
    """Review and analysis share one in-place task, including its back action."""

    def __init__(self, parent, workspace, *, analysis=False, record=None, review_issue=""):
        super().__init__(parent)
        from .timing_report import ReportView, help_button
        self.workspace, self.analysis = workspace, analysis
        self.record, self.tracks = None, []
        self.requested_capture = record and record["capture"]
        self.can_fit = self.sensor_ok = self.use_sensor = False
        self.revision = None
        self.setWindowTitle("视频同步")
        self.abort = threading.Event()
        self.auto_events = None
        self.original_evidence = None
        self.auto_issue = review_issue
        self.resize(828, 610)
        self.exit = btn("返回", self.reject, "prev", kind="flat")
        self.guide = help_button(self)
        self.issue = label("", "status", True)
        self.issue.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(7)
        self.start = btn("使用同步结果", self._copy, primary=True)
        self.separate = check("另存新试次")
        self.separate.setToolTip("默认复用时间映射与参数一致的工作视频。勾选后另存一份。")
        self.start.setVisible(analysis)
        self.separate.setVisible(analysis)
        if analysis and record is None:
            self.start.setText("统一帧率")
            layout.addWidget(box(self.exit, label(self.windowTitle(), "heading"), self.guide, None))
            layout.addWidget(line())
            layout.addSpacing(8)
            setup = getattr(parent, "setup", None)
            hardware = bool(setup and setup.skip.isChecked())
            manual = bool(setup and setup.manual.isChecked())
            heading = "已选择硬件同步" if hardware else "识别后手动选择动作" if manual else "开始分析时自动同步"
            self.method = label(heading, "heading")
            layout.addWidget(self.method)
            layout.addWidget(note(
                "已确认各路同时曝光且帧序一致时，可直接返回并开始分析。选择下方的动作同步会取消硬件同步。" if hardware else
                "可以直接进入分析。识别人体后，逐路选择同一个人、关节和动作时刻。" if manual else
                "通常无需额外操作。进入分析后点「开始分析」，软件将识别人体，按各机位的共同动作对齐。"))
            layout.addSpacing(11)
            layout.addWidget(line())
            layout.addWidget(label("需要自己指定动作时", "heading"))
            layout.addWidget(note("画面中有多人或连续重复动作时，可选「手动选择同步动作」。点击后进入分析设置。"))
            layout.addWidget(line())
            layout.addWidget(label("只统一帧率", "heading"))
            layout.addWidget(note("帧率不同时，分析会按需生成等帧率视频。也可先在此生成，保留原片。此操作不会对齐动作。"))
            self.start.setProperty("primary", False)
            layout.addWidget(box(self.start, self.separate, None))
            layout.addStretch()
            layout.addWidget(line())
            layout.addWidget(box(None, btn("手动选择同步动作", self.manual_action),
                                 btn("自动同步动作", self.auto_action, primary=not hardware)))
            return

        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Original timing")
        self.timer = QTimer(self, interval=65)
        self.timer.timeout.connect(self._poll)
        self.finished.connect(self._release)
        self.previous = combo([])
        self.previous.setMinimumContentsLength(12)
        self.previous.setAccessibleName("已保存的对时修订")
        self.previous.activated.connect(self._restore)
        self.stage = label("", "muted")
        self.stage.setMinimumWidth(self.stage.fontMetrics().horizontalAdvance("3 / 3") + 8)
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.stack.setMinimumSize(430, 312)
        layout.addWidget(box(self.exit, label(self.windowTitle(), "heading"), self.guide, self.stage,
                             None, (self.previous, 1), gap=6))
        layout.addWidget(line())
        layout.addWidget(self.stack, 1)
        layout.addWidget(self.issue)
        self.waiting = label("")
        self.waiting.setAlignment(Qt.AlignCenter)
        self.stack.addWidget(self.waiting)
        self.picker = EventPicker(self)
        self.devices = note("")
        self.fit, self.held = QPlainTextEdit(), QPlainTextEdit()
        self.report = ReportView("完整时间核对报告")
        self.source = edit(hint="如计时屏、闪光或拍手")
        self.resolution = edit(hint="未知可留空")
        self.resolution.setMaximumWidth(108)
        for title, field in (("用于校时", self.fit), ("独立复核", self.held)):
            field.setAccessibleName(title)
            field.setPlaceholderText("每行一个事件，如 38 40")
            field.setMinimumHeight(74)
            field.textChanged.connect(self._changed)
        self.source.textChanged.connect(self._changed)
        self.resolution.textChanged.connect(self._changed)
        self.run = btn("比较", self.results, primary=True)
        self.return_from_editor = btn("返回选帧", self._back_from_edit)
        self.editor = col(
            label("按帧号填写", "heading"), self.devices,
            note("每行填写一次动作。按上方机位顺序输入原片帧号，从 1 开始，用空格分隔。两栏请用不同的动作。"),
            (box((col(label("校时 · 用于调整起点"), (self.fit, 1), gap=4), 1),
                 (col(label("复核 · 只检查偏差"), (self.held, 1), gap=4), 1)), 1),
            box(label("事件参照"), (self.source, 1), label("分辨率 · ms"), self.resolution),
            line(), box(self.return_from_editor, None, self.run))
        self.brief = ReportView("同步结果与独立复核偏差")
        # Do not force the scroll area to fit the preferred height of a hidden
        # report/editor while selecting frames on a shorter screen.
        for area in (self.fit, self.held, self.report, self.brief):
            area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        self.recap = label("", "heading", True)
        self.add_fit = btn("添加校时事件", lambda: self.pick("fit", more=True))
        self.add_held = btn("添加复核事件", lambda: self.pick("held", more=True))
        self.modify = btn("修改帧号", self.edit_rows)
        self.edit_bar = box(self.add_fit, self.add_held, self.modify, None, gap=6)
        self.save = btn("保存修订", self._save, primary=not analysis)
        self.save.setToolTip("保存此次选帧和复核结果，不生成工作视频，不覆盖已有修订。")
        self.outcome = note("")
        self.outcome.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.show_details = btn("完整报告", lambda: self._page(self.details), "book", kind="flat")
        self.check_light = btn("检查明暗标记", self._check_light, kind="flat")
        self.check_light.setToolTip("逐路检查黑白切换与设备时间是否一致，可能需要扫描整段录像。")
        self.check_light.hide()
        self._checking_light = False
        self.overview = col(
            box((self.recap, 1), self.check_light, self.show_details),
            (self.brief, 1), self.edit_bar, self.outcome, line(),
            box(btn("重新选帧", self._new), None, self.separate, self.save, self.start, gap=6))
        self.close_details = btn("返回结果", lambda: self._page(self.overview), "prev")
        self.details = col((self.report, 1), line(), box(self.close_details, None, btn("复制报告", self._copy_report)))
        for page in (self.picker, self.editor, self.overview, self.details):
            self.stack.addWidget(page)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
        self._start(self._load, "正在核对各机位的原片和时间记录…")

    def _copy_report(self):
        from PySide6.QtCore import QMimeData
        from PySide6.QtWidgets import QApplication
        content = QMimeData()
        content.setHtml(self.report.toHtml())
        content.setText(self.report_text)
        QApplication.clipboard().setMimeData(content)
        self.issue.setText("已复制完整报告。")

    def _release(self):
        if getattr(self, "_released", False):
            return
        self._released = True
        self.abort.set()
        self.timer.stop()
        self.picker.stop()
        self.picker.poll.stop()
        self.pool.submit(self.picker.reader.close)
        self.pool.shutdown(wait=False)

    def _load(self):
        if not self.workspace:
            raise ValueError("请先打开需要核对的项目。")
        records = [
            r for r in CaptureStore().list_for(self.workspace)
            if not r.get("historical")
            and (not self.requested_capture or r["capture"] == self.requested_capture)
            and sum(s["state"] == "published" for s in r["devices"].values()) >= 2
        ]
        if len(records) != 1:
            raise ValueError("请选择含同一次拍摄、至少两路已核收原片的项目。")
        tracks = load_capture(self.workspace, records[0])
        ready, events, issue = False, None, self.auto_issue
        if self.analysis and not issue:
            from .timing_estimator import recommend
            ready, events, issue = recommend(self.workspace, records[0], tracks, self.abort.is_set)
        return records[0], tracks, ready, events, issue

    def _check_light(self):
        if not self.sensor_ok or self.timer.isActive():
            return
        from .timing_estimator import recommend
        record, tracks = self.record, self.tracks
        self._checking_light = True
        self._start(lambda: (record, tracks, *recommend(
            self.workspace, record, tracks, self.abort.is_set, check_light=True
        )), "正在逐路检查明暗标记，可能需要扫描整段录像…")

    def _start(self, work, hint):
        self.issue.clear()
        self.previous.setEnabled(False)
        self.stack.setEnabled(False)
        self.waiting.setText(hint)
        self.stack.setCurrentWidget(self.waiting)
        self.job = self.pool.submit(work)
        self.timer.start()

    def _poll(self):
        if not self.job.done():
            return
        self.timer.stop()
        self.stack.setEnabled(True)
        try:
            value = self.job.result()
            if not self.record or self._checking_light:
                self._checking_light = False
                self.record, self.tracks, self.sensor_ok, self.auto_events, self.auto_issue = value
                self.can_fit = bool(windows(self.tracks))
                self.devices.setText("顺序　" + "　/　".join(
                    f"{t.name}（{len(t.pts)} 帧）" for t in self.tracks))
                self._refresh()
                if self.sensor_ok or self.auto_events:
                    self.recommended()
                    self.issue.setText(self.auto_issue)
                else:
                    self._new()
                    self.issue.setText(self.auto_issue)
            else:
                self.revision = value
                self._refresh()
                self._page(self.overview)
                if self.after_save:
                    self.prepare(self.revision)
                else:
                    self.issue.setText("已保存新修订。" + (
                        "" if self.analysis else "可在「视频同步」中选用。"))
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RuntimeError) as exc:
            if self.tracks:
                self._page(self.overview)
                self.previous.setEnabled(True)
                self.issue.setText(f"无法保存。{exc}")
            else:
                self.waiting.setText(f"无法核对原片。{exc}")
                self.waiting.setWordWrap(True)

    def _refresh(self):
        self.previous.clear()
        self.previous.addItem("选择已保存的修订", None)
        files = list(revisions(self.workspace, self.record["capture"]).glob("*.json"))
        for file in sorted(files, key=lambda f: f.stat().st_mtime_ns, reverse=True):
            head = file.stem[:15]
            caption = f"{head[4:6]} 月 {head[6:8]} 日  {head[9:11]}:{head[11:13]}:{head[13:15]}"
            self.previous.addItem(f"{caption} · {file.stem[-6:]}", file.name)
            if self.revision == file:
                self.previous.setCurrentIndex(self.previous.count()-1)
        self.previous.setVisible(bool(files))
        self.previous.setEnabled(True)

    def _changed(self):
        self.revision = None
        self.report.clear()
        self.previous.setCurrentIndex(0)

    def _restore(self, index):
        name = self.previous.itemData(index)
        if not name:
            self._new()
            return
        try:
            file = paths.workspace_path(revisions(self.workspace, self.record["capture"]) / name)
            data = json.loads(file.read_bytes())
            if (data["capture"] != self.record["capture"] or data["trial"] != self.record["trial_id"]
                    or [t["raw_pts"] for t in data["cameras"]] != [t.evidence["raw_pts"] for t in self.tracks]):
                raise ValueError("历史修订与本次原片不符。")
            rows = {role: [e["frames"] for e in data["events"] if e["role"] == role]
                    for role in ("fit", "held")}
            actual = compare(self.tracks, rows["fit"], rows["held"])
            if actual["cameras"] != data["cameras"] or actual["windows"] != data["windows"]:
                raise ValueError("原片或时钟依据已改变。")
            for role, widget in (("fit", self.fit), ("held", self.held)):
                widget.setPlainText("\n".join("  ".join(map(str, row)) for row in rows[role]))
            self.source.setText(data.get("source", ""))
            self.resolution.setText(str(data.get("resolution_ms") or ""))
            self.original_evidence = data
            self.revision = file
            self.previous.setCurrentIndex(index)
            self.results()
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            self.previous.setCurrentIndex(0)
            self.issue.setText("无法读取这份修订，请核对拍摄编号和时间表。")

    def _new(self):
        self.original_evidence = None
        self.previous.setCurrentIndex(0)
        self.revision = None
        for item in (self.fit, self.held, self.source, self.resolution):
            item.clear()
        self._show_report()
        self.pick("fit" if self.can_fit else "held")

    def _page(self, page):
        self.picker.stop()
        self.issue.clear()
        self.stack.setCurrentWidget(page)
        self.stage.setText("完整报告" if page is self.details else "")

    def pick(self, role, start=None, *, more=False, replace=False):
        self._page(self.picker)
        self.replace = replace
        if start is None:
            start = 1 if role == "fit" else 1 + len(self.tracks[0].pts)//2
        self.picker.begin(role, start, more=more)
        if self.can_fit and not more:
            self.stage.setText("第 1 步　校时" if role == "fit" else "第 2 步　复核")

    def add_event(self, role, numbers, more):
        try:
            rows = {"fit": parse_events(self.fit.toPlainText()), "held": parse_events(self.held.toPlainText())}
            if self.replace and rows[role]:
                rows[role].pop()
            rows[role].append(numbers)
            compare(self.tracks, rows["fit"], rows["held"])
        except ValueError as exc:
            self.issue.setText(str(exc))
            return
        field = self.fit if role == "fit" else self.held
        field.setPlainText("\n".join("  ".join(map(str, row)) for row in rows[role]))
        if role == "fit" and not more:
            self.pick("held")
        else:
            self.results()
        return True

    def edit_rows(self):
        self.was_picker = self.stack.currentWidget() is self.picker
        self.return_from_editor.setText("返回选帧" if self.was_picker else "返回结果")
        self._page(self.editor)

    def _back_from_edit(self):
        try:
            compare(self.tracks, parse_events(self.fit.toPlainText()), parse_events(self.held.toPlainText()))
        except ValueError as exc:
            self.issue.setText(str(exc))
            return
        if self.was_picker:
            self._page(self.picker)
            self.picker._seek(self.picker.timeline.value())
        else:
            self.results()

    def _show_report(self, sensor=False):
        from .timing_report import report_html
        self.report.clear()
        try:
            text = self.resolution.text().strip() if not sensor else ""
            if text and not text.replace(".", "", 1).isdigit():
                raise ValueError("请填写正数，未知可留空。")
            result = compare(
                self.tracks, [] if sensor else parse_events(self.fit.toPlainText()),
                [] if sensor else parse_events(self.held.toPlainText()),
                float(text) if text else None, "" if sensor else self.source.text(),
            )
            original = self.original_evidence
            if not sensor and original and result["source"] == original.get("source"):
                if result["events"] == original["events"] and original.get("time_evidence"):
                    result["time_evidence"] = original["time_evidence"]
                elif result["events"] != original["events"] and result["source"].startswith("自动识别"):
                    result["source"] = "人工修订"
            self.report.show_report(report_html(result, sensor=sensor))
            return result
        except ValueError as exc:
            self.issue.setText(str(exc))

    def recommended(self):
        if self.sensor_ok:
            self.results(sensor=True)
        elif self.auto_events:
            self.original_evidence = self.auto_events
            for role, field in (("fit", self.fit), ("held", self.held)):
                field.setPlainText("\n".join("  ".join(map(str, e["frames"]))
                                            for e in self.auto_events["events"] if e["role"] == role))
            self.source.setText(self.auto_events["source"])
            self.resolution.clear()
            self.results()

    def results(self, *, sensor=False):
        from .analysis_time import time_grid
        from .timing_report import overview, report_html

        result = self._show_report(sensor)
        if result is None:
            return
        self._page(self.overview)
        self.use_sensor = sensor
        self.check_light.setVisible(bool(sensor and self.sensor_ok))
        self.edit_bar.setVisible(not sensor)
        self.save.setVisible(not sensor)
        self.add_fit.setEnabled(self.can_fit)
        grid = None
        try:
            grid, _ = time_grid(self.tracks, None if sensor else result)
            heading = "设备时间可用" if sensor else "共同事件复核通过"
            tip = ("点「使用同步结果」打开分析试次。原片保留，已有相同工作视频时直接复用。"
                   if self.analysis else "可保存本次修订。稍后在视频页打开「视频同步」使用。")
            self.report.show_report(report_html(result, grid=grid, sensor=sensor))
        except ValueError as exc:
            heading = "请复核选帧" if self.can_fit else "只能核对播放时间"
            tip = (str(exc) if self.can_fit else
                   "缺少连续的共同时间记录。可以保存核对结果，无法据此生成同步视频。")
        self.recap.setText(heading)
        self.report_text = summary(result)
        if grid:
            self.report_text = (f"分析帧率 {grid['fps']:g} 帧/秒　共同画面 {grid['complete']} / {grid['frames']} 帧"
                                f"　配对时差 P95 {grid['spread_p95_ms']:.2f} ms\n" + self.report_text)
        self.start.setEnabled(grid is not None)
        self.separate.setEnabled(grid is not None)
        self.outcome.setText(tip)
        self.outcome.setStyleSheet("color:#555650" if grid else "color:#815018")
        self.brief.show_report(overview(result, grid, sensor and grid is not None))

    def _save(self, *, prepare=False):
        if result := self._show_report():
            if not result["events"]:
                self.issue.setText("请先选取原片画面或填写事件帧号。")
                return
            self.after_save = prepare
            self._start(lambda: save_revision(self.workspace, self.record, result), "正在复核原片并保存新修订…")

    def _copy(self):
        if self.record is None or self.use_sensor or self.revision is not None:
            self.prepare(None if self.use_sensor else self.revision)
        else:
            self._save(prepare=True)
