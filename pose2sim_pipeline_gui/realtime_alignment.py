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
from statistics import median
from uuid import uuid4

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QDialog, QPlainTextEdit, QVBoxLayout

from . import __version__, paths, trial_recordings
from .capture_media import ClockHistory, _records
from .capture_store import CaptureStore, _identifier, _manifest
from .lab_ui import box, btn, col, combo, edit, label, note


@dataclass
class Track:
    name: str
    pts: list[float]  # raw PTS, relative milliseconds
    clock: list[dict]  # mapped sensor timestamps OR explicitly labelled host receipt times
    evidence: dict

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
        if (
            len(matches) != 1
            or trial_recordings._digest(paths.workspace_path(matches[0].path)) != matches[0].digest
        ):
            raise ValueError(f"{title} 原片与核收记录不符，请检查文件。")
        track = load_track(root / _identifier(device), slot, title)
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
        for line in text.splitlines():
            if line.strip():
                rows.append([int(v) for v in line.replace("，", " ").replace(",", " ").split()])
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


class AlignmentDialog(QDialog):
    def __init__(self, parent, workspace):
        super().__init__(parent)
        self.setWindowTitle("原片时间对齐")
        self.resize(846, 661)
        self.workspace = workspace
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Original timing")
        self.finished.connect(lambda: self.pool.shutdown(wait=False, cancel_futures=True))
        self.timer = QTimer(self, interval=80)
        self.timer.timeout.connect(self._poll)
        self.record, self.tracks = None, []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        self.devices = note("")
        self.issue = note("")
        self.fit, self.held, self.report = (QPlainTextEdit() for _ in range(3))
        self.report.setReadOnly(True)
        for field in (self.fit, self.held):
            field.setMaximumHeight(112)
            field.setPlaceholderText("每行一个事件，用空格或逗号分隔帧号")
            field.textChanged.connect(self.report.clear)
        self.source = edit(hint="如独立计时屏、闪光或拍手")
        self.resolution = edit(hint="未知可留空")
        self.resolution.setMaximumWidth(126)
        self.resolution.textChanged.connect(self.report.clear)
        self.previous = combo([("本次核对", None)])
        self.previous.activated.connect(self._restore)
        self.run = btn("比较", self._show_report, primary=True)
        self.save = btn("另存为新修订", self._save)
        layout.addWidget(box(label("原片时间对齐", "title"), None, label("核对记录"), (self.previous, 1)))
        layout.addWidget(self.devices)
        layout.addWidget(
            note(
                "原片第一帧为 1。按上方顺序填写同一瞬间的各路帧号。"
                "固定偏移需一次校时，线性漂移需两次。另留首、中、末事件核对效果。"
            )
        )
        layout.addWidget(box((col(label("用于校时"), self.fit), 1), (col(label("独立留出核对"), self.held), 1)))
        layout.addWidget(
            box(label("事件参照"), (self.source, 1), label("参照分辨率 · ms"), self.resolution, self.run)
        )
        layout.addWidget(self.report, 1)
        layout.addWidget(box((self.issue, 1), self.save, btn("关闭", self.close)))
        self._start(self._load, "正在核对原片摘要和时间表…")

    def _load(self):
        if not self.workspace:
            raise ValueError("请先打开需要核对的项目。")
        records = [
            r
            for r in CaptureStore().list_for(self.workspace)
            if not r.get("historical") and sum(s["state"] == "published" for s in r["devices"].values()) >= 2
        ]
        if len(records) != 1:
            raise ValueError("请选择含同一次拍摄、至少两路已核收原片的项目。")
        return records[0], load_capture(self.workspace, records[0])

    def _start(self, work, hint):
        self.issue.setText(hint)
        for w in (self.fit, self.held, self.source, self.resolution, self.previous, self.run, self.save):
            w.setEnabled(False)
        self.job = self.pool.submit(work)
        self.timer.start()

    def _poll(self):
        if not self.job.done():
            return
        self.timer.stop()
        try:
            value = self.job.result()
            if not self.record:
                self.record, self.tracks = value
                self.devices.setText(
                    "机位顺序　" + "　/　".join(f"{t.name}（{len(t.pts)} 帧）" for t in self.tracks)
                )
                self._show_report()
            else:
                self.issue.setText("已保存新修订。原片、实时结果和离线设置保持不变。")
            self.previous.clear()
            self.previous.addItem("本次核对", None)
            for file in sorted(revisions(self.workspace, self.record["capture"]).glob("*.json"), reverse=True):
                self.previous.addItem(file.stem[:15] + " · " + file.stem[-6:], str(file.name))
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, RuntimeError) as exc:
            self.issue.setText(f"无法完成核对。{exc}")
        for w in (self.fit, self.held, self.source, self.resolution, self.previous, self.run, self.save):
            w.setEnabled(bool(self.tracks))

    def _restore(self, index):
        name = self.previous.itemData(index)
        try:
            data = {}
            if name:
                file = paths.workspace_path(revisions(self.workspace, self.record["capture"]) / name)
                data = json.loads(file.read_bytes())
                if (
                    data["capture"] != self.record["capture"]
                    or data["trial"] != self.record["trial_id"]
                    or [t["raw_pts"] for t in data["cameras"]] != [t.evidence["raw_pts"] for t in self.tracks]
                ):
                    raise ValueError("历史修订与本次原片不符。")
            for role, widget in (("fit", self.fit), ("held", self.held)):
                widget.setPlainText(
                    "\n".join(
                        "  ".join(map(str, e["frames"])) for e in data.get("events", []) if e["role"] == role
                    )
                )
            self.source.setText(data.get("source", ""))
            self.resolution.setText(str(data.get("resolution_ms") or ""))
            if name:
                self.report.setPlainText(summary(data))
                self.issue.setText("已载入历史修订。修改后请重新比较并另存。")
            else:
                self._show_report()
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            self.issue.setText("无法读取这份修订，请核对拍摄编号和时间表。")

    def _show_report(self):
        self.report.clear()
        try:
            text = self.resolution.text().strip()
            if text and not text.replace(".", "", 1).isdigit():
                raise ValueError("请填写正数，未知可留空。")
            result = compare(
                self.tracks,
                parse_events(self.fit.toPlainText()),
                parse_events(self.held.toPlainText()),
                float(text) if text else None,
                self.source.text(),
            )
            self.report.setPlainText(summary(result))
            self.issue.setText("仅比较时间记录，不改变分析设置。")
            return result
        except ValueError as exc:
            self.issue.setText(str(exc))

    def _save(self):
        if result := self._show_report():
            self._start(lambda: save_revision(self.workspace, self.record, result), "正在复核原片并另存…")
