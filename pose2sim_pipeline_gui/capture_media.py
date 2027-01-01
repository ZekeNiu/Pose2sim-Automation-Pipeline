"""Decode a phone take without changing it. All timestamps retain their clock and units."""
from __future__ import annotations

from array import array
from fractions import Fraction
import json
import os
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

from .capture_optics import observe_settings, setting_changes


def _records(file):
    with file.open("rb") as stream:
        while line := stream.readline(65537):
            if len(line) > 65536:
                raise ValueError("逐帧记录行过长，请核对手机原始记录。")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("逐帧记录无法识别，请核对手机原始记录。")
            yield row


def _timestamp_rows(file, info):
    """Read a prior timeline. Use relative rational PTS for playback comparison only."""
    base = Fraction(info["time_base"])
    for row in _records(file):
        if row["pts"] is not None and info["first_pts"] is not None:
            yield (row["pts"] - info["first_pts"]) * base, row["index"]


def inspect_clip(video: Path, timeline: Path, *, source=None) -> dict:
    """Decode all video frames, retain original PTS and mark uncertain correspondence.

    source is (raw timeline, raw report) when checking a converted working file.
    The resulting raw_index describes matching playback times only, not exposure.
    """
    import av

    count = corrupt = missing = repeated = backwards = matched = 0
    first = last = None
    steps = array("q")
    pending = NamedTemporaryFile(mode="w", encoding="utf-8", dir=timeline.parent, delete=False)
    path = Path(pending.name)
    reader = _timestamp_rows(*source) if source else iter(())
    try:
        with pending, av.open(str(video), format="mov", options={"err_detect": "explode"}) as container:
            if len(container.streams.video) != 1:
                raise ValueError("录像应含一路视频，请检查手机原片。")
            stream = container.streams.video[0]
            base = stream.time_base
            if base is None or base <= 0:
                raise ValueError("录像的时间基无效，请保留手机原片。")
            point = next(reader, None)
            width, height = stream.width, stream.height
            for frame in container.decode(stream):
                if frame.is_corrupt or frame.width != width or frame.height != height:
                    corrupt += 1
                pts = frame.pts
                row = {"index": count, "pts": pts}
                if not count:
                    first = pts
                if pts is None:
                    missing += 1
                elif last is not None:
                    step = pts - last
                    repeated += step == 0
                    backwards += step < 0
                    if step > 0:
                        steps.append(step)
                if source and pts is not None and first is not None:
                    position = (pts - first) * base
                    while point and point[0] < position:
                        point = next(reader, None)
                    if point and point[0] == position:
                        row["raw_index"] = point[1]
                        matched += 1
                        point = next(reader, None)
                pending.write(json.dumps(row, separators=(",", ":")) + "\n")
                count += 1
                last = pts
            if not count or corrupt or (stream.frames and count != stream.frames):
                raise ValueError("录像未能完整解码，请保留手机原片并核对文件。")
            pending.flush()
            os.fsync(pending.fileno())
        path.replace(timeline)
    except av.FFmpegError as exc:
        raise ValueError("录像解码失败，请核对手机原片和传输记录。") from exc
    finally:
        pending.close()
        path.unlink(missing_ok=True)
        if source:
            reader.close()
    # An unusual interval is a diagnostic. It does not by itself prove a dropped frame.
    typical = median(steps) if steps else 0
    elapsed = float((last - first) * base) if first is not None and last is not None else None
    report = dict(frames=count, width=width, height=height, first_pts=first, last_pts=last,
                  time_base=str(base), span_s=elapsed, missing_pts=missing, duplicate_pts=repeated,
                  reversed_pts=backwards, gap_count=sum(s > typical * 1.5 for s in steps),
                  max_interval_ms=float(max(steps, default=0) * base * 1000),
                  median_interval_ms=float(typical * base * 1000),
                  fps=(count - 1) / elapsed if elapsed and elapsed > 0 and not backwards else None)
    if source:
        report["matching_raw_pts"] = matched
        report["same_timeline"] = (count == matched == source[1]["frames"] and not
                                   any((missing, backwards, repeated, source[1]["missing_pts"],
                                        source[1]["reversed_pts"], source[1]["duplicate_pts"])))
    return report


def check_phone(folder: Path, capture: str, device: str) -> tuple[dict, dict]:
    meta = json.loads((folder / "meta.json").read_bytes())
    if (not isinstance(meta, dict) or meta.get("capture") != capture or meta.get("device") != device
            or not isinstance(meta.get("config", {}), dict)):
        raise ValueError("手机原片的拍摄编号或设备不符，请核对来源。")
    if type(meta.get("frames")) is not int or meta["frames"] < 1:
        raise ValueError("缺少有效录像帧数，请核对手机的拍摄记录。")
    # Compare the encoded presentation timeline to the actual file, not
    # codec callback times or the nominal frame rate.
    samples = array("q")
    sensors = 0
    edges = [meta.get("firstNs"), meta.get("lastNs")]
    timed = all(type(t) is int and t > 0 for t in edges) and edges[0] <= edges[1]
    ranges = {}
    seen = [0, 0]
    first_encoder = last_encoder = None
    for row in _records(folder / "frames.jsonl"):
        if row.get("kind") == "sample":
            if type(row.get("pts_us")) is not int or not 0 <= row["pts_us"] < 2**63:
                raise ValueError("手机编码帧时间戳无效，请核对原片。")
            last_encoder = row.get("encoder_us")
            if not samples:
                first_encoder = last_encoder
            samples.append(row["pts_us"])
        elif row.get("kind") == "sensor":
            sensors += 1
            t = row.get("sensor_ns")
            if timed and type(t) is int and edges[0] <= t <= edges[1]:
                observe_settings(ranges, row)
            for i, edge in enumerate(edges):
                seen[i] += row.get("sensor_ns") == edge
    timeline = folder / "raw_pts.jsonl"
    report = inspect_clip(folder / "video.mp4", timeline)
    if report["frames"] != meta["frames"] or len(samples) != meta["frames"]:
        raise ValueError(f"已解码 {report['frames']} 帧，手机登记 {meta['frames']} 帧，"
                         f"编码时间记录 {len(samples)} 条。请保留原片并核对完整性。")
    warnings = []
    unit = Fraction(report["time_base"])
    mismatched = sum(abs((samples[i] - samples[0]) - instant * 1_000_000) > 1 + unit * 1_000_000
                     for instant, i in _timestamp_rows(timeline, report))
    irregular = any(report[k] for k in ("missing_pts", "duplicate_pts", "reversed_pts"))
    if irregular or mismatched:
        warnings.append("原片的播放时间有异常或与编码记录不符，请核对原始时间表。")
    linked = meta.get("timeSource") == "sensor_realtime" and not irregular and not mismatched and all(
        type(edge) is int and type(us) is int and edge > 0 and abs(edge - us * 1000) < 1000 and n == 1
        for edge, us, n in zip(edges, (first_encoder, last_encoder), seen))
    if meta.get("timeSource") == "sensor_realtime" and not linked:
        warnings.append("首末帧与传感器时间的对应依据不足，无法估计跨机时差。")
    if linked:
        report["sensor_ranges"] = ranges
        if change := setting_changes(ranges):
            warnings.append(change)
    if report["gap_count"]:
        warnings.append(f"{report['gap_count']} 处帧间隔超过中位数的 1.5 倍，最长 "
                        f"{report['max_interval_ms']:.1f} ms。变帧率也可能出现长间隔。")
    report.update(samples=len(samples), sensor_rows=sensors, clock_verified=linked,
                  encoder_pts_mismatch=mismatched, warnings=warnings)
    return meta, report
