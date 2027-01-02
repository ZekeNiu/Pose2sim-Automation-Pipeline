"""Decode a phone take without changing it. All timestamps retain their clock and units."""
from __future__ import annotations

from array import array
from bisect import bisect_left, bisect_right
from fractions import Fraction
import json
import math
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


def inspect_clip(video: Path, timeline: Path, *, source=None, annotation=None) -> dict:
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
                if annotation:
                    row.update(annotation(count, pts, first, base))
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


def valid_clock(clock, host):
    if not isinstance(clock, dict) or type(host) is not int:
        return False
    anchor = clock.get("anchor_ns", host)
    rate = clock.get("drift_ppm")
    return (type(anchor) is int and type(clock.get("offset")) is int
            and type(clock.get("uncertainty")) is int and clock["uncertainty"] >= 0
            and (rate is None or (type(rate) in (int, float) and math.isfinite(rate) and abs(rate) <= 1000)))


class ClockHistory:
    """Map samples only within observed clock segments. Never bridge a lost connection."""
    def __init__(self, events):
        self.anchors = []
        self.bounds = {}
        for event in events:
            segment, stamp = event.get("segment"), event.get("host_ns")
            if not segment or type(stamp) is not int:
                continue
            window = self.bounds.setdefault(segment, [stamp, stamp])
            window[0], window[1] = min(stamp, window[0]), max(stamp, window[1])
            clock = event.get("clock")
            if not valid_clock(clock, stamp):
                continue
            anchor = clock.get("anchor_ns", stamp)
            self.anchors.append((anchor+clock["offset"], anchor, segment, clock))
        self.anchors.sort(key=lambda a: a[0])
        self.times = [a[0] for a in self.anchors]

    def map(self, sensor_ns):
        lo = bisect_left(self.times, sensor_ns - 5_000_000_000)
        hi = bisect_right(self.times, sensor_ns + 5_000_000_000)
        best = {}
        bracket = {}
        for tick, host, segment, clock in self.anchors[lo:hi]:
            delta = sensor_ns - tick
            rate = 1 + (clock.get("drift_ppm") or 0) * 1e-6
            estimate = host + round(delta / rate)
            start, end = self.bounds[segment]
            if clock.get("mapping_version") == 2:
                pair = bracket.setdefault(segment, [None, None])
                if delta >= 0:
                    pair[0] = (tick, host, clock)
                elif pair[1] is None:
                    pair[1] = (tick, host, clock)
            if start <= estimate <= end and (segment not in best or abs(delta) < best[segment][0]):
                best[segment] = (abs(delta), dict(host_ns=estimate, segment=segment,
                                                  uncertainty_ns=clock["uncertainty"],
                                                  drift_ppm=clock.get("drift_ppm")))
        if len(best) != 1:
            return {}
        segment, (_, selected) = next(iter(best.items()))
        left, right = bracket.get(segment, (None, None))
        if not (left and right):
            return selected
        t0, h0, c0 = left
        t1, h1, c1 = right
        # Only interpolate between nearby, compatible anchors. Older files
        # retain the original nearest-anchor mapping and saved revisions.
        span = h1-h0
        if not 0 < span <= 5_000_000_000:
            return {}
        if abs((t1-t0)-span) > c0["uncertainty"] + c1["uncertainty"] + span*.001:
            return {}
        alpha = (sensor_ns-t0)/(t1-t0)
        estimate = h0 + round(alpha*span)
        if not self.bounds[segment][0] <= estimate <= self.bounds[segment][1]:
            return {}
        # The local anchor slope can be dominated by network jitter. Never
        # advertise better uncertainty than either bracketing clock.
        return dict(selected, host_ns=estimate, uncertainty_ns=max(c0["uncertainty"], c1["uncertainty"]))


def check_phone(folder: Path, capture: str, device: str, *, events=()) -> tuple[dict, dict]:
    meta = json.loads((folder / "meta.json").read_bytes())
    if (not isinstance(meta, dict) or meta.get("capture") != capture or meta.get("device") != device
            or not isinstance(meta.get("config", {}), dict)):
        raise ValueError("手机原片的拍摄编号或设备不符，请核对来源。")
    if type(meta.get("frames")) is not int or meta["frames"] < 1:
        raise ValueError("缺少有效录像帧数，请核对手机的拍摄记录。")
    # Compare the encoded presentation timeline to the actual file, not
    # codec callback times or the nominal frame rate.
    samples = array("q")
    encoders, hosts = array("q"), array("q")
    stamps, frames, exposure, rolling = (array("q") for _ in range(4))
    def tick(value):
        return value if type(value) is int and 0 <= value < 2**63 else -1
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
            encoders.append(tick(last_encoder))
            hosts.append(tick(row.get("host_ns")))
            if not samples:
                first_encoder = last_encoder
            samples.append(row["pts_us"])
        elif row.get("kind") == "sensor":
            sensors += 1
            t = row.get("sensor_ns")
            if tick(t) > 0:
                stamps.append(t)
                frames.append(tick(row.get("frame")))
                exposure.append(tick(row.get("exposure_ns")))
                rolling.append(tick(row.get("rolling_ns")))
            if timed and type(t) is int and edges[0] <= t <= edges[1]:
                observe_settings(ranges, row)
            for i, edge in enumerate(edges):
                seen[i] += row.get("sensor_ns") == edge
    timeline = folder / "raw_pts.jsonl"
    history = ClockHistory(events)
    ordered = all(stamps[i] >= stamps[i-1] for i in range(1, len(stamps)))
    matched = mapped = 0
    previous = -1
    spans = []

    def annotate(index, pts, first, base):
        nonlocal matched, mapped, previous
        if index >= len(samples) or pts is None or (index and first is None):
            return {}
        row = {"pts_us": samples[index], "encoder_us": encoders[index] if encoders[index] >= 0 else None}
        if abs((samples[index]-samples[0]) - (pts-(first if index else pts))*base*1_000_000) > 1 + base*1_000_000:
            return row
        if meta.get("timeSource") == "host_receive":
            if hosts[index] > 0:
                row.update(host_ns=hosts[index], timeSource="host_receive")
            return row
        if not ordered or encoders[index] <= 0:
            return row
        ns = encoders[index] * 1000
        i = bisect_left(stamps, ns-999)
        if i <= previous or bisect_right(stamps, ns+999) != i+1:
            return row
        previous = i
        matched += 1
        row.update(sensor_ns=stamps[i], timeSource=meta.get("timeSource", "unknown"))
        for name, values in (("frame", frames), ("exposure_ns", exposure), ("rolling_ns", rolling)):
            if values[i] >= 0:
                row[name] = values[i]
        if row["timeSource"] == "sensor_realtime" and (mapping := history.map(stamps[i])):
            row.update(mapping)
            mapped += 1
            host = mapping["host_ns"]
            if (not spans or spans[-1]["segment"] != mapping["segment"] or spans[-1]["last"] != index-1
                    or not 0 < host-spans[-1]["end_ns"] <= 100_000_000):
                spans.append(dict(segment=mapping["segment"], first=index, start_ns=host,
                                  max_uncertainty_ns=0))
            spans[-1].update(last=index, end_ns=host, max_uncertainty_ns=max(
                mapping["uncertainty_ns"], spans[-1]["max_uncertainty_ns"]))
        return row

    report = inspect_clip(folder / "video.mp4", timeline, annotation=annotate)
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
    linked = meta.get("timeSource") == "sensor_realtime" and matched == len(samples) and not irregular and not mismatched and all(
        type(edge) is int and type(us) is int and edge > 0 and abs(edge - us * 1000) < 1000 and n == 1
        for edge, us, n in zip(edges, (first_encoder, last_encoder), seen))
    if meta.get("timeSource") == "sensor_realtime" and not linked:
        warnings.append(f"仅 {matched}/{len(samples)} 帧可唯一匹配传感器时间，或首末记录异常，请检查时间对应。")
    if linked:
        report["sensor_ranges"] = ranges
        if change := setting_changes(ranges):
            warnings.append(change)
    if report["gap_count"]:
        warnings.append(f"{report['gap_count']} 处帧间隔超过中位数的 1.5 倍，最长 "
                        f"{report['max_interval_ms']:.1f} ms。变帧率也可能出现长间隔。")
    report.update(samples=len(samples), sensor_rows=sensors, clock_verified=linked,
                  sensor_matches=matched, host_mapped=mapped, mapped_intervals=spans[:256],
                  interval_count=len(spans), timeSource=meta.get("timeSource", "unknown"),
                  encoder_pts_mismatch=mismatched, warnings=warnings)
    return meta, report
