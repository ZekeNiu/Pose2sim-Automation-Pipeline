"""Conservative fixed-offset candidates from events in a single capture.

Host-receipt stamps constrain *which* repetition to compare. They are never
substituted for an exposure time. Fit and holdout use original frame PTS.
"""
from __future__ import annotations

from contextlib import ExitStack, closing
from collections import OrderedDict
import json
from threading import Lock

import numpy as np

from . import paths
from .realtime_alignment import compare, windows


def _stop(stopped):
    if stopped():
        raise InterruptedError("已取消同步。")


def _poses(workspace, record, tracks, stopped):
    """Only use preview landmarks that can be traced to a recorded frame."""
    from .realtime_records import Measurement
    from .realtime_review import VerifiedVideo

    session = paths.workspace_path(
        workspace.project_dir / "source/realtime" / record["capture"] / "session.json"
    )
    if not session.is_file():
        return {}
    measurement = Measurement(session)
    if measurement.partial or measurement.meta.get("interruptions"):
        return {}
    with ExitStack() as stack:
        views = {}
        for track in tracks:
            name = f"cam{track.evidence['camera']:02d}"
            view = stack.enter_context(closing(VerifiedVideo(measurement, name)))
            if view.path != track.source or not view.pts:
                return {}
            views[name] = view
        channels = {
            key: [np.full(len(t.pts), np.nan) for t in tracks]
            for key in ("髋部起伏", "双手间距")
        }
        ids = {name: set() for name in views}
        with measurement.file.open("rb") as stream:
            for line in stream:
                _stop(stopped)
                row = json.loads(line)
                result = row["result"]
                for j, (name, view) in enumerate(views.items()):
                    q = result["quality"]["views"].get(name, {})
                    xy = result["points2d"].get(name, {})
                    if not xy or name not in row["frames"]:
                        continue
                    tick = view.match(row)
                    if tick is None:
                        continue
                    ids[name].add(q.get("track"))
                    if (len(ids[name]) != 1 or q.get("detections", 1) > 1
                            or q.get("index") != row["frames"][name]["index"]):
                        return {}
                    scores = result["scores"][name]
                    frame = view.row_at[tick][0]
                    for kind, a, b in (("髋部起伏", "LHip", "RHip"), ("双手间距", "LWrist", "RWrist")):
                        if min(scores.get(a, 0), scores.get(b, 0)) < .5 or not {a, b} <= xy.keys():
                            continue
                        value = ((xy[a][1] + xy[b][1]) / 2 if kind == "髋部起伏"
                                 else -np.linalg.norm(np.subtract(xy[a], xy[b])))
                        channels[kind][j][frame] = value / q["size"][1]
    return channels


def _panels(previous, image, index):
    """Find high-contrast screen-sized rectangles, never a single bright pixel."""
    import cv2

    events = []
    for sign, before, after in ((1, previous, image), (-1, image, previous)):
        mask = ((before < 95) & (after > 145) & (after-before > 90)).astype(np.uint8)
        if mask.sum() < 48:
            continue
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for x, y, w, h, area in stats[1:count]:
            if min(w, h) < 5 or area < 48 or area < .64*w*h or max(w, h) > 3*min(w, h):
                continue
            events.append((index, sign, int(x), int(y), int(w), int(h)))
    return events


def _panel_edges(events, split):
    """Two opposite transitions must identify a unique stationary region in training."""
    def matches(a, b):
        _, _, x, y, w, h = a
        _, _, u, v, width, height = b
        area = max(0, min(x+w, u+width)-max(x, u)) * max(0, min(y+h, v+height)-max(y, v))
        return area >= .65 * (w*h + width*height-area)

    if not events or len(events) > 250:
        return []
    found = {}
    for first in events:
        if first[0] >= split:
            break
        run = tuple(item[:2] for item in events if matches(first, item))
        train = tuple(row for row in run if row[0] < split)
        if len(train) >= 2 and all(a[1] != b[1] for a, b in zip(train, train[1:])):
            found.setdefault(train, run)
    if len(found) != 1:
        return []
    seq = next(iter(found.values()))
    return list(seq) if all(a[1] != b[1] for a, b in zip(seq, seq[1:])) else []


_EDGE_CACHE = OrderedDict()
_REQUESTED = OrderedDict()
_CACHE_LOCK = Lock()


def _light_edges(track, split, stopped):
    """Keep event indices only, never pixels. load_capture verifies both
    digests on entry. A cancelled/failed decode cannot populate the cache.
    """
    from .trial_recordings import _stamp

    _stop(stopped)
    digest = track.evidence.get("files", {}).get("video.mp4")
    timeline = track.evidence.get("raw_pts")
    if not digest or not timeline or not track.stamp:
        return _decode_edges(track, split, stopped)
    key = digest, timeline, track.stamp, track.first_tick, len(track.pts), split
    if _stamp(track.source) != track.stamp:
        raise ValueError("原片已改变，请重新打开视频同步。")
    with _CACHE_LOCK:
        if key in _EDGE_CACHE:
            _EDGE_CACHE.move_to_end(key)
            return list(_EDGE_CACHE[key])
    edges = _decode_edges(track, split, stopped)
    _stop(stopped)
    if _stamp(track.source) != track.stamp:
        raise ValueError("核对期间原片已改变，请重新打开视频同步。")
    if len(edges) <= 4096:
        with _CACHE_LOCK:
            _EDGE_CACHE[key] = tuple(edges)
            if len(_EDGE_CACHE) > 32:
                _EDGE_CACHE.popitem(last=False)
    return edges


def _decode_edges(track, split, stopped):
    """Read original PTS for global changes or a stationary alternating display."""
    import av

    edges, panels = [], []
    previous = None
    count = 0
    with av.open(str(track.source)) as movie:
        stream = movie.streams.video[0]
        # Limit decoder parallelism on capture/analysis machines.
        stream.codec_context.thread_count = 3
        stream.thread_type = "AUTO"
        for frame in movie.decode(stream):
            _stop(stopped)
            if count >= len(track.pts) or frame.is_corrupt or frame.pts is None:
                raise ValueError(f"{track.name} 的画面或时间戳不完整，请核对原片。")
            ms = float((frame.pts - track.first_tick) * stream.time_base) * 1000
            if abs(ms - track.pts[count]) > .05:
                raise ValueError(f"{track.name} 的原片播放时间与逐帧记录不同。")
            scale = min(1, 160 / max(frame.width, frame.height))
            small = frame.reformat(width=max(1, round(frame.width*scale)), height=max(1, round(frame.height*scale)),
                                   format="gray").to_ndarray().astype(np.int16)
            if previous is not None:
                change = small - previous
                sign = int(np.sign(np.median(change[::4, ::4])))
                if np.mean(sign * change >= 24) >= .70:
                    edges.append((count, sign))
                elif len(panels) <= 250:
                    panels.extend(_panels(previous, small, count))
            count += 1
            previous = small
            if count == split and len(edges) < 2 and not _panel_edges(panels, split):
                # No way to make two distinct training events. Never
                # repurpose a validation event as a fitting observation.
                return []
    # Repeated nearby edges are often auto-exposure response or flicker.
    if len(track.pts) != count:
        raise ValueError(f"{track.name} 的原片未完整解码。")
    return edges if sum(i < split for i, _ in edges) >= 2 else _panel_edges(panels, split)


def _crossings(track, values, split):
    """Freeze the amplitude threshold on the fit interval only."""
    times = np.asarray(track.pts)
    valid = np.flatnonzero(np.isfinite(values))
    train = values[valid[valid < split]]
    if len(train) < 16:
        return []
    low, high = np.percentile(train, [10, 90])
    if high-low < .06:
        return []
    midpoint = (low + high) / 2
    # The centre between the two crossings is less sensitive to perspective
    # than one edge. Both halves belong to one event, never fit vs holdout.
    edges = []
    armed = False
    rising = None
    reached = False
    for a, b in zip(valid, valid[1:]):
        if times[b] - times[a] > 150 or a < split <= b:
            armed = False
            rising = None
            continue
        if values[a] < low + (high - low) * .25:
            armed = True
            rising = None
        if armed and values[a] < midpoint <= values[b]:
            rising = times[a] + (times[b]-times[a]) * (midpoint-values[a]) / (values[b]-values[a])
            reached = False
            armed = False
        if rising is not None:
            reached |= values[b] > low + .75 * (high - low)
            if reached and values[b] <= midpoint < values[a]:
                falling = times[a] + (times[b]-times[a]) * (midpoint-values[a]) / (values[b]-values[a])
                if 100 <= falling-rising <= 5000:
                    instant = (rising+falling) / 2
                    i = int(np.searchsorted(times, instant))
                    i -= int(instant-times[i-1] < times[i]-instant)
                    edges.append((i, 1))
                rising = None
    return edges


def _candidate(tracks, edges, split, label):
    from .analysis_time import time_grid

    series = []
    for track, rows in zip(tracks, edges):
        timed = [(i, sign, track.clock[i]["host_ns"] / 1e6)
                 for i, sign in rows if track.clock[i]]
        if len(timed) < 3 or any(b[2] - a[2] < 650 for a, b in zip(timed, timed[1:])):
            return None
        series.append(timed)
    fit, held = [], []
    for i, sign, host in series[0]:
        frames = [i + 1]
        for others in series[1:]:
            candidates = [j + 1 for j, direction, stamp in others
                          if sign == direction and abs(host-stamp) <= 300]
            if len(candidates) != 1:
                return None
            frames.append(candidates[0])
        if all(f <= cut for f, cut in zip(frames, split)):
            fit.append(frames)
        elif all(f > cut for f, cut in zip(frames, split)):
            held.append(frames)
    if len(fit) < 2 or not held:
        return None
    report = compare(tracks, fit, held, source=f"自动识别 · {label}")
    time_grid(tracks, report)
    report["time_evidence"] = dict(
        channels=[label], fit_count=len(fit), held_count=len(held),
        worst_held_ms=max(abs(c["offset_ms"]) for r in report["results"] for c in r["checks"]),
        max_disagreement_ms=0.0,
    )
    return report


def corroborate(tracks, reports):
    """Keep one fixed model and its original validation split.

    A gesture may affect multiple traces, so do not double-count a movement
    by pooling observations or pick a model by minimizing holdout residuals.
    """
    if not reports:
        return None
    primary = reports[0]
    details = primary["time_evidence"]
    shifts = [[0.] + [item["models"][0]["offset_ms"] for item in r["results"]] for r in reports]
    steps = [t.step for t in tracks]
    for i in range(1, len(tracks)):
        for j in range(i):
            estimates = [row[i]-row[j] for row in shifts]
            spread = max(estimates) - min(estimates)
            if spread > max(steps[i], steps[j]) + 1e-9:
                raise ValueError(f"{tracks[j].name} 与 {tracks[i].name} 的共同事件给出不同偏移，请逐路核对同一瞬间。")
            details["max_disagreement_ms"] = max(details["max_disagreement_ms"], spread)
    details["channels"] = [r["time_evidence"]["channels"][0] for r in reports]
    details["worst_held_ms"] = max(r["time_evidence"]["worst_held_ms"] for r in reports)
    details["checks"] = [
        dict(channel=r["time_evidence"]["channels"][0],
             frames=[dict(frames=e["frames"], role=e["role"]) for e in r["events"]],
             offsets_ms=[item["models"][0]["offset_ms"] for item in r["results"]])
        for r in reports
    ]
    return primary


def automatic_events(workspace, record, tracks, stopped=lambda: False, scan_light=True):
    """Use a fixed priority, never reselect on the smallest holdout error."""
    spans = windows(tracks)
    if len(spans) != 1 or any(len(list(t.runs())) != 1 for t in tracks):
        return None
    span = spans[0]
    cutoff = span["start_ns"] + (span["end_ns"] - span["start_ns"]) * .60
    split = [next((j for j, row in enumerate(t.clock) if row and row["host_ns"] >= cutoff), len(t.pts))
             for t in tracks]
    channels = _poses(workspace, record, tracks, stopped)
    reports = []
    for kind, series in channels.items():
        rows = [_crossings(t, values, limit) for t, values, limit in zip(tracks, series, split)]
        if all(sum(i < cut for i, _ in edges) >= 2 for edges, cut in zip(rows, split)):
            result = _candidate(tracks, rows, split, kind)
            if result:
                reports.append(result)
    if scan_light and all(t.source is not None for t in tracks):
        edges = [None] * len(tracks)
        # A common event needs every view. Start with the lightest recording.
        for i in sorted(range(len(tracks)), key=lambda j: tracks[j].stamp or (len(tracks[j].pts),)):
            edges[i] = _light_edges(tracks[i], split[i], stopped)
            if len(edges[i]) < 3:
                break
        else:
            result = _candidate(tracks, edges, split, "画面明暗变化")
            if result:
                reports.append(result)
    return corroborate(tracks, reports)


def recommend(workspace, record, tracks, stopped=lambda: False, *, check_light=False):
    """Return (sensor eligible, event suggestion, reason for manual review)."""
    from .analysis_time import time_grid
    sensor = all(t.evidence.get("timeSource") == "sensor_realtime" for t in tracks)
    issue = ""
    # A known conflict must not disappear when the user switches from
    # the review page to "Start analysis" in this process.
    key = tuple((t.evidence.get("files", {}).get("video.mp4"), t.evidence.get("raw_pts")) for t in tracks)
    if key and all(all(ids) for ids in key):
        with _CACHE_LOCK:
            if check_light:
                _REQUESTED[key] = True
                if len(_REQUESTED) > 32:
                    _REQUESTED.popitem(last=False)
            check_light = key in _REQUESTED
    if sensor:
        try:
            time_grid(tracks)
        except ValueError as exc:
            issue = str(exc)
            sensor = False
    _stop(stopped)
    try:
        # A verified sensor clock needs no video decode unless the operator
        # asks to check light markers. Mixed/receipt-only takes still scan.
        report = automatic_events(workspace, record, tracks, stopped, check_light or not sensor)
        if sensor and report:
            # Independent scene cues may veto a clock-only candidate. Compare
            # actual frame times, not receipt latency and not fitted PTS.
            steps = [t.step for t in tracks]
            for channel in report["time_evidence"]["checks"]:
                for event in channel["frames"]:
                    items = [t.clock[n-1] for t, n in zip(tracks, event["frames"])]
                    for i in range(1, len(tracks)):
                        for j in range(i):
                            gap = abs(items[i]["host_ns"] - items[j]["host_ns"])
                            bound = items[i]["uncertainty_ns"] + items[j]["uncertainty_ns"]
                            if gap > max(steps[i], steps[j])*1e6 + bound:
                                return False, None, f"{tracks[j].name} 与 {tracks[i].name} 设备时间与画面事件不一致，请手动核对。"
    except InterruptedError:
        raise
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError, IndexError, RuntimeError) as exc:
        return False, None, f"自动同步需要复核。{exc}"
    if sensor:
        if check_light:
            found = report and "画面明暗变化" in report["time_evidence"]["channels"]
            note = ("明暗标记与设备时间一致。" if found else "未找到足够的共同明暗标记，仍按设备时间配对。")
            return True, None, note
        return True, None, ""
    if report:
        return False, report, ""
    return False, None, issue or "未找到足够的共同事件，请手动选帧。"
