"""Conservative fixed-offset candidates from events in a single capture.

Host-receipt stamps constrain *which* repetition to compare. They are never
substituted for an exposure time. Fit and holdout use original frame PTS.
"""
from __future__ import annotations

from contextlib import ExitStack, closing
import json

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


def _light_edges(track, split, stopped):
    """Read original PTS for global changes or a stationary alternating display."""
    import av

    edges, panels = [], []
    previous = None
    count = 0
    with av.open(str(track.source)) as movie:
        stream = movie.streams.video[0]
        for frame in movie.decode(stream):
            _stop(stopped)
            if count >= len(track.pts) or frame.is_corrupt or frame.pts is None:
                return []
            ms = float((frame.pts - track.first_tick) * stream.time_base) * 1000
            if abs(ms - track.pts[count]) > .05:
                return []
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
    # Repeated nearby edges are often auto-exposure response or flicker.
    if len(track.pts) != count:
        return []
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
    from .analysis_time import _clock_axes, sample_grid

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
    axes, _ = _clock_axes(tracks, report)
    # Require agreement at the fitting events too. A median alone can hide
    # a wrong pairing or a dropped interval.
    for k, item in enumerate(report["results"], 1):
        shift = item["models"][0]["offset_ms"]
        limit = max(tracks[0].step, tracks[k].step)
        if any(abs(tracks[k].pts[f[k]-1] + shift - tracks[0].pts[f[0]-1]) > limit for f in fit):
            return None
    sample_grid(axes, min(round(1000*(len(t.pts)-1)/t.pts[-1]) for t in tracks))
    return report


def automatic_events(workspace, record, tracks, stopped=lambda: False):
    """Use a fixed priority, never reselect on the smallest holdout error."""
    spans = windows(tracks)
    if len(spans) != 1 or any(len(list(t.runs())) != 1 for t in tracks):
        return None
    span = spans[0]
    cutoff = span["start_ns"] + (span["end_ns"] - span["start_ns"]) * .60
    split = [next((j for j, row in enumerate(t.clock) if row and row["host_ns"] >= cutoff), len(t.pts))
             for t in tracks]
    channels = _poses(workspace, record, tracks, stopped)
    for kind, series in channels.items():
        rows = [_crossings(t, values, limit) for t, values, limit in zip(tracks, series, split)]
        if all(sum(i < cut for i, _ in edges) >= 2 for edges, cut in zip(rows, split)):
            return _candidate(tracks, rows, split, kind)
    edges = [_light_edges(track, cut, stopped) for track, cut in zip(tracks, split)]
    return _candidate(tracks, edges, split, "画面明暗变化")
