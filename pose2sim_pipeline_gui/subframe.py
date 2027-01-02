"""Estimate existing HALPE-26 observations at the first view's actual sample times.

The caller supplies a private, unpublished copy of a synchronized trial. Only
its associated layer is replaced. Neither the timeline nor the raw detections
are regenerated, so each estimate can be traced back to two original frames.
"""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import toml

from .analysis_time import MAP
from .lab_projects import videos
from .live_geometry import HALPE_26
from .paths import project_key, reject_link
from .trial_recordings import _digest

RECORD = "source/subframe.json"
METHOD = "linear_observation_v1"
_EPS_MS = 1.1e-5  # delta_ms is rounded to five decimals in the working timeline.
_STATES = {
    "O": "observed",
    "E": "estimated",
    "M": "no_observation",
    "X": "outside_image",
    "C": "low_confidence",
    "V": "no_source_frame",
    "R": "no_reference",
    "A": "ambiguous_identity",
    "G": "gap",
    "B": "no_bracket",
    "T": "over_20_ms",
    "U": "no_time_margin",
    "H": "within_time_margin",
    "N": "no_neighbor_point",
    "J": "excessive_motion",
}
_MISSING = "MXCV"
_BAD_MAP = "工作录像的时间映射不完整或与机位不符，请从原试次重新同步。"
_BAD_DATA = "关键点与同步工作录像不匹配，请核对识别和关联结果。"


class NoAdjustment(ValueError):
    """Automatic selection retained the unmodified trial."""


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _require(condition, message=_BAD_MAP):
    if not condition:
        raise ValueError(message)


def _regular(path):
    info = path.lstat()
    reject_link(path, info)
    _require(info.st_nlink == 1 and path.is_file(), "请检查工作文件是否缺失或链接到其他位置。")
    return path


def _check_root(root):
    for part in (root, *root.parents):
        reject_link(part)
    for name in ("source", "videos", "pose", "pose-associated"):
        reject_link(root / name)
    for name in (
        RECORD,
        "source/pose_editor.json",
        "source/pose_editor.pending",
        "source/pose_versions",
        "pose-sync",
    ):
        path = root / name
        reject_link(path)
        _require(not path.exists(), "请选择未校对、未再次同步的原始分析结果。")
    _require((root / MAP).is_file(), "请先完成设备时间或共同事件同步，再识别并关联关键点。")
    _require(
        all((root / p).is_dir() for p in ("pose", "pose-associated")),
        "缺少原始识别或关联关键点，请先完成单人分析。",
    )
    _require((root / "Config.toml").is_file(), "缺少本次分析的设置，无法核对关键点模型。")


def _event_margins(data, tracks):
    report = data["alignment"]
    cameras = report["cameras"]
    _require(
        len(report["windows"]) == 1
        and len(cameras) == len(tracks)
        and len(report["results"]) == len(tracks) - 1
    )
    for cam, track, indices in zip(cameras, tracks, data["indices"]):
        _require(
            all(cam.get(k) == v for k, v in track.items())
            and type(cam["frame_count"]) is int
            and max(indices) < cam["frame_count"]
            and _number(cam["step_ms"])
            and cam["step_ms"] > 0
        )
    events = report["events"]
    held = [event for event in events if event["role"] == "held"]
    fit = [event for event in events if event["role"] == "fit"]
    _require(fit and len(fit) + len(held) == len(events))
    previous = [0] * len(tracks)
    for event in events:
        indices, ms = event["frames"], event["ms"]
        _require(
            event["window"] == 0
            and len(indices) == len(ms) == len(tracks)
            and all(_number(t) for t in ms)
            and all(
                type(i) is int and start < i <= cam["frame_count"]
                for i, start, cam in zip(indices, previous, cameras)
            )
        )
        previous = indices
    offsets, margins = [0.0], [0.0]
    for k, result in enumerate(report["results"], 1):
        _require(len(result["models"]) == 1 and result["camera"] == cameras[k]["name"])
        shift = result["models"][0]["offset_ms"]
        expected = float(np.median([e["ms"][0] - e["ms"][k] for e in fit]))
        _require(_number(shift) and abs(shift - expected) <= _EPS_MS)
        offsets.append(shift)
        checks = result.get("checks", [])
        errors = []
        for event, check in zip(held, checks):
            error = check.get("offset_ms")
            if error is None:
                continue
            _require(
                check["window"] == 0
                and check["frames"] == [event["frames"][0], event["frames"][k]]
                and _number(error)
                and abs(error - (event["ms"][k] + shift - event["ms"][0])) <= _EPS_MS
            )
            errors.append(abs(error))
        margins.append(max(errors) if errors and len(errors) == len(held) == len(checks) else None)
    for event in events:
        times = [t + o for t, o in zip(event["ms"], offsets)]
        for k, t in enumerate(times):
            for j in range(k):
                _require(
                    abs(t - times[j]) <= max(cameras[k]["step_ms"], cameras[j]["step_ms"]) + 1e-9,
                    "同步事件的机位间时差超过一帧，请先核对同步结果。",
                )
    return margins


def _margins(data):
    tracks = data["tracks"]
    _require(len(tracks) == len(data["indices"]) == len(data["delta_ms"]) >= 2)
    for k, track in enumerate(tracks, 1):
        _require(
            type(track["camera"]) is int
            and track["camera"] == k
            and track["timeSource"] in ("sensor_realtime", "host_receive")
            and len(track["files"]["video.mp4"]) == 64
        )
    if data["method"] == "event_offset":
        return _event_margins(data, tracks)
    bound = data["worst_clock_bound_ms"]
    _require(
        all(t["timeSource"] == "sensor_realtime" for t in tracks)
        and _number(bound)
        and 0 <= bound <= 20
        and not data.get("alignment")
    )
    # The old worst_clock_bound_ms also includes the observed skew. It is
    # not a measurement of clock uncertainty and cannot select auto points.
    limits = data.get("clock_uncertainty_ms", [None] * len(tracks))
    _require(len(limits) == len(tracks) and all(u is None or _number(u) and 0 <= u <= 20 for u in limits))
    return [0.0] + [None if u is None or limits[0] is None else u + limits[0] for u in limits[1:]]


def _timeline(data):
    _require(
        data.get("method") in ("mapped_sensor", "event_offset"),
        "录像仅统一了帧率，请先按设备时间或共同事件同步。",
    )
    n, fps = data["frames"], data["fps"]
    _require(
        data["version"] == 1
        and type(n) is int
        and n >= 2
        and type(fps) is int
        and 1 <= fps <= 240
        and _number(data["start_ms"])
    )
    step = 1000 / fps
    margins = _margins(data)
    for indices, deltas in zip(data["indices"], data["delta_ms"]):
        _require(len(indices) == len(deltas) == n)
        previous, last = -1, -math.inf
        for row, (index, delta) in enumerate(zip(indices, deltas)):
            _require(type(index) is int and index >= -1)
            if index < 0:
                _require(delta is None)
                continue
            _require(_number(delta) and abs(delta) <= step / 2 + _EPS_MS and index > previous)
            time = data["start_ms"] + row * step + delta
            _require(math.isfinite(time) and time > last)
            previous, last = index, time
    deltas = np.asarray(data["delta_ms"], dtype=float)
    complete = np.isfinite(deltas).all(axis=0)
    _require(complete.mean() >= 0.75 and complete.sum() == data["complete"])
    spread = np.ptp(deltas[:, complete], axis=0)
    _require(
        abs(data["spread_max_ms"] - spread.max()) <= _EPS_MS
        and abs(data["spread_p95_ms"] - np.percentile(spread, 95)) <= _EPS_MS
    )
    if data["method"] == "mapped_sensor":
        for row in zip(*data["delta_ms"]):
            stamps = [x for x in row if x is not None]
            if stamps:
                _require(max(stamps) - min(stamps) <= data["worst_clock_bound_ms"] + _EPS_MS)
    return margins


def _header(root):
    _check_root(root)
    raw = _regular(root / MAP).read_bytes()
    data = json.loads(raw)
    margins = _timeline(data)
    names = [f"cam{k:02d}" for k in range(1, len(margins) + 1)]
    _require(set(data["working"]) == {f"{name}.mp4" for name in names} == {p.name for p in videos(root)})
    config = _regular(root / "Config.toml").read_bytes()
    cfg = toml.loads(config.decode("utf-8-sig"))
    project = cfg["project"]
    _require(
        project.get("multi_person") is False
        and cfg["pose"]["pose_model"].lower() in ("body_with_feet", "halpe_26"),
        "线性插值适用于单人分析，请选择带足部关键点的 HALPE_26 模型。",
    )
    _require(
        project.get("frame_rate", "auto") in ("auto", data["fps"])
        and project.get("frame_range", "auto") == "auto",
        "请使用完整帧范围和工作录像的帧率。",
    )
    threshold = cfg["triangulation"]["likelihood_threshold_triangulation"]
    _require(_number(threshold) and 0 <= threshold <= 1, "请先核对三维重建的关键点置信度阈值。")
    for folder in ("pose", "pose-associated"):
        entries = {p.name for p in (root / folder).iterdir() if p.is_dir()}
        _require(entries == {f"{name}_json" for name in names}, _BAD_DATA)
        for name in names:
            reject_link(root / folder / f"{name}_json")
    return (
        data,
        names,
        threshold,
        margins,
        hashlib.sha256(raw).hexdigest(),
        hashlib.sha256(config).hexdigest(),
    )


def _verify_videos(root, data, stopped):
    import av

    sizes = {}
    for name, digest in data["working"].items():
        _cancel(stopped)
        file = _regular(root / "videos" / name)
        _require(_digest(file) == digest, f"{name} 已改变，请从原试次重新同步。")
        with av.open(str(file)) as media:
            stream = media.streams.video[0]
            _require(
                stream.frames == data["frames"]
                and stream.average_rate == data["fps"]
                and stream.width
                and stream.height,
                _BAD_MAP,
            )
            sizes[file.stem] = stream.width, stream.height
    return sizes


def _check_files(root, names, n):
    _require(all(p.is_dir() for p in (root / "pose-associated").iterdir()), _BAD_DATA)
    for name in names:
        expected = {f"{name}_{row:06d}.json" for row in range(n)}
        for folder in ("pose", "pose-associated"):
            files = root / folder / f"{name}_json"
            _require({p.name for p in files.iterdir()} == expected, _BAD_DATA)


def _points(person):
    _require(isinstance(person, dict), _BAD_DATA)
    a = person.get("pose_keypoints_2d", [])
    if a == []:
        return np.zeros((26, 3))
    _require(isinstance(a, list) and len(a) == 78 and all(type(x) in (int, float) for x in a), _BAD_DATA)
    p = np.asarray(a, dtype=float).reshape(26, 3)
    _require((np.isfinite(p).all(axis=1) | np.isnan(p).all(axis=1)).all(), _BAD_DATA)
    return p


@dataclass
class _Observation:
    file: Path
    payload: bytes
    points: np.ndarray
    slot: int | None
    person: object
    ambiguous: bool
    index: int
    time: float | None
    status: np.ndarray


def _observation(file, raw, payload, index, time, size, threshold):
    try:
        people = json.loads(raw)["people"]
        selected = json.loads(payload)["people"]
    except (ValueError, KeyError, TypeError, RecursionError) as exc:
        raise ValueError(f"{file.name} 的关键点记录不完整，请核对识别和关联结果。") from exc
    _require(isinstance(people, list) and isinstance(selected, list) and len(selected) <= 1, _BAD_DATA)
    person = selected[0] if selected else {}
    p = _points(person)
    detections = [_points(other) for other in people]
    _require(
        index >= 0 or not any((q[:, 2] > 0).any() for q in detections),
        "无原片的工作帧出现了识别点，请核对时间映射。",
    )
    slot, ambiguous = None, True
    if (p[:, 2] > 0).any():
        _require(index >= 0, "无原片的工作帧出现了关联关键点，请核对时间映射。")
        matches = [j for j, q in enumerate(detections) if np.array_equal(p, q, equal_nan=True)]
        _require(len(matches) == 1, f"{file.name} 无法唯一对应同帧的原始识别点，请选择未校对的分析结果。")
        slot = matches[0]
        _require(person.get("person_id") == people[slot].get("person_id"), _BAD_DATA)
        ambiguous = any((q[:, 2] > 0).any() for j, q in enumerate(detections) if j != slot)
    state = np.full(26, "O")
    state[~((p[:, :2] >= 0) & (p[:, :2] < size)).all(axis=1)] = "X"
    state[p[:, 2] < threshold] = "C"
    state[~(p[:, 2] > 0)] = "M"
    if index < 0:
        state[:] = "V"
    return _Observation(file, payload, p, slot, person.get("person_id"), ambiguous, index, time, state)


def _cancel(stopped):
    if stopped():
        raise InterruptedError("已取消对齐，原结果已保留。")


def _rows(root, copy, data, sizes, names, threshold, hashes, stopped):
    for row in range(data["frames"]):
        _cancel(stopped)
        observations = []
        for k, name in enumerate(names):
            file = Path(f"{name}_json") / f"{name}_{row:06d}.json"
            payloads = []
            for layer in ("pose", "pose-associated"):
                path = layer / file
                raw = _regular(root / path).read_bytes()
                if copy:
                    _require(raw == _regular(copy / path).read_bytes(), "复制期间关键点发生变化，请重试。")
                hashes[layer].update(hashlib.sha256(raw).digest())
                payloads.append(raw)
            delta = data["delta_ms"][k][row]
            time = None if delta is None else data["start_ms"] + row * (1000 / data["fps"]) + delta
            observations.append(
                _observation(file, *payloads, data["indices"][k][row], time, sizes[name], threshold)
            )
        yield observations


def _continuity(current, neighbor):
    """Single-slot matching plus a conservative trunk displacement check."""
    if (
        current.ambiguous
        or neighbor.ambiguous
        or current.slot != neighbor.slot
        or current.person != neighbor.person
    ):
        return None
    overlap = (current.status == "O") & (neighbor.status == "O")
    trunk = [i for i in (5, 6, 11, 12) if overlap[i]]
    if len(trunk) < 3:
        return None
    a, b = current.points[:, :2], neighbor.points[:, :2]
    # Work in image coordinates, scaled by the smaller visible body extent.
    extent = min(np.linalg.norm(np.ptp(x[overlap], axis=0)) for x in (a, b))
    displacement = np.linalg.norm(a - b, axis=1)
    if extent <= 0 or np.max(displacement[trunk]) > 0.1 * extent:
        return None
    return displacement <= 0.2 * extent


def _adjust(ref, cur, previous, following, period, strategy, margin):
    state = cur.status.copy()
    trace = {"index": cur.index, "time_ms": cur.time, "slot": cur.slot}
    active = state == "O"

    def keep(reason):
        state[active] = reason
        return cur.payload, state, trace

    if ref is cur or not active.any():
        return keep("O")
    if ref.time is None:
        return keep("R")
    distance = ref.time - cur.time
    if abs(distance) <= _EPS_MS:
        return keep("O")
    if abs(distance) > 20 + _EPS_MS:
        return keep("T")
    if strategy == "auto":
        if margin is None:
            return keep("U")
        if abs(distance) <= margin + _EPS_MS:
            return keep("H")
    neighbor = previous if distance < 0 else following
    if neighbor is None:
        return keep("B")
    if neighbor.time is None:
        return keep("G")
    width = neighbor.time - cur.time
    if abs(width) > 1.5 * period + _EPS_MS:
        return keep("G")
    alpha = distance / width
    if not 0 < alpha < 1:
        return keep("B")
    if ref.ambiguous:
        return keep("A" if ref.slot is not None else "R")
    if neighbor.slot is None:
        return keep("N")
    stable = _continuity(cur, neighbor)
    if stable is None:
        return keep("A")
    state[active] = "E"
    state[active & ~stable] = "J"
    state[active & (neighbor.status != "O")] = "N"
    state[active & (ref.status != "O")] = "R"
    use = state == "E"
    if not use.any():
        return cur.payload, state, trace
    trace.update(
        neighbor_index=neighbor.index,
        neighbor_time_ms=neighbor.time,
        neighbor_slot=neighbor.slot,
        neighbor_weight=alpha,
    )
    payload = json.loads(cur.payload)
    values = payload["people"][0]["pose_keypoints_2d"]
    for j in np.flatnonzero(use):
        a, b = cur.points[j], neighbor.points[j]
        xy = (1 - alpha) * a[:2] + alpha * b[:2]
        values[3 * j : 3 * j + 3] = [*xy.tolist(), float(min(a[2], b[2]))]
    return json.dumps(payload, ensure_ascii=False).encode("utf-8"), state, trace


def eligibility(root: Path, *, verify=False) -> tuple[bool, str]:
    """Cheap structural check for the UI. Always fully verify before applying."""
    try:
        data, names, threshold, _, _, _ = _header(root)
        if verify:
            _check_files(root, names, data["frames"])
            sizes = _verify_videos(root, data, lambda: False)
            hashes = {layer: hashlib.sha256() for layer in ("pose", "pose-associated")}
            for _ in _rows(root, None, data, sizes, names, threshold, hashes, lambda: False):
                pass
        return True, f"参考机位 {names[0]}，共 {len(names)} 个机位，{data['frames']} 帧。"
    except ValueError as exc:
        return False, _BAD_DATA if isinstance(exc, (json.JSONDecodeError, toml.TomlDecodeError)) else str(exc)
    except (OSError, IndexError, KeyError, TypeError, AttributeError, OverflowError):
        return False, "分析资料不完整，请核对时间映射、关键点与工作录像。"


def _encode(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


_FRAME_TAG = b',"frames":\n'


def _write_record(path, meta, frames):
    body = _encode(frames)
    meta["frames_bytes"] = len(body)
    meta["frames_sha256"] = hashlib.sha256(body).hexdigest()
    with path.open("xb") as out:
        out.write(_encode(meta)[:-1] + _FRAME_TAG)
        out.write(body)
        out.write(b"}")


@lru_cache(maxsize=16)
def _frame_digest(file, offset, size, stamp):
    # The file identity and timestamp are part of the cache key. Do not
    # deserialize all points on each result redraw.
    digest = hashlib.sha256()
    with file.open("rb") as stream:
        stream.seek(offset)
        while size:
            chunk = stream.read(min(size, 1024 * 1024))
            if not chunk:
                raise ValueError("对齐记录不完整。")
            digest.update(chunk)
            size -= len(chunk)
    return digest.hexdigest()


def read_summary(root: Path) -> dict | None:
    """Read the bounded header of our JSON without decoding a trial's frame list."""
    file = root / RECORD
    reject_link(file.parent)
    reject_link(file)
    if not file.exists():
        return None
    message = "对齐记录不完整，请核对来源。"
    try:
        with file.open("rb") as stream:
            head = stream.readline(65536)
            if head.endswith(_FRAME_TAG):
                meta = json.loads(head[: -len(_FRAME_TAG)] + b"}")
                info = file.stat()
                size = meta["frames_bytes"]
                _require(type(size) is int and size > 0 and info.st_size == len(head) + size + 1, message)
                _require(
                    _frame_digest(file, len(head), size, (info.st_ino, info.st_mtime_ns))
                    == meta["frames_sha256"],
                    message,
                )
                stream.seek(-2, 2)
                _require(stream.read() == b"]}", message)
            else:
                # Accept reserialized standard JSON as well.
                stream.seek(0)
                meta = json.load(stream)
                frames = meta.pop("frames")
                _require(isinstance(frames, list) and len(frames) == meta["frame_count"], message)
                if "frames_sha256" in meta:
                    _require(hashlib.sha256(_encode(frames)).hexdigest() == meta["frames_sha256"], message)
        _require(
            meta["version"] == 1 and meta["method"] == METHOD and meta["strategy"] in ("auto", "linear"),
            message,
        )
        return meta
    except (OSError, ValueError, KeyError, AttributeError, TypeError, OverflowError) as exc:
        raise ValueError(message) from exc


def apply_subframe(
    source: Path,
    destination: Path,
    *,
    source_name=None,
    strategy="linear",
    log=lambda text: None,
    stopped=lambda: False,
) -> dict:
    """Replace the associated layer of the unpublished *copy*, never the source."""
    _require(strategy in ("linear", "auto"), "请选择自动选择或线性插值。")
    source, destination = Path(source).absolute(), Path(destination).absolute()
    a, b = source.resolve(), destination.resolve()
    _require(
        not a.is_relative_to(b) and not b.is_relative_to(a) and not a.samefile(b),
        "对齐结果需要独立副本，不能覆盖原试次。",
    )
    _cancel(stopped)
    source_name = project_key(source_name or source.name)
    log("正在核对同步工作录像、逐帧时间与关键点来源。")
    header = _header(source)
    data, names, threshold, margins, timeline_hash, config_hash = header
    for folder in (source, destination):
        if folder == destination:
            _require(_header(folder) == header, "副本的设置或时间映射已改变，请重新复制。")
        _check_files(folder, names, data["frames"])
        sizes = _verify_videos(folder, data, stopped)
    hashes = {key: hashlib.sha256() for key in ("pose", "pose-associated", "output")}
    rows = _rows(source, destination, data, sizes, names, threshold, hashes, stopped)
    counts, frames = Counter(), []
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        new, old = Path(tmp) / "new", Path(tmp) / "old"
        for name in names:
            (new / f"{name}_json").mkdir(parents=True)
        previous, current = [None] * len(names), next(rows)
        for row in range(data["frames"]):
            following = next(rows, [None] * len(names))
            views = []
            for k, obs in enumerate(current):
                payload, state, view = _adjust(
                    current[0], obs, previous[k], following[k], 1000 / data["fps"], strategy, margins[k]
                )
                view["points"] = "".join(state)
                counts.update(view["points"])
                views.append(view)
                (new / obs.file).write_bytes(payload)
                hashes["output"].update(hashlib.sha256(payload).digest())
            frames.append({"row": row, "target_ms": current[0].time, "views": views})
            previous, current = current, following
        _cancel(stopped)
        if not counts["E"]:
            if strategy == "auto":
                if counts["U"] and all(m is None for m in margins[1:]):
                    raise NoAdjustment("缺少可核对的机位时间误差，已保留原帧配对。")
                raise NoAdjustment("没有满足自动选择条件的关键点，已保留原帧配对。")
            raise ValueError("没有可在相邻实拍帧之间估计的关键点，已保留原结果。")
        missing = sum(counts[c] for c in _MISSING)
        observed = counts.total() - missing - counts["E"]
        summary = {
            "estimated": counts["E"],
            "observed": observed,
            "missing": missing,
            "fallback": observed - counts["O"],
            "reasons": {_STATES[c]: n for c, n in counts.items() if c not in "OE"},
        }
        meta = {
            "version": 1,
            "method": METHOD,
            "strategy": strategy,
            "source": source_name,
            "reference": names[0],
            "cameras": names,
            "timing_method": data["method"],
            "fps": data["fps"],
            "frame_count": len(frames),
            "summary": summary,
            "likelihood_threshold": threshold,
            "time_margin_ms": margins,
            "index_base": 0,
            "joints": list(HALPE_26),
            "states": _STATES,
            "working": data["working"],
            "timeline_sha256": timeline_hash,
            "config_sha256": config_hash,
            "pose_sha256": {k: h.hexdigest() for k, h in hashes.items()},
        }
        record = Path(tmp) / "subframe.json"
        _write_record(record, meta, frames)
        _require(_header(source) == header == _header(destination), "对齐期间原始资料有变化，请重新核对。")
        _cancel(stopped)
        target = destination / "pose-associated"
        target.rename(old)
        try:
            new.rename(target)
            record.rename(destination / RECORD)
        except BaseException:
            if target.exists():
                target.rename(new)
            old.rename(target)
            raise
    log(f"已估计 {summary['estimated']:,} 个关键点，保留 {observed:,} 个原始识别点。")
    return dict(meta, frames=frames)
