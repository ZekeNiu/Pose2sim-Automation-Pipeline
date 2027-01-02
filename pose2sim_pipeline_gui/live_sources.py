"""Readers for Pose2Sim TRCs, timestamped recordings and independent live cameras."""
from __future__ import annotations

from collections import deque
from contextlib import ExitStack, closing
import csv
from dataclasses import dataclass
import hashlib
from itertools import islice
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from datetime import datetime

import numpy as np

from .live_geometry import Points3D
from .video_provenance import CANCELLED, MISMATCH, STALE, UNKNOWN, video_issue


@dataclass
class Sample:
    index: int
    time_s: float
    image: np.ndarray


@dataclass
class Batch:
    index: int
    time_s: float
    frames: dict[str, Sample]
    fps: float
    skew_ms: float | None = None
    reason: str = ""
    trajectory: Points3D | None = None


def read_trc(path: Path):
    """Read TRC incrementally. Keep original timestamps, marker order and empty fields."""
    # Pose2Sim on Windows can emit the filename on line 1 in the system
    # codepage. Ignore that one descriptive line, keep strict data decoding.
    import io
    with Path(path).open("rb") as raw:
        raw.readline()
        stream = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        reader = csv.reader(stream, delimiter="\t")
        header = dict(zip(next(reader, []), next(reader, [])))
        scale = {"m": 1., "cm": .01, "mm": .001}.get(header.get("Units", "").strip().lower())
        if scale is None:
            raise ValueError("TRC 长度单位缺失或不支持，仅支持 m、cm 或 mm。")
        fps = float(header.get("DataRate", "0"))
        markers = [cell.strip() for cell in next(reader, [])[2:] if cell.strip()]
        if (not math.isfinite(fps) or fps <= 0 or not markers or len(set(markers)) != len(markers)
                or int(header.get("NumMarkers", "0")) != len(markers)):
            raise ValueError("TRC 帧率、标记点数量或名称无效。")
        next(reader, None)
        last_time, last_index = -math.inf, -math.inf
        for row in reader:
            if not any(item.strip() for item in row):
                continue
            if len(row) < 2:
                raise ValueError(f"TRC 第 {reader.line_num} 行缺少时间。")
            index, t = int(row[0]), float(row[1])
            if not math.isfinite(t) or t <= last_time or index <= last_index:
                raise ValueError(f"TRC 第 {reader.line_num} 行的帧号和时间须严格递增。")
            last_time, last_index = t, index
            points = {}
            for i, marker in enumerate(markers):
                fields = row[2 + i * 3:5 + i * 3]
                if len(fields) == 3 and all(item.strip() for item in fields):
                    xyz = tuple(float(item) * scale for item in fields)
                    if all(map(math.isfinite, xyz)):
                        points[marker] = xyz
            yield Batch(index, t, {}, fps, trajectory=points)
        if last_index == -math.inf:
            raise ValueError("TRC 不包含数据帧。")


def _identities(path):
    people = json.loads(path.read_text(encoding="utf-8-sig"))["people"]
    for person in people:
        raw = np.asarray(person.get("pose_keypoints_2d", ()), dtype=float)
        if raw.size >= 3 and np.any(raw[2::3] > 0):
            yield hashlib.sha256(raw.tobytes()).digest()


def _pose_files(folder: Path):
    paths = {}
    for path in folder.glob("*.json"):
        match = re.search(r"(\d+)(?:_keypoints)?$", path.stem)
        if not match or int(match[1]) in paths:
            raise ValueError("姿态数据的帧号不明确。")
        paths[int(match[1])] = path
    return paths


def recorded_video_issue(video: Path, files, stop=None, *, recover=False):
    """Apply the same per-camera evidence when reusing a 2D layer outside playback."""
    raw = _pose_files(video.parent.parent / "pose" / (video.stem + "_json"))
    timestamp = video.stat().st_mtime_ns
    newer = any(p.stat().st_mtime_ns < timestamp for group in (raw.values(), files) for p in group)
    return video_issue(video, raw, newer, stop, recover=recover)


@dataclass(frozen=True)
class _FrameMapping:
    offset: int
    verified: frozenset[int]


@dataclass(frozen=True)
class FrameCheck:
    reason: str
    detail: str
    mapping: _FrameMapping | None = None


_STALE_VIDEO = FrameCheck(
    STALE,
    "录像修改时间较晚，缺少可核对的分析录像记录或原始检测视频。请找回识别时使用的录像，或在副本中重新分析。",
)
_VIDEO_ISSUES = {
    STALE: _STALE_VIDEO,
    MISMATCH: FrameCheck(MISMATCH, "录像与分析时保存的内容校验记录不一致。请恢复对应机位录像，或在副本中重新分析。"),
    UNKNOWN: FrameCheck(UNKNOWN, "现有资料无法确认录像与原始检测逐帧对应。请核对原片和检测视频，或在副本中重新分析。"),
    CANCELLED: FrameCheck(CANCELLED, ""),
}
_SYNC_CONFLICT = FrameCheck(
    "同步与匹配冲突",
    "同一帧号下，人物匹配结果中的关键点与同步记录不一致。旧三维结果可能混用了不同时间的画面。请在副本中核对同步并重新分析。",
)
_READ_ERROR = FrameCheck(
    "帧记录异常",
    "帧号重复、文件缺失或关键点记录无法读取。请检查本次分析的二维结果是否完整。",
)
_MISSING_RAW = FrameCheck("缺原始检测", "缺少这台相机的原始二维关键点。请找回原始分析文件或在副本中重新识别。")


def _sample_frames(folder, limit=6):
    if not folder.is_dir():
        return []
    # Path.glob may enumerate the entire directory. A report should not
    # block the GUI waiting for every frame of a long trial.
    with os.scandir(folder) as entries:
        return list(islice((Path(p.path) for p in entries if p.name.lower().endswith(".json")), limit))


def _sample_issues(video, associated):
    trial, folder = video.parent.parent, video.stem + "_json"
    raw = _sample_frames(trial / "pose" / folder)
    if not raw:
        return [_MISSING_RAW]
    issues = []
    aligned = _sample_frames(trial / ("pose-associated" if associated else "pose-sync") / folder)
    newer = min(p.stat().st_mtime_ns for p in raw + aligned) < video.stat().st_mtime_ns
    source = video_issue(video, dict(enumerate(raw)), newer, sample=True)
    if source:
        issues.append(_VIDEO_ISSUES[source])
    if associated:
        for p in aligned:
            synced = trial / "pose-sync" / folder / p.name
            if synced.is_file() and set(_identities(p)).difference(_identities(synced)):
                issues.append(_SYNC_CONFLICT)
                break
    return issues


def pairing_warnings(trial: Path) -> dict[str, str]:
    """Report only observed problems. A clean bounded sample cannot verify a trial."""
    from .lab_projects import videos

    trial = Path(trial)
    files = videos(trial)
    associated = all((trial / "pose-associated" / (p.stem + "_json")).is_dir() for p in files)
    warnings = {}
    for video in files:
        try:
            issues = _sample_issues(video, associated)
        except (AttributeError, KeyError, TypeError, ValueError, OSError):
            issues = [_READ_ERROR]
        if issues:
            warnings[video.stem] = "、".join(issue.reason for issue in issues)
    return warnings


def _pose_folders(trial):
    return [
        p.name for p in (trial / "pose").iterdir()
        if p.is_dir() and "json" in p.name and "backup" not in p.name
    ]


def _frame_limits(frame_range, frames):
    if isinstance(frame_range, (list, tuple)) and len(frame_range) == 2:
        return frame_range
    return 0, min(map(len, frames.values()))


def check_sync_gaps(trial: Path, *, frame_range="auto"):
    """Catch provable cross-camera raw fallback before Pose2Sim writes any associations."""
    synced = trial / "pose-sync"
    if not synced.is_dir():
        return
    names = _pose_folders(trial)
    if len(names) < 2 or not all((synced / name).is_dir() for name in names):
        return

    # Match Pose2Sim.common.sort_stringlist_by_last_number, including ties.
    def camera_order(name):
        numbers = re.findall(r"\d+", name)
        return (False, int(numbers[-1])) if numbers else (True, name)

    first = min(names, key=camera_order)
    frames = {name: _pose_files(synced / name) for name in names}
    reference = frames[first]
    if not reference:
        return
    start, end = _frame_limits(frame_range, frames)
    # Normal offsets shorten the common interval at either end.
    for number in range(max(start, min(reference)), min(end, max(reference))):
        if number in reference:
            continue
        for name, files in frames.items():
            if number not in files:
                continue
            raw = trial / "pose" / name / files[number].name
            if not raw.is_file():
                continue
            original, aligned = set(_identities(raw)), set(_identities(files[number]))
            if original and aligned and original.isdisjoint(aligned):
                raise ValueError(
                    f"{trial.name} 的 {first.removesuffix('_json')} 第 {number} 帧缺少同步记录，"
                    f"人物匹配会回退到 {name.removesuffix('_json')} 的未同步画面。"
                    "已停止人物匹配。请找回完整的同步记录或重新同步。"
                )


def validate_association(trial: Path, *, sync_required=False, frame_range="auto"):
    """Check a newly generated association before triangulation consumes it.

    Pose2Sim 0.10.51 can fall back to raw frames in *all* cameras if the
    first camera lacks a file. The selected people must be a subset of
    the same numbered synchronized frame, regardless of their slot order.
    """
    trial = Path(trial)
    synced = trial / "pose-sync"
    if not sync_required and not synced.is_dir():
        return
    folders = _pose_folders(trial)
    if not folders:
        return
    selected = {name: _pose_files(trial / "pose-associated" / name) for name in folders}
    if not all(selected.values()):
        return  # No complete association layer for Pose2Sim to consume.
    start, end = _frame_limits(frame_range, selected)
    for name, frames in selected.items():
        reference = _pose_files(synced / name)
        if not reference and not sync_required:
            continue
        camera = name.removesuffix("_json")
        for number, path in sorted(frames.items()):
            if not start <= number < end:
                continue
            people = set(_identities(path))
            if not people:
                continue
            if number not in reference:
                reason = "缺少对应的同步帧"
            elif people.difference(_identities(reference[number])):
                reason = "人物匹配结果与同帧同步记录不一致"
            else:
                continue
            raise ValueError(
                f"{trial.name} 的 {camera} 第 {number} 帧{reason}。已停止三角化。"
                "请检查各机位同步记录是否完整，尤其是第一台相机，再重新同步和匹配人物。"
            )


def check_frame_mapping(video: Path, trc: Path | None, stop: threading.Event) -> FrameCheck:
    """Match exact keypoint identities, including one selected person in a crowded raw frame."""
    trial = video.parent.parent
    if video.parent.name != "videos" or (trc and trc.parent != trial / "pose-3d"):
        return FrameCheck("来源不一致", "请使用同一试次下的轨迹和录像。")
    folder = video.stem + "_json"
    raw = _pose_files(trial / "pose" / folder)
    if not raw:
        return _MISSING_RAW
    # Pose2Sim triangulation selects a layer for the entire trial, never a mix of
    # associated and synchronized cameras. Re-inference needs the sync stage.
    layer = trial / "pose-sync"
    sync = {}
    if trc:
        folders = _pose_folders(trial)
        associated = trial / "pose-associated"
        if folders and all((associated / name).is_dir() for name in folders):
            sync = _pose_files(layer / folder)
            layer = associated
        elif any(not (layer / name).is_dir() for name in folders):
            return FrameCheck("机位记录不全", "缺少完整的机位同步或人物匹配记录。请核对各机位的分析文件。")
    aligned = _pose_files(layer / folder)
    if not aligned:
        return FrameCheck("缺匹配记录", "没有可核对的同步或人物匹配记录。请找回配套的二维数据。")
    aligned_times = [p.stat().st_mtime_ns for p in aligned.values()]
    newer = min(min(p.stat().st_mtime_ns for p in raw.values()), min(aligned_times)) < video.stat().st_mtime_ns
    if trc and max(aligned_times) > trc.stat().st_mtime_ns:
        return FrameCheck("轨迹早于匹配", "二维记录比当前三维轨迹更新。请核对校对版本，并重新生成三维轨迹。")
    by_identity = {}
    for index, file in raw.items():
        if stop.is_set():
            return FrameCheck("核对取消", "")
        for key in _identities(file):
            by_identity[key] = index if key not in by_identity else None
    matches, offsets = set(), set()
    for index, file in aligned.items():
        if stop.is_set():
            return FrameCheck("核对取消", "")
        people = set(_identities(file))
        # Association normally selects a subset of the people in the
        # synchronized frame. Legacy runs can silently use the raw file.
        if people and sync:
            if index not in sync:
                return FrameCheck("缺同步帧", f"人物匹配第 {index} 帧没有对应的同步记录。请核对本次分析文件。")
            if people.difference(_identities(sync[index])):
                return FrameCheck(_SYNC_CONFLICT.reason, f"第 {index} 帧。{_SYNC_CONFLICT.detail}")
        for key in people:
            if key not in by_identity:
                # Two matching frames cannot establish a timeline when a third
                # frame contains a different detection from an unrelated file.
                return FrameCheck("检测不一致", "匹配记录无法追溯到原始检测。请核对原始检测、同步和人物匹配是否来自同一次分析。")
            original = by_identity.get(key)
            if original is not None:
                matches.add(index)
                offsets.add(original - index)
                if len(offsets) > 1:
                    return FrameCheck("帧偏移冲突", "不同帧指向不同的时间偏移。请核对录像是否剪辑过，并在副本中重新同步。")
    if len(matches) >= 2 and len(offsets) == 1:
        issue = video_issue(video, raw, newer, stop)
        if issue:
            return _VIDEO_ISSUES[issue]
        return FrameCheck("", "", _FrameMapping(offsets.pop(), frozenset(matches)))
    return FrameCheck("对应帧不足", "至少需要两个可唯一对应的检测帧。请检查关键点是否缺失或重复。")


def _matched_offset(video: Path, trc: Path | None, stop: threading.Event) -> _FrameMapping | None:
    return check_frame_mapping(video, trc, stop).mapping


def _automatic_offsets(options, sources, stop, log):
    if (not sources or (options.synchronized and options.mode == "video")
            or not options.use_pose_sync or options.offsets_s):
        return {}
    trc = Path(options.trc_path).resolve() if options.mode == "trc" else None
    if not trc and len(sources) < 2:
        return {}
    if len({path.parent for path in sources.values()}) != 1:
        return {}
    offsets = {}
    log("正在核对同步姿态与原始视频的帧号映射…")
    for camera, path in sources.items():
        try:
            offset = _matched_offset(path, trc, stop)
        except (AttributeError, KeyError, TypeError, ValueError, OSError):
            offset = None
        if offset is not None:
            offsets[camera] = offset
            log(f"{camera} 的原始视频帧号 = 分析帧号 {offset.offset:+d}。")
        else:
            log(f"{camera} 缺少可靠的原始帧号映射。")
    return offsets


class VideoReader:
    """Monotone cursor for exact frame matching or nearest presentation timestamps."""

    def __init__(self, path):
        import cv2

        self.cap = cv2.VideoCapture(str(path))
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        if not self.cap.isOpened() or not math.isfinite(self.fps) or self.fps <= 0:
            self.close()
            raise ValueError(f"无法读取视频或获取帧率：{path.name}")
        self.previous = self.current = None
        self.index = -1

    def close(self):
        self.cap.release()

    def advance(self):
        import cv2

        self.previous = self.current
        ok, image = self.cap.read()
        if not ok:
            self.current = None
            return None
        self.index += 1
        pts = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not math.isfinite(pts) or (self.previous is not None and pts <= self.previous.time_s):
            raise ValueError("视频时间戳无效或不递增，请先检查并规范视频。")
        self.current = Sample(self.index, pts, image)
        return self.current

    def nearest(self, target, *, by_index=False):
        if self.index < 0:
            self.advance()
        if by_index:
            while self.current and self.current.index < target:
                self.advance()
            return self.current if self.current and self.current.index == target else None
        while self.current and self.current.time_s < target:
            self.advance()
        candidates = [s for s in (self.current, self.previous) if s is not None]
        if not candidates:
            return None
        best = min(candidates, key=lambda s: abs(s.time_s - target))
        if self.current is None and target - best.time_s > .5 / self.fps:
            return None
        return best


def replay_batches(options, ids, stop, log):
    paths = {name: Path(path).resolve() for name, path in zip(ids, options.sources)}
    mapped = _automatic_offsets(options, paths, stop, log)
    offsets = dict(zip(ids, options.offsets_s or (0.,) * len(ids)))
    if stop.is_set():
        return
    with ExitStack() as stack:
        if options.mode == "trc":
            manual = options.synchronized and bool(options.offsets_s)
            readers = {}
            for name, path in paths.items():
                if manual or name in mapped:
                    try:
                        readers[name] = stack.enter_context(closing(VideoReader(path)))
                    except ValueError as exc:
                        log(str(exc))
            if paths and not readers:
                log("未确认轨迹与原始视频的时间对应关系，仅回放 TRC。")
            batches = stack.enter_context(closing(read_trc(options.trc_path)))
            for batch in batches:
                if stop.is_set():
                    return
                failed = []
                for name, reader in readers.items():
                    try:
                        if manual:
                            target = batch.time_s + offsets[name]
                            frame = reader.nearest(target)
                            if frame and abs(frame.time_s - target) * 1000 > options.max_skew_ms:
                                frame = None
                        else:
                            mapping = mapped[name]
                            if (batch.index not in mapping.verified
                                    or abs(batch.time_s * batch.fps - batch.index) > .1):
                                continue
                            frame = reader.nearest(batch.index + mapping.offset, by_index=True)
                        if frame:
                            batch.frames[name] = frame
                    except ValueError as exc:
                        failed.append(name)
                        log(f"{name} 已暂停画面关联。{exc}")
                for name in failed:
                    del readers[name]
                yield batch
            return

        readers = {name: stack.enter_context(closing(VideoReader(path))) for name, path in paths.items()}
        reference = ids[0]
        first = readers[reference]
        auto = len(ids) > 1 and len(mapped) == len(ids)
        if auto:
            offsets = {name: mapping.offset / readers[name].fps for name, mapping in mapped.items()}
        last_indices = {}
        while not stop.is_set():
            frame = first.advance()
            if frame is None:
                break
            common = frame.time_s - offsets[reference]
            if common < -0.5 / first.fps or any(common + offset < -0.5 / readers[name].fps for name, offset in offsets.items()):
                continue
            frames = {reference: frame}
            for name in ids[1:]:
                if auto:
                    target = frame.index - mapped[reference].offset + mapped[name].offset
                    sample = readers[name].nearest(target, by_index=True)
                else:
                    sample = readers[name].nearest(common + offsets[name])
                if sample is not None:
                    frames[name] = sample
            reason = ""
            skew = None
            if not (options.synchronized or auto):
                reason = "尚未确认机位同步"
            elif len(frames) != len(ids):
                reason = "部分机位没有对应视频帧"
            elif any(last_indices.get(k) == f.index for k, f in frames.items()):
                reason = "部分机位缺少新帧"
            elif len(ids) > 1:
                times = [s.time_s - offsets[name] for name, s in frames.items()]
                skew = (max(times) - min(times)) * 1000
            last_indices = {k: f.index for k, f in frames.items()}
            yield Batch(frame.index, common, frames, first.fps, skew, reason)


def _open_camera(source, fps, size, *, software_msmf=False):
    import cv2

    if str(source).isdigit():
        if software_msmf and cv2.CAP_MSMF <= int(source) < cv2.CAP_MSMF + 100:
            # Keep the same backend and index, bypass the failed graphics device.
            capture = cv2.VideoCapture(
                int(source) - cv2.CAP_MSMF, cv2.CAP_MSMF,
                [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_NONE],
            )
        else:
            capture = cv2.VideoCapture(int(source))
        if size:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        capture.set(cv2.CAP_PROP_FPS, fps)
        return capture
    return cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, [
        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2000,
    ])


class _Recorder:
    """Store every successful capture, including frames skipped by inference."""

    def __init__(self, folder, camera, fps):
        self.video = folder / f"{camera}.mp4"
        self.fps = fps
        self.writer = None
        self.csv_file = self.video.with_suffix(".csv").open("x", newline="", encoding="utf-8")
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(["source_index", "host_time_s", "nominal_fps"])

    def write(self, frame):
        import cv2

        size = frame.image.shape[1::-1]
        if self.writer is None:
            self.size = size
            self.writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, size)
            if not self.writer.isOpened():
                raise OSError("录像编码器不可用")
        if size != self.size:
            raise ValueError("录制期间分辨率发生变化")
        self.writer.write(frame.image)
        self.csv.writerow((frame.index, f"{frame.time_s:.9f}", self.fps))
        if frame.index % 30 == 0:
            self.csv_file.flush()

    def close(self):
        try:
            if self.writer is not None:
                self.writer.release()
        finally:
            self.csv_file.close()


def camera_batches(options, ids, stop, log, sizes):
    """Read each source independently and keep a bounded queue for time pairing."""
    import cv2

    folder = None
    if options.record_dir is not None:
        folder = Path(options.record_dir) / datetime.now().strftime("capture_%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True, exist_ok=False)
        log(f"原始机位录像与主机接收时间保存在 {folder}")
    epoch = time.perf_counter()
    shutdown = threading.Event()
    condition = threading.Condition()
    queues = {name: deque(maxlen=5) for name in ids}
    failures = {}
    rates = {}
    offsets = dict(zip(ids, options.offsets_s or (0.,) * len(ids)))

    def read_camera(name, source):
        try:
            with ExitStack() as stack:
                capture = _open_camera(source, options.fps, sizes.get(name))
                stack.callback(capture.release)
                if not capture.isOpened():
                    raise OSError("无法打开相机")
                fps = capture.get(cv2.CAP_PROP_FPS)
                rates[name] = fps if 0 < fps < 1000 else options.fps
                writer = stack.enter_context(closing(_Recorder(folder, name, rates[name]))) if folder else None
                index = 0
                while not shutdown.is_set() and not stop.is_set():
                    ok, image = capture.read()
                    timestamp = time.perf_counter() - epoch
                    if shutdown.is_set() or stop.is_set():
                        break
                    if not ok or image is None:
                        raise OSError("相机中断")
                    sample = Sample(index, timestamp, image)
                    if writer:
                        writer.write(sample)
                    with condition:
                        queues[name].append(sample)
                        condition.notify()
                    index += 1
        except Exception as exc:
            # RTSP URLs may contain passwords. Never echo external exception details.
            with condition:
                failures[name] = f"{name} 采集或录制中断（{type(exc).__name__}）"
                queues[name].clear()
                condition.notify()

    threads = [threading.Thread(target=read_camera, args=(name, source), name=f"live-{name}", daemon=True)
               for name, source in zip(ids, options.sources)]
    for thread in threads:
        thread.start()
    try:
        index, previous, reported = 0, -math.inf, set()
        last_sample_time = 0.
        while not stop.is_set():
            with condition:
                condition.wait_for(lambda: stop.is_set() or all(queues[k] or k in failures for k in ids), timeout=.2)
                if stop.is_set():
                    return
                if len(failures) == len(ids):
                    raise RuntimeError("。".join(failures.values()))
                for name in failures.keys() - reported:
                    log(failures[name])
                    reported.add(name)
                now = time.perf_counter() - epoch
                for queue in queues.values():
                    while queue and now - queue[0].time_s > .5:
                        queue.popleft()
                available = [k for k in ids if queues[k]]
                if not available:
                    if now - last_sample_time > 6.:
                        raise TimeoutError("相机长时间没有返回新画面，请检查设备和网络。")
                    continue
                last_sample_time = now
                # Align to the slowest channel's latest frame. Never reuse consumed frames.
                target = min(queues[k][-1].time_s - offsets[k] for k in available)
                frames = {}
                for name in available:
                    sample = min(queues[name], key=lambda s: abs(s.time_s - offsets[name] - target))
                    frames[name] = sample
                    while queues[name] and queues[name][0].index <= sample.index:
                        queues[name].popleft()
            times = [sample.time_s - offsets[k] for k, sample in frames.items()]
            current = times[0]
            if current <= previous:
                continue
            previous = current
            reason = ""
            if len(frames) < len(ids):
                reason = "部分机位未就绪或已中断"
            elif not options.synchronized:
                reason = "尚未确认机位同步"
            skew = (max(times) - min(times)) * 1000 if len(frames) > 1 else None
            yield Batch(index, current, frames, rates[available[0]], skew, reason)
            index += 1
    finally:
        shutdown.set()
        deadline = time.perf_counter() + 4.5
        for thread in threads:
            thread.join(max(0., deadline - time.perf_counter()))
            if thread.is_alive():
                log(f"{thread.name} 仍在等待驱动释放设备。")
