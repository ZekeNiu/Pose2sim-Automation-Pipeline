"""Read saved ForcePose samples and verify their relationship to a trial.

All disk and provenance checks belong on a worker. Reading never starts inference.
Independent results retain their own clock, including samples outside replay.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import threading

import numpy as np

from . import forcepose_bridge as bridge
from .forcepose_data import ForcePoseSettings, TARGET_FPS, WINDOW, file_hash
from .live_sources import _pose_folders, check_frame_mapping, read_trc
from .mot import read_mot


CHANNELS = ("Fx1", "Fy1", "Fz1", "Fx2", "Fy2", "Fz2")
_RELOCATION = ".motionlab-relocation.json"
_HEADER = ["time_seconds", "segment", "source_frame",
           *(f"{ch}_{unit}" for ch in CHANNELS for unit in ("N_per_kg", "N")), "uses_edge_padding"]
_INVALID = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError, RuntimeError, csv.Error)
_EPS = 1e-8  # Numerical precision of motion timestamps printed in seconds.


def force_payload(camera, mass, times, newtons, per_kg, segments, frames, edge, starts, intervals):
    """Both reports sum signed components at the same sample before locating peaks."""
    n, kg = np.asarray(newtons, float), np.asarray(per_kg, float)
    total_n, total_kg = n[:, :3] + n[:, 3:], kg[:, :3] + kg[:, 3:]
    return dict(camera=camera, mass_kg=mass, times=times.tolist(),
                newtons=n.tolist(), per_kg=kg.tolist(), peaks=n.argmax(axis=0).tolist(),
                totals=total_n.tolist(), totals_per_kg=total_kg.tolist(), total_peaks=total_n.argmax(axis=0).tolist(),
                segments=segments.tolist(), source_frames=np.where(np.isfinite(frames), frames, None).tolist(),
                edge=edge.tolist(), starts=starts, intervals=intervals)


def force_summary(data):
    """Vertical peaks and signed horizontal maxima, with both units at each event."""
    for axis in (1, 0, 2):
        for side, label in ((1, "左侧估算"), (2, "右侧估算"), (0, "总力")):
            column = axis + (3 if side == 2 else 0)
            i = data["peaks" if side else "total_peaks"][column]
            yield {"机位": data["camera"], "体重 (kg)": data["mass_kg"], "估算项目": label,
                   "方向": ("内外侧 X", "垂直 Y", "前后 Z")[axis],
                   "最大值 (N)": data["newtons" if side else "totals"][i][column],
                   "最大值 (N/kg)": data["per_kg" if side else "totals_per_kg"][i][column],
                   "最大值时刻 (s)": data["times"][i], "源帧位置": data["source_frames"][i],
                   "受力片段": data["segments"][i], "窗口含补帧": "是" if data["edge"][i] else "否",
                   "样本数": len(data["times"]),
                   "分量": CHANNELS[column] if side else f"{CHANNELS[axis]} + {CHANNELS[axis + 3]}"}


def total_columns(data):
    for key, unit in (("totals", "N"), ("totals_per_kg", "N/kg")):
        for name, values in zip(("内外侧 X", "垂直 Y", "前后 Z"), np.asarray(data[key]).T):
            yield f"{name} 总力 ({unit})", values


@dataclass(frozen=True)
class ForceSeries:
    result: bridge.ForcePoseResult
    settings: ForcePoseSettings
    times: np.ndarray
    newtons: np.ndarray
    per_kg: np.ndarray
    segments: np.ndarray
    edge: np.ndarray
    source_frames: np.ndarray
    current: bool = False
    intervals: tuple[tuple[float, float], ...] = ()

    @property
    def linked(self) -> bool:
        return self.current and bool(self.intervals)

    def values(self, unit="N"):
        if unit == "N/kg":
            return self.per_kg
        if unit == "N":
            return self.newtons
        raise ValueError("受力单位应为 N 或 N/kg。")

    def _bounds(self, start, end):
        return (int(self.times.searchsorted(start - _EPS)),
                int(self.times.searchsorted(end + _EPS, side="right")))

    @property
    def linked_slices(self):
        """Original sample bounds (past-the-end exclusive) for each verified span."""
        return tuple(self._bounds(a, b) for a, b in self.intervals) if self.linked else ()

    def _interval_at(self, stamp):
        if not self.linked:
            return None
        return next(((a, b) for a, b in self.intervals if a - _EPS <= stamp <= b + _EPS), None)

    def motion_index(self, times, stamp) -> int | None:
        """Nearest observed motion frame inside the selected force sample's own overlap."""
        interval = self._interval_at(stamp)
        if interval is None:
            return None
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            return None
        a, b = interval
        lo = int(times.searchsorted(a - _EPS))
        hi = int(times.searchsorted(b + _EPS, side="right"))
        if lo >= hi:
            return None
        i = min(hi - 1, max(lo, int(times.searchsorted(stamp))))
        return i - 1 if i > lo and stamp - times[i - 1] <= times[i] - stamp else i

    def index_at(self, t, *, linked=False):
        """Nearest original sample within the same continuous segment, never extrapolate."""
        if not math.isfinite(t):
            return None
        lo, hi = 0, len(self.times)
        if linked:
            interval = self._interval_at(t)
            if interval is None:
                return None
            lo, hi = self._bounds(*interval)
        if lo == hi or t < self.times[0] - _EPS or t > self.times[-1] + _EPS:
            return None
        i = min(max(lo, int(self.times.searchsorted(t))), hi - 1)
        if i == lo or abs(t - self.times[i]) <= _EPS:
            return i
        if abs(t - self.times[i - 1]) <= _EPS:
            return i - 1
        if self.segments[i - 1] != self.segments[i]:
            return None
        return i - 1 if t - self.times[i - 1] <= self.times[i] - t else i

    def peak(self, channel=1, *, linked=False):
        """Index of the largest signed component in the requested sample set."""
        column = self.newtons[:, channel]
        if not linked:
            return int(column.argmax())
        if not self.linked:
            return None
        candidates = (lo + int(column[lo:hi].argmax()) for lo, hi in self.linked_slices if lo < hi)
        return max(candidates, key=column.__getitem__, default=None)


def _require(ok):
    if not ok:
        raise ValueError("受力记录与保存的时序不一致。")


def _settings(data):
    settings = ForcePoseSettings(**data)
    _require(not any(isinstance(v, bool) for v in data.values()))
    settings.validate()
    return settings


@dataclass(frozen=True)
class _Record:
    result: bridge.ForcePoseResult
    meta: dict
    settings: ForcePoseSettings
    original: Path
    receipt: bytes | None
    digest: str


def _record(root: Path, relative: Path) -> _Record:
    """Check ownership before reading or relocating a camera's active result."""
    _require(root.resolve() == root)
    pointer = root / "latest.json"
    _require(pointer.resolve() == pointer)
    run = json.loads(pointer.read_bytes())["run"]
    _require(Path(run).name == run and run not in ("", ".", ".."))
    folder = root / run
    _require(folder.parent == root and folder.resolve() == folder)
    path = folder / "metadata.json"
    receipt = folder / _RELOCATION
    _require(path.resolve() == path and receipt.resolve() == receipt)
    raw = path.read_bytes()
    meta = json.loads(raw)
    settings = _settings(meta["settings"])
    origin = Path(meta["source_video"])
    _require(origin.is_absolute() and origin.name == settings.camera and origin.stem == root.name
             and tuple(meta["force_channels"]) == CHANNELS)
    # Moving a workspace keeps its relative keys. Only MotionLab project moves
    # may change one, and only for the exact original metadata and target key.
    previous = receipt.read_bytes() if receipt.is_file() else None
    digest = hashlib.sha256(raw).hexdigest()
    original = relative
    if previous is not None:
        record = json.loads(previous)
        _require(record["version"] == 1 and Path(record["target"]) == relative
                 and record["metadata_sha256"] == digest)
        original = Path(record["original"])
        _require(original.parts and not original.anchor and ".." not in original.parts)
    old_trial = origin.parent.parent if origin.parent.name == "videos" else origin.parent
    suffix = Path("projects") / original
    _require(Path(*old_trial.parts[-len(suffix.parts):]) == suffix)
    result = bridge.ForcePoseResult(folder, folder / "受力估算报告.html", path, meta["sample_count"])
    return _Record(result, meta, settings, original, previous, digest)


def relocation_evidence(source: Path, destination: Path):
    """Yield reversible edits for standalone projects and legacy batch children."""
    from . import paths

    relative = source.relative_to(paths.PROJECTS_DIR)
    target = destination.relative_to(paths.PROJECTS_DIR)
    base = paths.OUTPUTS_DIR / relative / "forcepose"
    for pointer in (*base.glob("*/latest.json"), *base.glob("*/*/latest.json")):
        child = pointer.parent.parent.relative_to(base)
        try:
            record = _record(pointer.parent, relative / child)
        except (FileNotFoundError, KeyError, TypeError, ValueError, AttributeError):
            # Never attach an unreadable or unrelated record to the new project.
            continue
        evidence = dict(version=1, original=record.original.as_posix(), target=(target / child).as_posix(),
                        metadata_sha256=record.digest)
        yield record.result.output_dir / _RELOCATION, record.receipt, json.dumps(evidence, ensure_ascii=False).encode()


def _latest(trial, camera) -> _Record:
    """Resolve only direct children of this trial and camera's results directory."""
    _require(Path(camera).name == camera and camera not in ("", ".", ".."))
    root = bridge.result_root(trial, camera)
    record = _record(root, trial.relative_to(bridge.PROJECTS_DIR))
    _require(record.settings.camera == camera)
    return record


def settings_for_camera(trial, camera) -> ForcePoseSettings | None:
    """Recover this camera's own settings without guessing a mass from another camera."""
    try:
        trial = Path(trial).resolve()
        return _latest(trial, camera).settings
    except _INVALID:
        try:
            saved = _settings(bridge.load_settings(trial))
            return saved if saved.camera == camera else None
        except _INVALID:
            return None


def read_samples(result, meta) -> ForceSeries:
    """Parse both units and verify each segment against the exported OpenSim table."""
    settings = _settings(meta["settings"])
    _require(meta["mass_kg"] == settings.mass_kg and meta["sample_rate_hz"] == TARGET_FPS
             and meta["window_frames"] == WINDOW and meta["edge_context_frames"] == WINDOW // 2
             and tuple(meta.get("force_channels", CHANNELS)) == CHANNELS)
    path = result.output_dir / "力时序.csv"
    if "csv_sha256" in meta:
        _require(file_hash(path) == meta["csv_sha256"])
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        _require(next(rows, None) == _HEADER)
        sample_rows = list(rows)
    n = result.sample_count
    _require(n == len(sample_rows) == meta.get("sample_count", n) and n > 0)
    _require(all(len(row) == len(_HEADER) and row[-1] in ("True", "False") for row in sample_rows))
    times = np.array([row[0] for row in sample_rows], dtype=float)
    segments = np.array([int(row[1]) for row in sample_rows])
    edge = np.array([row[-1] == "True" for row in sample_rows])
    forces = np.asarray([row[3:-1] for row in sample_rows], dtype=float)
    per_kg, newtons = forces[:, ::2], forces[:, 1::2]
    _require(np.isfinite(forces).all() and np.isfinite(times).all() and np.all(np.diff(times) > 0))
    # Both CSV columns are printed to ten decimals. The worker's product may be float32.
    _require(np.allclose(newtons, per_kg * settings.mass_kg, rtol=2e-7, atol=1e-10 * (settings.mass_kg + 1)))
    _require(times[0] >= (settings.start_seconds or 0) - _EPS
             and (settings.end_seconds is None or times[-1] <= settings.end_seconds + _EPS))
    if meta.get("source_frame_offset", 0) is None:
        _require(all(row[2] == "" for row in sample_rows))
        frames = np.full(n, np.nan)
    else:
        frames = np.array([row[2] for row in sample_rows], dtype=float)
        _require(np.isfinite(frames).all() and frames[0] >= 0 and np.all(np.diff(frames) > 0))
        if meta.get("time_basis") == "pose2sim_frame_numbers" and "source_frame_offset" in meta:
            offset = meta["source_frame_offset"]
            _require(type(offset) is int)
            fps = (frames[-1] - frames[0]) / (times[-1] - times[0])
            _require(np.allclose(frames, times * fps + offset, rtol=0, atol=1e-6))
    _require(len(meta["segments"]) == len(meta["force_files"]))
    first = 0
    for i, segment in enumerate(meta["segments"]):
        size = segment["samples"]
        end = first + size
        _require(segment["id"] == i and size >= WINDOW and end <= n)
        _require(np.all(segments[first:end] == i + 1)
                 and segment["start"] == times[first] and segment["end"] == times[end - 1]
                 and abs(times[first] * TARGET_FPS - round(times[first] * TARGET_FPS)) < _EPS
                 and np.allclose(np.diff(times[first:end]), 1 / TARGET_FPS, atol=_EPS, rtol=0))
        positions = np.arange(size)
        _require(np.array_equal(edge[first:end], np.minimum(positions, size - 1 - positions) < WINDOW // 2))
        filename = f"forcepose_forces_{i + 1:03d}.sto"
        _require(meta["force_files"][i] == filename)
        sto = result.output_dir / filename
        _require(sto.resolve().parent == result.output_dir.resolve())
        with sto.open(encoding="utf-8") as stream:
            header = [stream.readline().strip() for _ in range(9)]
            _require(header[2:4] == [f"nRows={size}", "nColumns=7"] and header[7] == "endheader"
                     and header[8].split() == ["time", "force1_x", "force1_y", "force1_z",
                                                "force2_x", "force2_y", "force2_z"])
            table = np.loadtxt(stream)
        _require(np.array_equal(table, np.column_stack((times[first:end], newtons[first:end]))))
        first = end
    _require(first == n)
    return ForceSeries(result, settings, times, newtons, per_kg, segments, edge, frames)


# The v1 manifest included the *entire* adapter. The only change between
# these reviewed builds is result_root (where reports are stored). Retain
# each released source digest including its original line endings. Unknown
# adapter edits require a fresh review before linking an older report.
_BRIDGE_V1 = (
    "a198579006996b41fd3104e0f394511bafa898b3669a80b9475d7a5d1c95e928",  # through 0.11
    "013b361ebbf5eef0f67162d9e7a03859bcdb67759100e16af28603a0a4f4236b",
    "30b57e651f73052b0c386db122f5f505b6cb1ac7e8f4d0fed6c6a0bac6e57a87",  # 0.12
    "e3ba5401783fbf89040c9f5db8b6230f268344b63fbbda4f037d1a9463b31b5d",
    "3487a5b85ae93edd07a0f2ca779b39d38105fcedaa312f303ca0f74f7f4f2986",  # 0.12.1
    "65eeeed0f662d0438e257f4be1b2014ef614c4364878502aca1ba3b0469af8c4",
)


def _current(trial, settings, meta, stop, original):
    """Recompute v1 signatures using original *labels* and local file *contents*.

    Do not open archived absolute paths. The inventory is reconstructed from
    this workspace, including config, raw poses, every TRC and the model code.
    """
    if meta["adapter_version"] != bridge.ADAPTER_VERSION:
        return False
    video = next((v for v in bridge.trial_videos(trial) if v.name == settings.camera), None)
    if video is None:
        return False
    source = Path(meta["source_video"])
    old_trial = source.parent.parent if source.parent.name == "videos" else source.parent
    old_root = old_trial.parents[len(original.parts)]
    _, configs = bridge.load_trial_config(trial)
    pose = bridge.find_pose_directory(trial, video)
    if not pose:
        relative = Path(meta["pose_directory"]).relative_to(old_trial)
        if (len(relative.parts) != 5 or relative.parts[:2] != ("forcepose", "pose_input")
                or relative.parts[-2:] != ("pose", f"{video.stem}_json") or ".." in relative.parts):
            return False
        pose = trial / relative
        configs.append(pose.parent.parent / "pose_input_config.toml")

    def old_path(path):
        if path.is_relative_to(trial):
            return old_trial / path.relative_to(trial)
        if path == trial.parent / "Config.toml":
            return old_trial.parent / path.name
        return old_root / path.relative_to(bridge.PROJECTS_DIR.parent)

    pose_files = sorted(pose.glob("*.json"))
    context = bridge.context_files(trial, video)
    synchronized = pose.parent.name in ("pose-associated", "pose-sync")
    if meta["time_basis"] != ("pose2sim_frame_numbers" if synchronized else "source_video_timestamps"):
        return False
    reference = {str(old_path(p)) for p in context if p.suffix.lower() in (".trc", ".json")}
    if set(meta["time_reference_files"]) != (reference if synchronized else set()):
        return False
    if (not pose_files or old_path(video) != source or old_path(pose) != Path(meta["pose_directory"])
            or sorted(str(old_path(p)) for p in pose_files) != meta["pose_files"]
            or [str(old_path(p)) for p in context] != meta["context_files"]):
        return False
    model = bridge.REPO_DIR / "common/model_poseformer.py"
    inventory = {old_path(p): p for p in [video, *pose_files, *configs, *context, bridge.WEIGHTS_PATH, model]}
    labels = set(map(Path, meta["signature_files"]))
    # The three Python files share the same package, possibly in an older installation.
    package = next((p.parent for p in labels if p.name == "forcepose_worker.py"), None)
    if not package:
        return False
    for p in (bridge.WORKER, Path(bridge.__file__), Path(bridge.__file__).with_name("forcepose_data.py")):
        inventory[package / p.name] = p
    if inventory.keys() != labels or meta["model_name"] != bridge.WEIGHTS_PATH.name:
        return False
    digest = hashlib.sha256(json.dumps(settings.to_dict(), sort_keys=True).encode())
    digest.update(bridge.ADAPTER_VERSION.encode())
    candidates = [digest]
    for name in sorted(inventory):
        if stop.is_set():
            return False
        content = file_hash(inventory[name])
        if inventory[name] == bridge.WEIGHTS_PATH and content != meta["model_sha256"]:
            return False
        # Recompute complete historical manifests with the same data, labels,
        # worker, preprocessing, model and settings. No archived path is read.
        versions = (content,)
        if (inventory[name] == Path(bridge.__file__) and content in _BRIDGE_V1
                and bridge.ADAPTER_VERSION == "forcepose-2d-v1"):
            versions = _BRIDGE_V1
            candidates = [digest.copy() for _ in versions]
        for i, candidate in enumerate(candidates):
            candidate.update(str(name).encode("utf-8"))
            candidate.update((content if len(versions) == 1 else versions[i]).encode())
    return any(candidate.hexdigest() == meta["input_signature"] for candidate in candidates)


def motion_intervals(trial, series, meta, motion, stop=None):
    """Intersect independently verified contiguous motion spans and force segments."""
    try:
        return _motion_intervals(trial, series, meta, motion, stop or threading.Event())
    except _INVALID:
        return ()


def _motion_intervals(trial, series, meta, motion, stop):
    if not series.current or meta.get("time_basis") != "pose2sim_frame_numbers":
        return ()
    trial, motion = Path(trial).resolve(), Path(motion).resolve()
    track = trial / "pose-3d" / (motion.stem + ".trc")
    original = Path(meta["source_video"]).parent.parent
    if (str(original / "pose-3d" / track.name) not in meta["time_reference_files"]
            or not track.is_file() or track.resolve() != track or stop.is_set()):
        return ()
    if motion == track:
        times = np.array([batch.time_s for batch in read_trc(track)])
    elif motion.parent == trial / "kinematics" and motion.suffix.lower() == ".mot":
        # v0.6.1 recorded every source TRC but no motion fingerprints. For
        # newer runs, a same-name replacement with identical times is insufficient.
        if "motion_sha256" in meta and meta["motion_sha256"].get(motion.name) != file_hash(motion):
            return ()
        times = read_mot(motion).frame["time"].to_numpy(dtype=float)
    else:
        return ()
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        return ()
    video = trial / "videos" / series.settings.camera
    stage = Path(meta["pose_directory"]).parent.name
    # Triangulation uses a single layer across cameras, not the best layer per camera.
    cameras = _pose_folders(trial)
    associated = cameras and all((trial / "pose-associated" / folder).is_dir() for folder in cameras)
    if stage != ("pose-associated" if associated else "pose-sync") or not video.is_file():
        return ()
    fps = next(read_trc(track)).fps
    mapping = check_frame_mapping(video, track, stop).mapping
    if (not mapping or mapping.offset != meta["source_frame_offset"]
            or not np.allclose(series.source_frames, series.times * fps + mapping.offset, rtol=0, atol=1e-6)):
        return ()
    from .lab_replay import matching_indices

    ids = matching_indices(times, track, stop)
    spans = []
    previous = None
    for t, index in zip(times, ids):
        if index is None or index not in mapping.verified or index + mapping.offset < 0:
            previous = None
            continue
        if previous is None or index != previous + 1:
            spans.append([float(t), float(t)])
        else:
            spans[-1][1] = float(t)
        previous = index
    if stop.is_set():
        return ()
    intervals = []
    for a, b in spans:
        if a == b:
            continue
        for segment in meta["segments"]:
            start, end = max(a, segment["start"]), min(b, segment["end"])
            lo, hi = series._bounds(start, end)
            if (start <= end and lo < hi
                    and times.searchsorted(start - _EPS) < times.searchsorted(end + _EPS, side="right")):
                intervals.append((start, end))
    return tuple(intervals)


def load_force(trial, settings=None, *, motion=None, stop=None) -> ForceSeries | None:
    """Return a readable result, keeping history, current inputs and linkage distinct."""
    stop = stop or threading.Event()
    if stop.is_set():
        return None
    try:
        trial = Path(trial).resolve()
        requested = settings or _settings(bridge.load_settings(trial))
        requested.validate()
        record = _latest(trial, requested.camera)
        series = read_samples(record.result, record.meta)
    except _INVALID:
        return None
    try:
        if record.settings == requested and _current(trial, requested, record.meta, stop, record.original):
            series = replace(series, current=True)
            if motion is not None:
                series = replace(series, intervals=motion_intervals(trial, series, record.meta, motion, stop))
    except _INVALID:
        pass  # Missing inputs or unreadable motion don't invalidate the saved force samples.
    if stop.is_set():
        return None
    try:
        if _latest(trial, requested.camera) != record:
            return None
    except _INVALID:
        return None
    return series
