"""Indexed, read-only file playback. A decoder only owns the frames it is displaying."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
import subprocess
import tempfile
import threading

import numpy as np

from .lab_projects import videos
from .lab_metrics import paired_model
from .live_sources import FrameCheck, _READ_ERROR, check_frame_mapping, read_trc
from .mot import read_mot
from .paths import SPORTS3D_PYTHON, CODE_ROOT
from .video_provenance import file_version


_BEFORE_VIDEO = FrameCheck("早于录像起点", "按已核对的同步偏移，这台相机在当前时刻还未开始录像。请向后播放。")


@dataclass
class Recording:
    times: np.ndarray
    history: list
    points: list
    track: Path | None
    raw_ids: list
    model: dict | None = None
    mot: object = None
    catalog: object = None


def _export_model(path, stop, *, anatomy=False):
    model = paired_model(path)
    if model is None:
        raise ValueError("缺少配对模型，请把同名 .osim 和 .mot 文件放入 kinematics。")
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / "motion.npz"
        env = dict(os.environ, PYTHONPATH=str(CODE_ROOT), PYTHONIOENCODING="utf-8")
        cmd = [str(SPORTS3D_PYTHON), "-m", "pose2sim_pipeline_gui.lab_osim", str(model), str(path), str(target)]
        if anatomy:
            cmd.append("--anatomy")
        with subprocess.Popen(
            cmd,
            cwd=work,
            env=env,
            stderr=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ) as process:
            for _ in range(1500):
                try:
                    _, message = process.communicate(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    if stop.is_set():
                        process.kill()
                        return None
            else:
                process.kill()
                raise TimeoutError("模型载入超时。")
            if process.returncode:
                raise RuntimeError(message[-650:] or "OpenSim 无法读取模型。")
        with np.load(target, allow_pickle=False) as saved:
            return dict(saved)


def anatomy_tracks(path, stop, source, times):
    """An optional, isolated pass. Never pair a new muscle path with a previously loaded pose."""
    from .lab_anatomy_cache import compatible, identify

    if stop.is_set():
        return None
    if not source or source != model_identity(path):
        raise ValueError("模型或运动文件有更新，请重新载入运动。")
    cache = identify(path, paired_model(path), source)
    data = cache.read() if cache else None
    if stop.is_set():
        return None
    reused = compatible(data, source, times)
    if not reused:
        data = _export_model(path, stop, anatomy=True)
    if stop.is_set() or data is None:
        return None
    if (not np.array_equal(data["times"], times) or source != model_identity(path)
            or ("anatomy_source" in data and tuple(data["anatomy_source"][1:]) != source)):
        raise ValueError("模型或运动文件有更新，请重新载入运动。")
    if cache:
        if cache != identify(path, paired_model(path), source):
            raise ValueError("模型依赖的几何文件有更新，请重新载入运动。")
        if not reused and not stop.is_set() and compatible(data, source, times):
            cache.write(data)
    return None if stop.is_set() else data


def model_identity(path):
    from hashlib import sha256
    model = paired_model(path)
    if model is None:
        return None
    return tuple(sha256(p.read_bytes()).hexdigest() for p in (model, path))


def matching_indices(times, track, stop):
    """Only pair an IK timestamp with its own source TRC, never the nearest unrelated trial."""
    if not track or not track.is_file():
        return [None] * len(times)
    mapping = {}
    for batch in read_trc(track):
        if stop.is_set():
            return []
        if abs(batch.time_s * batch.fps - batch.index) <= 0.1:
            mapping[batch.index] = (batch.time_s, batch.fps)
    if not mapping:
        return [None] * len(times)
    fps = next(iter(mapping.values()))[1]
    ids = []
    for t in times:
        key = round(float(t) * fps)
        ids.append(key if key in mapping and abs(mapping[key][0] - t) <= min(0.1 / fps, 1e-4) else None)
    return ids


def recording(path, stop):
    path = Path(path).resolve()
    if path.suffix.lower() == ".mot":
        from .lab_bone_atlas import register
        from .lab_metrics import mot_series

        source = model_identity(path)
        data = _export_model(path, stop)
        if stop.is_set() or data is None:
            return
        mot = read_mot(path)
        if model_identity(path) != source or not np.array_equal(data["times"], mot.frame["time"].to_numpy(float)):
            raise ValueError("运动文件已变化，请重新载入。")
        data["source"] = source
        catalog, history = mot_series(mot, data)
        # Register while this recording is still on the loading worker. This
        # also caches an unsupported-model result for the Qt drawing thread.
        data["_bone_display"] = register(data)
        if stop.is_set():
            return
        track = path.parent.parent / "pose-3d" / (path.stem + ".trc")
        try:
            indices = matching_indices(data["times"], track, stop)
        except (ValueError, OSError, IndexError):
            indices = [None] * len(history)
        return Recording(
            data["times"], history, [], track if track.exists() else None, indices, data, mot, catalog
        )

    from .live import LiveOptions, iter_live_frames

    points, history, ids = [], [], []
    for frame in iter_live_frames(LiveOptions(mode="trc", trc_path=path), stop):
        points.append(frame.points3d)
        history.append((frame.time_s, frame.metrics, frame.trusted))
        ids.append(frame.frame_index if abs(frame.time_s * frame.fps - frame.frame_index) <= 0.1 else None)
    if stop.is_set():
        return
    if not points:
        raise ValueError("轨迹没有可显示的帧。")
    return Recording(np.array([v[0] for v in history]), history, points, path, ids)


def stamp(path):
    if not path or not path.is_file():
        return None
    stat = path.stat()
    return (path, stat.st_size, stat.st_mtime_ns)


def version(path):
    files = [path]
    if path.suffix.lower() == ".mot":
        files.extend(sorted(path.parent.glob("*.osim")))
        files.append(path.parent.parent / "pose-3d" / (path.stem + ".trc"))
    return tuple(map(stamp, files))


def nearest_index(times, stamp):
    i = min(int(np.searchsorted(times, stamp)), len(times) - 1)
    return i - 1 if i and stamp - times[i - 1] < times[i] - stamp else i


class Decoder:
    """Keep all cv2 calls off Qt's thread. Consolidate fast slider moves into a single request."""

    def __init__(self, trial, track):
        self.paths = videos(trial)
        self.track = track
        self.worker = ThreadPoolExecutor(1, thread_name_prefix="motionlab-decode")
        self.stop = threading.Event()
        self.caps = {}
        self.lru = OrderedDict()
        self.checks: dict[int, FrameCheck] = {}
        self.versions = {}
        self.pending = None
        self.future = None
        self.last_key = None

    def request(self, frame, stamp, raw_id, visible, allow_unsynced):
        key = (frame, stamp, raw_id, tuple(visible), allow_unsynced)
        if key != self.last_key:
            self.pending = key
            self.last_key = key

    def poll(self):
        result = None
        if self.future and self.future.done():
            job, self.future = self.future, None
            result = job.result()
        if not self.future and self.pending:
            key, self.pending = self.pending, None
            self.future = self.worker.submit(self._read, *key)
        return result

    def issue(self, camera, raw_id):
        check = self.checks.get(camera)
        if check is None or check.reason:
            return check
        if raw_id is None:
            return FrameCheck("时间不一致", "当前时刻无法和轨迹帧号精确对应。请核对运动文件、轨迹和帧率。")
        if raw_id + check.mapping.offset < 0:
            return _BEFORE_VIDEO
        if raw_id not in check.mapping.verified:
            return FrameCheck("本帧缺少对应", "本帧的检测缺失或重复。请切换到相邻帧核对。")

    def guidance(self, camera, raw_id):
        issue = self.issue(camera, raw_id)
        if not issue:
            return ""
        if issue is _BEFORE_VIDEO:
            return issue.detail
        return issue.detail + "\n「画面」中可选择按时间估看。估看不适合逐帧比较。"

    def _grab(self, path, target):
        import cv2

        if (path, target) in self.lru:
            self.lru.move_to_end((path, target))
            return self.lru[(path, target)]
        cap = self.caps[path]
        if target < 0 or not cap.isOpened():
            return
        current = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if target != current:
            if current < target <= current + 6:
                for _ in range(target - current):
                    if not cap.grab():
                        return
            elif not cap.set(cv2.CAP_PROP_POS_FRAMES, target):
                return
        ok, img = cap.read()
        if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - 1 - target) > 0.5:
            return
        if max(img.shape[:2]) > 1024:
            k = 1024 / max(img.shape[:2])
            img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        self.lru[(path, target)] = img
        if len(self.lru) > 16:
            self.lru.popitem(last=False)
        return img

    def _read(self, frame, stamp, raw_id, indices, allow_unsynced):
        import cv2

        images = {}
        for i in indices:
            if self.stop.is_set():
                return
            if i >= len(self.paths):
                continue
            path = self.paths[i]
            try:
                current = file_version(path)
            except OSError:
                current = None
            if self.versions.get(i) != current:
                self.checks.pop(i, None)
                cap = self.caps.pop(path, None)
                if cap is not None:
                    cap.release()
                for key in list(self.lru):
                    if key[0] == path:
                        del self.lru[key]
                self.versions[i] = current
            if i not in self.checks:
                try:
                    self.checks[i] = (
                        check_frame_mapping(path, self.track, self.stop)
                        if self.track else FrameCheck("缺配套轨迹", "请找回与运动文件同名的 TRC 轨迹。")
                    )
                except (KeyError, ValueError, OSError, IndexError, TypeError, AttributeError):
                    self.checks[i] = _READ_ERROR
            issue = self.issue(i, raw_id)
            if issue is _BEFORE_VIDEO:
                images[i] = (f"{issue.reason}\n请向后播放", None)
                continue
            if issue and not allow_unsynced:
                images[i] = (f"帧号未核对\n{issue.reason}\n悬停查看说明", None)
                continue
            if path not in self.caps:
                self.caps[path] = cv2.VideoCapture(str(path))
            if not issue:
                target = raw_id + self.checks[i].mapping.offset
                title = f"{path.stem}  ·  #{target}"
            else:
                fps = self.caps[path].get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps <= 0:
                    images[i] = ("录像帧率未知", None)
                    continue
                target = round(stamp * fps)
                title = f"{path.stem} · 估看（未核对）"
            image = self._grab(path, target)
            images[i] = (title if image is not None else "无对应画面", image)
        return (frame, stamp, raw_id, indices, allow_unsynced), images

    def close(self):
        self.stop.set()

        def release():
            for reader in self.caps.values():
                reader.release()
            self.caps.clear()
            self.lru.clear()

        self.worker.submit(release)
        self.worker.shutdown(wait=False)
