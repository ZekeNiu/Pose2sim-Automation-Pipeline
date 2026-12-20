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
from .live_sources import read_trc, _matched_offset
from .mot import read_mot
from .paths import SPORTS3D_PYTHON, CODE_ROOT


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


def _export_model(path, stop):
    model = paired_model(path)
    if model is None:
        raise ValueError("缺少配对模型，请把同名 .osim 和 .mot 文件放入 kinematics。")
    with tempfile.TemporaryDirectory() as work:
        target = Path(work) / "motion.npz"
        env = dict(os.environ, PYTHONPATH=str(CODE_ROOT), PYTHONIOENCODING="utf-8")
        cmd = [str(SPORTS3D_PYTHON), "-m", "pose2sim_pipeline_gui.lab_osim", str(model), str(path), str(target)]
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
        from .lab_metrics import mot_series

        data = _export_model(path, stop)
        if stop.is_set() or data is None:
            return
        mot = read_mot(path)
        catalog, history = mot_series(mot, data)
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
        self.mapping = {}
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
            if i not in self.mapping:
                try:
                    self.mapping[i] = _matched_offset(path, self.track, self.stop) if self.track else None
                except (KeyError, ValueError, OSError, IndexError, TypeError, AttributeError):
                    self.mapping[i] = None
            mapped = self.mapping[i]
            if path not in self.caps:
                self.caps[path] = cv2.VideoCapture(str(path))
            if mapped and raw_id in mapped.verified:
                target = raw_id + mapped.offset
                title = f"{path.stem}  ·  #{target}"
            elif allow_unsynced:
                fps = self.caps[path].get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps <= 0:
                    continue
                target = round(stamp * fps)
                title = f"{path.stem} · 未核对"
            else:
                images[i] = ("未核对帧号", None)
                continue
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
