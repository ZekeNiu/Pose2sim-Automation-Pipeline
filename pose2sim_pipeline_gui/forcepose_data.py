from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt


TARGET_FPS = 50
WINDOW = 81
COCO_LEFT = [1, 3, 5, 7, 9, 11, 13, 15]
COCO_RIGHT = [2, 4, 6, 8, 10, 12, 14, 16]
POSE_LAYOUTS = {
    "body": 17, "coco_17": 17,
    "body_with_feet": 26, "halpe_26": 26, "lower_body": 26,
    "whole_body": 133, "whole_body_wrist": 133, "coco_133": 133, "coco_133_wrist": 133,
}


@dataclass(frozen=True)
class ForcePoseSettings:
    camera: str
    mass_kg: float
    start_seconds: float | None = None
    end_seconds: float | None = None

    def validate(self) -> None:
        if not self.camera or self.camera in {".", ".."} or Path(self.camera).name != self.camera:
            raise ValueError("请选择当前试次中的一个机位。")
        if not math.isfinite(self.mass_kg) or self.mass_kg <= 0:
            raise ValueError("请填写本次受试者的实际体重（大于 0 的公斤数）。")
        for value in (self.start_seconds, self.end_seconds):
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("分析时间必须是大于或等于 0 的秒数。")
        if self.end_seconds is not None and self.end_seconds <= (self.start_seconds or 0):
            raise ValueError("结束时间必须晚于开始时间。")

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class VideoTimeline:
    width: int
    height: int
    fps: float
    times: np.ndarray


@dataclass
class PreparedPose:
    coordinates: np.ndarray
    times: np.ndarray
    segments: np.ndarray
    source_frames: np.ndarray
    metadata: dict


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_timeline(video: Path) -> VideoTimeline:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise RuntimeError("未找到视频读取组件，请先在环境页检查 ffmpeg。")
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
         "stream=width,height,avg_frame_rate:stream_tags=rotate:stream_side_data=rotation:frame=best_effort_timestamp_time",
         "-of", "json", str(video)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        raise ValueError("视频无法读取，请重新导入该机位视频。")
    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    frames = data.get("frames", [])
    if not streams or not frames:
        raise ValueError("视频没有可用画面，请重新导入。")
    stream = streams[0]
    try:
        numerator, denominator = stream["avg_frame_rate"].split("/")
        fps = float(numerator) / float(denominator)
        times = np.array([float(frame["best_effort_timestamp_time"]) for frame in frames])
        width, height = int(stream["width"]), int(stream["height"])
        rotations = [side["rotation"] for side in stream.get("side_data_list", []) if "rotation" in side]
        rotation = float(rotations[0] if rotations else stream.get("tags", {}).get("rotate", 0))
        if not math.isfinite(rotation) or not math.isclose(rotation % 90, 0, abs_tol=0.01):
            raise ValueError("unsupported video rotation")
        if math.isclose(rotation % 180, 90, abs_tol=0.01):
            width, height = height, width
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("无法确认视频帧率或时间信息，请重新导入视频。") from exc
    times -= times[0]
    if width <= 0 or height <= 0 or not math.isfinite(fps) or fps <= 0 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("视频时间信息不连续，请先重新转码并导入。")
    return VideoTimeline(width, height, fps, times)


def frame_number(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise ValueError("姿态结果缺少帧编号，请重新进行姿态识别。")
    return int(match.group(1))


def read_keypoints(path: Path, pose_model: str, threshold: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    expected = POSE_LAYOUTS.get(pose_model.lower())
    if expected is None:
        raise ValueError("当前姿态模型暂不能用于受力估算，请选择“身体+足部”重新识别。")
    people = json.loads(path.read_text(encoding="utf-8")).get("people", [])
    # Empty tracking slots are not people; never silently select one of two detections.
    detections = []
    for person in people:
        flat = person.get("pose_keypoints_2d", [])
        if not flat:
            continue
        points = np.asarray(flat, dtype=float)
        if points.size % 3:
            raise ValueError("姿态结果格式不完整，请重新识别。")
        points = points.reshape(-1, 3)
        if np.any(np.isfinite(points[:, 2]) & (points[:, 2] > 0)):
            detections.append(points)
    if len(detections) > 1:
        raise ValueError("该片段检测到多人。受力估算目前一次分析一人，请使用单人视频。")
    if not detections:
        return np.full((17, 2), np.nan), np.zeros(17)
    points = detections[0]
    if len(points) != expected:
        raise ValueError("现有姿态结果与所选模型不一致，请重新识别该视频。")
    points = points[:17].copy()
    coordinates, scores = points[:, :2], points[:, 2]
    valid = np.isfinite(points).all(axis=1) & (scores >= threshold)
    coordinates[~valid] = np.nan
    return coordinates, scores


def short_gap_interpolation(times: np.ndarray, coordinates: np.ndarray, max_gap: float = 0.1) -> tuple[np.ndarray, int]:
    result = coordinates.copy()
    count = 0
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    for joint in range(17):
        invalid = ~np.isfinite(result[:, joint]).all(axis=1)
        for indices in contiguous_indices(invalid):
            start, end = indices[0], indices[-1]
            if start == 0 or end == len(times) - 1:
                continue
            missing_duration = times[end] - times[start] + dt
            if missing_duration > max_gap + 1e-8:
                continue
            for axis in range(2):
                result[indices, joint, axis] = np.interp(
                    times[indices], times[[start - 1, end + 1]], result[[start - 1, end + 1], joint, axis]
                )
            count += len(indices)
    return result, count


def contiguous_indices(mask: np.ndarray) -> list[np.ndarray]:
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    return list(np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1))


def prepare_sequence(
    times: np.ndarray, coordinates: np.ndarray, source_frames: np.ndarray,
    width: int, height: int, settings: ForcePoseSettings, metadata: dict | None = None,
) -> PreparedPose:
    settings.validate()
    times = np.asarray(times, dtype=float)
    coordinates = np.asarray(coordinates, dtype=float)
    source_frames = np.asarray(source_frames, dtype=float)
    if times.ndim != 1 or len(times) < 2 or coordinates.shape != (len(times), 17, 2) or np.any(np.diff(times) <= 0):
        raise ValueError("姿态时间序列不完整，至少需要约 1.6 秒连续清晰画面。")
    if source_frames.shape != times.shape:
        raise ValueError("源视频帧号与姿态时间序列不匹配。")
    if width <= 0 or height <= 0 or not np.isfinite(times).all():
        raise ValueError("画面尺寸或时间信息无效。")
    keep = np.ones(len(times), dtype=bool)
    if settings.start_seconds is not None:
        keep &= times >= settings.start_seconds
    if settings.end_seconds is not None:
        keep &= times <= settings.end_seconds
    times, coordinates, source_frames = times[keep], coordinates[keep], np.asarray(source_frames)[keep]
    if len(times) < 2:
        raise ValueError("所选时间范围没有足够画面，请扩大分析范围。")
    filled, filled_count = short_gap_interpolation(times, coordinates)
    valid = np.isfinite(filled).all(axis=(1, 2))
    chunks, out_times, out_frames, out_segments = [], [], [], []
    discarded = 0
    segment_info = []
    # Discontinuous timestamps break windows even when the endpoints contain valid detections.
    temporal_breaks = np.flatnonzero(np.diff(times) > 1.5 * np.median(np.diff(times))) + 1
    segments = []
    for indices in contiguous_indices(valid):
        for part in np.split(indices, np.searchsorted(indices, temporal_breaks)):
            if len(part):
                segments.append(part)
    for indices in segments:
        t = times[indices]
        grid = np.arange(math.ceil(t[0] * TARGET_FPS - 1e-7), math.floor(t[-1] * TARGET_FPS + 1e-7) + 1) / TARGET_FPS
        if len(grid) < WINDOW:
            discarded += len(indices)
            continue
        values = filled[indices]
        source_rate = 1 / float(np.median(np.diff(t)))
        if source_rate > TARGET_FPS * 1.01:
            # Anti-alias before reducing smartphone frame rates to the training rate.
            regular = np.linspace(t[0], t[-1], len(t))
            values = np.stack([np.interp(regular, t, column) for column in values.reshape(len(t), -1).T], axis=1)
            sos = butter(4, 22.5, fs=(len(t) - 1) / (t[-1] - t[0]), output="sos")
            values = sosfiltfilt(sos, values, axis=0).reshape(-1, 17, 2)
            t_values = regular
        else:
            t_values = t
        sampled = np.stack([np.interp(grid, t_values, column) for column in values.reshape(len(t), -1).T], axis=1).reshape(-1, 17, 2)
        sampled = sampled / width * 2 - [1, height / width]
        segment_id = len(chunks)
        chunks.append(sampled.astype(np.float32))
        out_times.append(grid)
        out_frames.append(np.interp(grid, t, source_frames[indices]))
        out_segments.append(np.full(len(grid), segment_id, dtype=np.int32))
        segment_info.append({"id": segment_id, "start": float(grid[0]), "end": float(grid[-1]), "samples": len(grid)})
    if not chunks:
        raise ValueError("没有约 1.6 秒以上的连续有效姿态。请选全身清晰、无遮挡的机位或扩大时间范围。")
    details = dict(metadata or {})
    details.update({"sample_rate_hz": TARGET_FPS, "window_frames": WINDOW, "confidence_threshold": 0.3,
                    "interpolated_joint_samples": filled_count, "discarded_source_frames": int((~valid).sum()) + discarded,
                    "segments": segment_info, "edge_context_frames": WINDOW // 2,
                    "width": width, "height": height})
    return PreparedPose(np.concatenate(chunks), np.concatenate(out_times), np.concatenate(out_segments), np.concatenate(out_frames), details)
