"""Single-subject, in-memory motion preview. No GUI or offline pipeline dependencies."""

from __future__ import annotations

from contextlib import ExitStack, closing
import csv
from dataclasses import dataclass, field
from datetime import datetime
import math
from pathlib import Path
import re
import threading
import time
from typing import Callable, Iterator

import numpy as np

from .live_geometry import (
    ANGLE_SEGMENTS,
    HALPE_26,
    MotionMetrics,
    Points2D,
    Points3D,
    load_cameras,
    triangulate,
)
from .live_models import ensure_live_models
from .live_sources import replay_batches


@dataclass(frozen=True)
class LiveOptions:
    mode: str = "trc"
    sources: tuple[str, ...] = ()
    trc_path: Path | None = None
    calib_path: Path | None = None
    camera_ids: tuple[str, ...] = ()
    offsets_s: tuple[float, ...] = ()
    synchronized: bool = False
    record_dir: Path | None = None
    device: str = "auto"
    fps: float = 30.0
    max_skew_ms: float = 20.0
    use_pose_sync: bool = True
    min_confidence: float = 0.4
    max_reprojection_px: float = 15.0
    detect_every: int = 4
    smoothing_hz: float = 6.0
    metrics_dir: Path | None = None

    def validate(self) -> tuple[str, ...]:
        if self.mode not in ("trc", "video", "camera"):
            raise ValueError("请选择轨迹回放、视频重算或实时采集。")
        if self.mode == "trc" and self.trc_path is None:
            raise ValueError("请先选择 TRC 文件。")
        if self.mode != "trc" and not self.sources:
            raise ValueError("请先选择输入视频或相机。")
        if self.device.lower() not in ("cpu", "cuda", "auto"):
            raise ValueError("设备应为 auto、cpu 或 cuda。")
        if self.offsets_s and (
            len(self.offsets_s) != len(self.sources) or not all(map(math.isfinite, self.offsets_s))
        ):
            raise ValueError("时间偏移须为每个机位各一个有限秒数。")
        if not (
            all(
                math.isfinite(v)
                for v in (self.fps, self.max_skew_ms, self.max_reprojection_px, self.smoothing_hz)
            )
            and self.fps > 0
            and self.max_skew_ms >= 0
            and self.max_reprojection_px > 0
            and 0 <= self.min_confidence <= 1
            and self.detect_every >= 1
            and self.smoothing_hz >= 0
        ):
            raise ValueError("请检查帧率、检测间隔与质量阈值。")
        if self.mode == "camera":
            for source in self.sources:
                if not re.fullmatch(r"\d+|rtsps?://\S+", str(source), re.I):
                    raise ValueError("实时输入请填写 USB 摄像头编号或 RTSP 视频地址。")
            default = tuple(f"cam{i + 1:02d}" for i in range(len(self.sources)))
            source_ids = [str(int(s)) if str(s).isdigit() else str(s) for s in self.sources]
        else:
            default = tuple(Path(s).stem for s in self.sources)
            source_ids = [Path(s).resolve() for s in self.sources]
        if len(set(source_ids)) != len(self.sources):
            raise ValueError("同一视频或设备不能作为两个独立机位。")
        ids = tuple(self.camera_ids) or default
        if (
            len(ids) != len(self.sources)
            or len(set(k.lower() for k in ids)) != len(ids)
            or any(not re.fullmatch(r"[\w .()-]+", k) or k.strip(". ") == "" for k in ids)
        ):
            raise ValueError("每个视频源须对应一个唯一、有效的机位名。")
        return ids


@dataclass
class LiveFrame:
    frame_index: int
    time_s: float
    images: dict[str, np.ndarray]
    points2d: dict[str, Points2D]
    points3d: Points3D
    metrics: dict[str, float]
    status: str
    trusted: bool
    skew_ms: float | None
    reprojection_px: float | None
    fps: float
    source_indices: dict[str, int] = field(default_factory=dict)
    source_times_s: dict[str, float] = field(default_factory=dict)
    backend: str = ""
    analysis_fps: float = 0.0


class PoseEstimator:
    """Use the local RTMLib model cache, with one independent detection state per camera."""

    def __init__(self, options: LiveOptions, log: Callable[[str], None], *, large=False):
        from rtmlib import BodyWithFeet

        paths = {key: str(path) for key, path in ensure_live_models(large=large).items()}
        if large:
            paths["pose_input_size"] = (288, 384)
        self.options = options
        self.state = {}
        device = options.device.lower()
        self.model = None
        if device != "cpu":
            try:
                import onnxruntime as ort

                if "CUDAExecutionProvider" not in ort.get_available_providers():
                    raise RuntimeError("当前 ONNX Runtime 未提供 CUDA。")
                candidate = BodyWithFeet(**paths, backend="onnxruntime", device="cuda")
                for component in (candidate.det_model, candidate.pose_model):
                    # Avoid the default exhaustive cuDNN search on the first preview frame.
                    component.session.set_providers(
                        [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"})]
                    )
                    if component.session.get_providers()[0] != "CUDAExecutionProvider":
                        raise RuntimeError("ONNX Runtime 未能加载 CUDA。")
                self.model = candidate
                self.backend = "ONNX Runtime · CUDA"
            except (ImportError, OSError, ValueError, RuntimeError) as exc:
                if device == "cuda":
                    raise RuntimeError(f"CUDA 后端不可用。{exc}") from exc
                log(f"自动选择 CPU。{exc}")
        if self.model is None:
            try:
                self.model = BodyWithFeet(**paths, backend="openvino", device="cpu")
                self.backend = "OpenVINO · CPU"
            except (ImportError, OSError, RuntimeError, ValueError):
                self.model = BodyWithFeet(**paths, backend="onnxruntime", device="cpu")
                self.backend = "ONNX Runtime · CPU"
        log(f"已载入 RTMPose-{'x' if large else 'm'} HALPE26，推理后端为 {self.backend}。")

    def infer(self, camera: str, image: np.ndarray, source_index: int) -> tuple[Points2D, str]:
        last, boxes = self.state.get(camera, (-1, ()))
        if not len(boxes) or source_index - last >= self.options.detect_every:
            boxes = self.model.det_model(image)
            if boxes is None or len(boxes) != 1:
                self.state.pop(camera, None)
                return {}, "检测到多人" if boxes is not None and len(boxes) > 1 else "未检测到人"
            last = source_index
        xy, scores = self.model.pose_model(image, bboxes=boxes)
        if xy.shape != (1, len(HALPE_26), 2):
            raise RuntimeError("当前模型输出与 HALPE26 不兼容。")
        h, w = image.shape[:2]
        points = {
            name: (float(x), float(y))
            for name, (x, y), score in zip(HALPE_26, xy[0], scores[0])
            if score >= self.options.min_confidence and 0 <= x < w and 0 <= y < h
        }
        if len(points) < 5:
            self.state.pop(camera, None)
            return {}, "关键点置信度过低"
        self.state[camera] = last, boxes
        return points, ""


class _SpatialFilter:
    def __init__(self, cutoff):
        self.cutoff = cutoff
        self.previous = {}
        self.last = None

    def apply(self, t, points):
        if self.cutoff and self.last is not None and 0 < t - self.last <= 0.25:
            weight = 1 - math.exp(-2 * math.pi * self.cutoff * (t - self.last))
            for key in points.keys() & self.previous.keys():
                points[key] = tuple(a + weight * (b - a) for a, b in zip(self.previous[key], points[key]))
        self.previous = points.copy()
        self.last = t
        return points


def _metrics_writer(stack, options, ids, log):
    from uuid import uuid4

    folder = Path(options.metrics_dir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (datetime.now().strftime("motion_%Y%m%d_%H%M%S_") + uuid4().hex[:12] + ".csv")
    stream = stack.enter_context(path.open("x", encoding="utf-8-sig", newline=""))
    fields = [
        "frame_index",
        "time_s",
        "mode",
        "space",
        "status",
        "backend",
        "fps",
        "skew_ms",
        "reprojection_px",
        "valid_3d_points",
        "pelvis_displacement_m",
    ]
    for joint in ANGLE_SEGMENTS:
        fields.extend((f"{joint}_deg", f"{joint}_deg_s"))
    for key in MotionMetrics.POSITIONS:
        fields.extend(f"{key}_{suffix}_m_s" for suffix in ("speed", "vx", "vy", "vz"))
    for name in ids:
        fields.extend((f"{name}_index", f"{name}_time_s"))
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    log(f"逐帧指标保存到 {path}")

    def write(frame):
        row = dict(
            frame_index=frame.frame_index,
            time_s=frame.time_s,
            mode=options.mode,
            space="3D" if frame.trusted else ("2D" if frame.points2d else ""),
            status=frame.status,
            backend=frame.backend,
            fps=frame.fps,
            skew_ms=frame.skew_ms,
            reprojection_px=frame.reprojection_px,
            valid_3d_points=len(frame.points3d),
        )
        for name in ids:
            row[f"{name}_index"] = frame.source_indices.get(name)
            row[f"{name}_time_s"] = frame.source_times_s.get(name)
        writer.writerow({**row, **frame.metrics})
        if frame.frame_index % 30 == 0:
            stream.flush()

    return write


def iter_live_frames(
    options: LiveOptions, stop_event: threading.Event | None = None, on_log: Callable[[str], None] | None = None
) -> Iterator[LiveFrame]:
    """Yield BGR images and geometry. Replay speed belongs to the consumer, not this generator."""
    ids = options.validate()
    stop = stop_event or threading.Event()
    log = on_log or (lambda _: None)
    if stop.is_set():
        return
    metrics = MotionMetrics()
    smoothing = _SpatialFilter(options.smoothing_hz)
    estimator = None
    cameras = {}
    if options.mode != "trc":
        if len(ids) >= 2 and options.calib_path is not None:
            try:
                cameras = load_cameras(options.calib_path)
            except (ValueError, KeyError, OSError, TypeError) as exc:
                log(f"无法使用标定，保留二维预览。{exc}")
        log("正在初始化单人姿态检测模型…")
        estimator = PoseEstimator(options, log)
    if stop.is_set():
        return
    if options.mode == "camera":
        from .live_sources import camera_batches

        sizes = {name: camera.size for name, camera in cameras.items()}
        batches = camera_batches(options, ids, stop, log, sizes)
    else:
        batches = replay_batches(options, ids, stop, log)
    with ExitStack() as stack:
        stack.enter_context(closing(batches))
        write = _metrics_writer(stack, options, ids, log) if options.metrics_dir is not None else None
        last_index = None
        for batch in batches:
            if stop.is_set():
                break
            started = time.perf_counter()
            images = {name: sample.image for name, sample in batch.frames.items()}
            points2d, residual = {}, None
            if batch.trajectory is not None:
                if last_index is not None and batch.index != last_index + 1:
                    metrics = MotionMetrics()
                last_index = batch.index
                points3d = batch.trajectory
                trusted = bool(points3d)
                status = "TRC 轨迹回放" if trusted else "TRC 当前帧无有效标记点"
            else:
                usable, warnings = {}, []
                for name, sample in batch.frames.items():
                    if stop.is_set():
                        return
                    points, message = estimator.infer(name, sample.image, sample.index)
                    points2d[name] = points
                    if message:
                        warnings.append(f"{name} {message}")
                    elif name in cameras:
                        if cameras[name].size == sample.image.shape[1::-1]:
                            usable[name] = cameras[name]
                        else:
                            warnings.append(f"{name} 画面尺寸与标定不符")
                    elif cameras:
                        warnings.append(f"{name} 缺少标定")
                points3d, reason = {}, ""
                if len(ids) < 2:
                    reason = "单机位"
                elif not cameras:
                    reason = "未载入有效标定"
                elif batch.reason:
                    reason = batch.reason
                elif batch.skew_ms is None or batch.skew_ms > options.max_skew_ms:
                    reason = "机位时间差未通过检查"
                elif len(usable) < 2:
                    reason = "有效机位不足"
                else:
                    points3d, residual = triangulate(usable, points2d, options.max_reprojection_px)
                    if len(points3d) < 5:
                        points3d = {}
                        reason = "可重建的关键点不足"
                points3d = smoothing.apply(batch.time_s, points3d)
                trusted = bool(points3d)
                if trusted:
                    if options.mode == "camera":
                        status = "三维预览 · 采集时间为主机估计"
                    elif options.synchronized:
                        status = "三维预览 · 用户确认同步"
                    else:
                        status = "三维预览 · 依据现有同步帧号"
                else:
                    status = f"二维投影 · {reason}"
                if warnings:
                    status += " · " + "，".join(warnings)

            if points3d or batch.trajectory is not None:
                values = metrics.update(batch.time_s, points3d, "3d")
            else:
                # Fix the reference view to avoid differentiating angles across camera changes.
                values = metrics.update(batch.time_s, points2d.get(ids[0], {}), "2d:" + ids[0])
            frame = LiveFrame(
                frame_index=batch.index,
                time_s=batch.time_s,
                images=images,
                points2d=points2d,
                points3d=points3d,
                metrics=values,
                status=status,
                trusted=trusted,
                skew_ms=batch.skew_ms,
                reprojection_px=residual,
                fps=batch.fps,
                source_indices={k: v.index for k, v in batch.frames.items()},
                source_times_s={k: v.time_s for k, v in batch.frames.items()},
                backend=estimator.backend if estimator else "TRC",
                analysis_fps=1.0 / max(time.perf_counter() - started, 1e-6),
            )
            if write:
                write(frame)
            yield frame
