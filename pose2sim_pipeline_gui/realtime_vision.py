"""Synchronous worker API for an already acquired, time-labelled set of BGR frames."""

from __future__ import annotations

from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import importlib.metadata
import math
import time

import numpy as np

from .live import LiveOptions, PoseEstimator, _SpatialFilter
from .live_geometry import Camera, HALPE_26, triangulate
from .live_models import _MODELS, _LARGE_POSE
from .realtime_metrics import COM_MODEL, Kinematics, METRICS, estimate_com
from .realtime_mono import MODEL_ID, MonoWorker, mono_available

__all__ = ["Vision", "METRICS", "mono_available"]
_DETECT_INTERVALS = {"fast": 8, "balanced": 4, "accurate": 2}
# RTMPose expands a detection by 1.25 before correcting its aspect ratio.
# Use at most half the extra space on each side for detector jitter.
_CROP_PADDING = (1.25 - 1.0) / 2.0
_CROP_MARGIN = _CROP_PADDING / 2.0
_TORSO = {"LShoulder", "RShoulder", "LHip", "RHip"}
_BONES = [
    (s + a, s + b)
    for s in "LR"
    for a, b in (("Hip", "Knee"), ("Knee", "Ankle"), ("Shoulder", "Elbow"), ("Elbow", "Wrist"))
]


@dataclass
class _Track:
    box: np.ndarray
    crop: np.ndarray
    shape: tuple
    stamp: float
    index: int
    detected: float
    until_detect: int
    points: dict
    identity: int


@dataclass
class _Miss:
    stamp: float
    index: int
    reason: str
    delay: float
    probe_next: bool


def _iou(box, other):
    left = np.maximum(box[:2], other[:2])
    right = np.minimum(box[2:], other[2:])
    overlap = np.prod(np.maximum(right - left, 0.0))
    area = np.prod(box[2:] - box[:2]) + np.prod(other[2:] - other[:2])
    return float(overlap / max(1.0, area - overlap))


def _select_box(boxes, previous):
    """Continue a single unambiguous target. Never start by selecting the largest person."""
    valid = [
        np.asarray(b[:4], dtype=float)
        for b in boxes
        if len(b) >= 4 and np.isfinite(b[:4]).all() and b[2] > b[0] and b[3] > b[1]
    ]
    if not valid:
        return None, "未检测到人体"
    if previous is None:
        return (valid[0], "") if len(valid) == 1 else (None, "有多人入画，请保留一人")
    ranked = sorted(((_iou(previous, box), i) for i, box in enumerate(valid)), reverse=True)
    best, index = ranked[0]
    if best < 0.18 or (len(ranked) > 1 and (best < 0.5 or best - ranked[1][0] < 0.3)):
        return None, "目标不明确，请分开站位"
    return valid[index], ""


def _torso_shift(previous, points, box):
    common = _TORSO & previous.keys() & points.keys()
    if len(common) < 2:
        return 0.0
    displacement = np.median([math.dist(previous[k], points[k]) for k in common])
    return float(displacement / math.dist(box[2:], box[:2]))


def _pose_crop(box, track, detections):
    """Keep a stable sampling grid for small box fluctuations, never reuse pixels or points."""
    if track is None or detections != 1 or len(track.points) != len(HALPE_26):
        return box
    # Compare to the actual crop, not the latest detection. A series of
    # individually small shifts must still move the crop as the person moves.
    anchor = track.crop
    limit = (anchor[2:] - anchor[:2]) * _CROP_MARGIN
    # A joint close to the frame boundary may leave the image. Recenter
    # there, even for small movements. Detectors can include empty margins.
    size = track.shape[1::-1]
    points = np.asarray(list(track.points.values()))
    if np.any(points < limit) or np.any(points + limit > size):
        return box
    return anchor if np.all(np.abs(box - anchor).reshape(2, 2) <= limit) else box


def _pose_inputs(model, crops):
    """Normalize uint8 crops once per byte value. The final tensor is NCHW float32."""
    import cv2

    raw = copy(model)
    raw.mean = None
    lut = ((np.arange(256, dtype=float)[:, None] - model.mean) / model.std).astype(np.float32)
    w, h = model.model_input_size
    tensor = np.empty((len(crops), 3, h, w), np.float32)
    transforms = []
    for i, (image, box) in enumerate(crops):
        resized, center, scale = raw.preprocess(image, box)
        tensor[i] = cv2.LUT(resized, lut.reshape(256, 1, 3)).transpose(2, 0, 1)
        transforms.append((center, scale))
    return tensor, transforms


def _pose_batch(model, crops):
    """Batch the people already in this group. Detection ONNX has a fixed batch of one."""
    tensor, transforms = _pose_inputs(model, crops)
    outputs = model.session.run(None, {model.session.get_inputs()[0].name: tensor})
    return [
        model.postprocess([out[i : i + 1] for out in outputs], center, scale)
        for i, (center, scale) in enumerate(transforms)
    ]


class _Tracking:
    def __init__(self, estimator, log):
        self.model = estimator.model
        self.options = estimator.options
        self.log = log
        self.batch = "CUDA" in estimator.backend
        self.pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="Detector") if self.batch else None
        self.tracks = {}
        self.missed = {}
        self.serial = 0

    def predict(self, images, times, indices):
        candidates, scores, poses, views = {}, {}, {}, {}
        pending, refresh, detections = {}, [], {}
        interval = self.options.detect_every
        for name, image in images.items():
            poses[name], scores[name] = {}, {}
            view = views[name] = {
                "index": int(indices[name]),
                "time_s": times[name],
                "size": list(image.shape[1::-1]),
            }
            index, t = indices[name], times[name]
            track = self.tracks.get(name)
            if track and (track.shape != image.shape or index <= track.index or not 0 < t - track.stamp <= 0.25):
                track = None
                self.tracks.pop(name)
            missed = self.missed.pop(name, None)
            if missed and not missed.probe_next and 0 < t - missed.stamp < missed.delay and index > missed.index:
                # Do not spend every frame detecting a crowd/empty image at the
                # expense of the other cameras. Never repeat a stale skeleton.
                view["reason"] = missed.reason
                self.missed[name] = missed
                continue
            detect = track is None or track.until_detect <= 1 or t - track.detected >= min(0.2, interval / 30)
            pending[name] = track, missed, detect
            if detect:
                refresh.append(name)
        # RTMLib's YOLOX model has a fixed batch of one. Run only simultaneous
        # CUDA refreshes concurrently, keeping the original input and result order.
        boxes_by_name = {}
        if self.pool and len(refresh) > 1:
            try:
                boxes_by_name = dict(
                    zip(refresh, self.pool.map(self.model.det_model, (images[k] for k in refresh)))
                )
            except Exception as exc:
                self.pool.shutdown(wait=True)
                self.pool = None
                self.log(f"并行检测不可用，改为逐路检测。{exc}")
        for name, (track, missed, detect) in pending.items():
            image, view = images[name], views[name]
            index, t = indices[name], times[name]
            if detect:
                boxes = boxes_by_name[name] if name in boxes_by_name else self.model.det_model(image)
                box, error = _select_box([] if boxes is None else boxes, None if track is None else track.box)
                view["detections"] = len(boxes) if boxes is not None else 0
                if error:
                    view["reason"] = error
                    self.tracks.pop(name, None)
                    # After an isolated empty refresh, permit one new acquisition
                    # on the next frame. A second miss keeps the original deadline
                    # so a long absence doesn't delay the regular search.
                    empty = not view["detections"]
                    recent = missed and index > missed.index and 0 < t - missed.stamp < 0.5
                    if empty and recent and missed.probe_next and t - missed.stamp < missed.delay:
                        missed.probe_next = False
                        self.missed[name] = missed
                        view["retry_s"] = missed.delay - (t - missed.stamp)
                    else:
                        retry = min(0.225, missed.delay * 2) if len(images) > 2 and recent else 0.075
                        probe = track is not None and empty
                        self.missed[name] = _Miss(t, index, error, retry, probe)
                        view["retry_s"] = 0.0 if probe else retry
                    continue
                crop = _pose_crop(box, track, view["detections"])
            else:
                box = track.box
                crop = track.crop
            detections[name] = box
            candidates[name] = (image, crop)
        crops = list(candidates.values())
        predictions = None
        if self.batch and len(crops) > 1:
            try:
                predictions = _pose_batch(self.model.pose_model, crops)
            except Exception as exc:
                self.log(f"姿态批处理不可用，改为逐路计算。{exc}")
                self.batch = False
        if predictions is None:
            predictions = [self.model.pose_model(image, bboxes=[box]) for image, box in crops]
        for (name, (image, crop)), (xy, score) in zip(candidates.items(), predictions):
            box = detections[name]
            if xy.shape != (1, len(HALPE_26), 2) or score.shape != (1, len(HALPE_26)):
                raise ValueError("当前模型的输出与 HALPE26 不符。")
            h, w = image.shape[:2]
            scores[name] = {k: float(v) for k, v in zip(HALPE_26, score[0]) if math.isfinite(v)}
            points = {
                key: (float(x), float(y))
                for key, (x, y) in zip(HALPE_26, xy[0])
                if scores[name].get(key, 0) >= self.options.min_confidence and 0 <= x < w and 0 <= y < h
            }
            track = self.tracks.get(name)
            view = views[name]
            if len(points) < 5 or not points.keys() & _TORSO:
                view["reason"] = "可见关键点不足"
            elif track:
                shift = _torso_shift(track.points, points, box)
                if shift > 0.35:
                    view["reason"] = "目标位置突变，正在重新识别"
                elif shift > _CROP_PADDING and len(points) < len(track.points) and "detections" not in view:
                    # Sudden displacement plus lost landmarks can be a second
                    # person in the crop. Verify on this image before accepting
                    # the pose. A clear fast-moving subject keeps its raw points.
                    boxes = self.model.det_model(image)
                    checks = [] if boxes is None else boxes
                    view["verification_detections"] = len(checks)
                    _, error = _select_box(checks, box)
                    if error or len(checks) != 1:
                        view["reason"] = error or "目标不明确，请分开站位"
            if "reason" in view:
                self.tracks.pop(name, None)
                continue
            if track is None:
                self.serial += 1
            identity = track.identity if track else self.serial
            poses[name] = points
            view.update(track=identity, valid=len(points), box=box.tolist())
            if crop is not box:
                view["pose_crop"] = crop.tolist()
            index = indices[name]
            if track is None:
                # Spread periodic detector refreshes across views, without waiting
                # for the other streams or delaying initial acquisition.
                remaining = interval - (list(images).index(name) * interval // len(images))
            else:
                remaining = interval if "detections" in view else track.until_detect - 1
            detected = times[name] if "detections" in view else track.detected
            self.tracks[name] = _Track(box, crop, image.shape, times[name], index, detected, remaining, points, identity)
        return poses, scores, views


def _time_group(names, times, reference, tolerance=0.020):
    """Largest comparable subset. Tie-break on reference, then the newest group."""
    ordered = sorted(names, key=times.get)
    groups = [[k for k in ordered if 0 <= times[k] - times[name] <= tolerance + 1e-9] for name in ordered]
    return max(groups, key=lambda g: (len(g), reference in g, times[g[0]]), default=[])


def _mono_pose(record, projected, shape, quality):
    if record.get("count") != 1:
        return {}, "单目需一人清晰入画"
    h, w = shape[:2]
    points, distances, confidence = {}, [], {}
    for key, (x, y, z, u, v, score) in record["points"].items():
        if not all(map(math.isfinite, (x, y, z, u, v, score))):
            continue
        confidence[key] = score
        if score < 0.5 or not (0 <= u <= 1 and 0 <= v <= 1):
            continue
        points[key] = (x, y, z)
        if key in projected:
            distances.append(math.dist(projected[key], (u * w, v * h)))
    quality["mono_scores"] = confidence
    if len(distances) < 5 or len(points.keys() & _TORSO) < 2:
        return {}, "单目可核对的关键点不足"
    height = max(np.ptp([p[1] for p in projected.values()]), np.ptp([p[0] for p in projected.values()]))
    if np.median(distances) > 0.15 * height:
        return {}, "单目目标与当前骨架不符"
    return points, ""


def _check_spatial(points, prior, details):
    """Reject side flips and large segment length changes, without imposing a fixed body size."""
    rejected = {}
    for part in ("Shoulder", "Hip", "Knee", "Ankle", "Elbow", "Wrist"):
        a, b = "L" + part, "R" + part
        if a in prior and b in prior and a in points and b in points:
            same = math.dist(points[a], prior[a]) + math.dist(points[b], prior[b])
            swapped = math.dist(points[a], prior[b]) + math.dist(points[b], prior[a])
            if same > 3 * swapped and same > math.dist(prior[a], prior[b]):
                rejected[a] = rejected[b] = "疑似左右颠倒"
    for a, b in _BONES:
        if a in points and b in points and a in prior and b in prior:
            length = math.dist(prior[a], prior[b])
            if not 0.55 * length < math.dist(points[a], points[b]) < 1.6 * length:
                rejected[b] = "骨段长度突变"
    for key, reason in rejected.items():
        points.pop(key)
        details.setdefault(key, {})["reason"] = reason


class Vision:
    """One instance per session. Results contain numbers and metadata only."""

    def __init__(self, mode="auto", quality="balanced", device="auto", log=print):
        if (
            mode not in ("auto", "2d", "mono")
            or quality not in _DETECT_INTERVALS
            or device not in ("auto", "cpu", "cuda")
        ):
            raise ValueError("实时分析模式、画质或推理设备无效。")
        self.mode, self.quality = mode, quality
        self.log, self.mono = log, None
        self.mono_error = ""
        if device != "cpu":
            from .acceleration import enable_cuda

            log(enable_cuda())
        options = LiveOptions(detect_every=_DETECT_INTERVALS[quality], device=device)
        large = quality == "accurate"
        estimator = PoseEstimator(options, log, large=large)
        self.tracking = _Tracking(estimator, log)
        self.backend = estimator.backend
        self.model = dict(
            det=_MODELS["det"][0],
            pose=(_LARGE_POSE if large else _MODELS["pose"])[0],
            threshold=options.min_confidence,
            detect_every=options.detect_every,
            redetect_s=min(0.2, options.detect_every / 30),
            missing_retry_s=0.075,
            first_empty_refresh_retry_s=0.0,
            pose_crop_margin=_CROP_MARGIN,
            partial_pose_verify_shift=_CROP_PADDING,
            max_retry_s=0.225,
        )
        for package in (
            "rtmlib",
            "openvino"
            if "OpenVINO" in self.backend
            else "onnxruntime-gpu"
            if "CUDA" in self.backend
            else "onnxruntime",
        ):
            try:
                self.model[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                self.model[package] = None
        self.reset()
        if mode == "mono":
            try:
                self.mono = MonoWorker()
                self.model["mono"] = MODEL_ID
                self.backend += " + MediaPipe · CPU"
            except (OSError, RuntimeError) as exc:
                self.mono_error = str(exc)
                log(str(exc))

    def reset(self):
        """End a measurement epoch without reloading models or restarting the mono worker."""
        self.tracking.tracks.clear()
        self.tracking.missed.clear()
        self.tracking.serial = 0
        self.per_view = {}
        self._reset_primary()

    def reset_views(self, names):
        """A dropped/reconnected camera invalidates only measurements using that camera."""
        for key in names:
            self.tracking.tracks.pop(key, None)
            self.tracking.missed.pop(key, None)
            self.per_view.pop(key, None)
        if self.primary_views.intersection(names):
            self._reset_primary()

    def _reset_primary(self):
        self.primary_views = set()
        self.kinematics = Kinematics()
        self.context = self.stamp = None
        self.previous = {}
        self.smoothing = _SpatialFilter(6.0)

    def _geometry(self, images, points, cameras, times, trusted_time, reference, quality):
        eligible = {}
        for name, image in images.items():
            if not points[name]:
                continue
            if name not in cameras:
                quality["views"][name]["geometry"] = "待核对标定或同步"
            elif name not in trusted_time:
                quality["views"][name]["geometry"] = "缺少可信时间"
            elif cameras[name].size != image.shape[1::-1]:
                quality["views"][name]["geometry"] = "画面尺寸与标定不符"
            else:
                eligible[name] = cameras[name]
        names = _time_group(eligible, times, reference)
        for name in eligible.keys() - set(names):
            quality["views"][name]["geometry"] = "时差超过 20 ms"
        if len(names) < 2:
            if len(eligible) > 1:
                return {}, "机位时差超过 20 ms", []
            return {}, "需至少两路可见、已标定并对时的画面", []
        quality["skew_ms"] = 1000 * (times[names[-1]] - times[names[0]])
        group = {k: eligible[k] for k in names}
        positions, rms = triangulate(group, points, 15.0, diagnostics=quality["points"])
        quality["reprojection_px"] = rms
        quality["group"] = names
        if not positions.keys() & _TORSO or len(positions) < 5:
            return {}, "通过几何检查的关键点不足", []
        return positions, "", names

    def process(
        self,
        images: dict[str, np.ndarray],
        times: dict[str, float],
        indices: dict[str, int],
        cameras: dict[str, Camera],
        reference: str,
        trusted_time: set[str],
        scale: bool = True,
        vertical: bool = True,
    ) -> dict:
        start = time.perf_counter()
        times = {k: float(times[k]) for k in images}
        if not all(map(math.isfinite, times.values())):
            raise ValueError("帧时间无效，请重新校时。")
        points, scores, views = self.tracking.predict(images, times, indices)
        quality = dict(
            model=self.model,
            preset=self.quality,
            views=views,
            points={},
            skew_ms=None,
            reprojection_px=None,
            reference=reference,
            reasons=[],
            batch=self.tracking.batch,
            pose_ms=1000 * (time.perf_counter() - start),
        )
        metrics2d = {}
        for name, pose in points.items():
            calculator = self.per_view.setdefault(name, Kinematics())
            metrics2d[name] = calculator.update(
                pose, times[name], "2d", views[name].get("track"), trusted=name in trusted_time
            )
            views[name].update(segment_changed=calculator.segment_changed, time_trusted=name in trusted_time)
        reason, spatial, used = "", {}, []
        if self.mode == "auto":
            spatial, reason, used = self._geometry(
                images, points, cameras, times, trusted_time, reference, quality
            )
        elif self.mode == "mono":
            reason = self.mono_error
            if self.mono and points.get(reference):
                try:
                    record = self.mono.infer(images[reference])
                    spatial, reason = _mono_pose(record, points[reference], images[reference].shape, quality)
                    if spatial:
                        used = [reference]
                except (OSError, RuntimeError) as exc:
                    self.mono.close()
                    self.mono = None
                    reason = self.mono_error = str(exc)
                    self.log(reason)
        # The scheduler can deliver B between two A frames. A missing *request*
        # for A says nothing about A's tracked subject, clock or previous sample.
        # A submitted frame with no valid pose still goes through the normal
        # missing-observation path and ends that target's history.
        if not spatial and reference not in images:
            quality.update(
                segment_changed=False,
                time_trusted=None,
                metric_scale=False,
                vertical=False,
                latency_ms=1000 * (time.perf_counter() - start),
            )
            return dict(
                points2d=points,
                scores=scores,
                points3d={},
                raw3d={},
                metrics={},
                metrics2d=metrics2d,
                quality=quality,
                space="2d",
                backend=self.backend,
                status="机位二维",
                com=None,
                time_s=None,
                primary_updated=False,
            )
        space = "2d" if not spatial else "mono" if self.mode == "mono" else "3d"
        if space == "2d":
            used = [reference] if reference in images else []
        t = float(np.mean([times[k] for k in used])) if used else None
        geometry = (
            tuple(
                (
                    name,
                    cameras[name].extrinsic.tobytes(),
                    cameras[name].matrix.tobytes(),
                    cameras[name].distortion.tobytes(),
                )
                for name in sorted(used)
            )
            if space == "3d"
            else ()
        )
        context = (
            space,
            reference,
            bool(scale),
            bool(vertical),
            geometry,
            tuple(sorted((k, views[k].get("track"), k in trusted_time) for k in used)),
        )
        changed = context != self.context or t is None or self.stamp is None or not 1e-6 < t - self.stamp <= 0.25
        if changed:
            self.previous = {}
            self.smoothing = _SpatialFilter(6.0)
            self.kinematics = Kinematics()
        if spatial:
            _check_spatial(spatial, self.previous, quality["points"])
            if len(spatial) < 5 or not spatial.keys() & _TORSO:
                reason, space, spatial, changed = "有效空间关键点不足", "2d", {}, True
                context = ("2d", reference, views.get(reference, {}).get("track"))
                self.kinematics = Kinematics()
                t = times.get(reference)
                used = [reference] if reference in images else []
        self.primary_views = set(used)
        self.context, self.stamp = context, t
        self.previous = spatial.copy()
        raw3d = spatial.copy()
        com = None
        if spatial:
            spatial = self.smoothing.apply(t, spatial)
            if space == "3d" and scale:
                com, missing = estimate_com(spatial)
                quality["com"] = {"model": COM_MODEL, "missing": missing}
            data = dict(spatial)
            if com is not None:
                data["COM"] = com
            trusted = all(k in trusted_time for k in used)
            values = self.kinematics.update(
                data, t, space, context, scale=scale, trusted=trusted, vertical=vertical
            )
            status = "单目估计 · 相对双髋" if space == "mono" else "多机三维" if scale else "多机三维 · 尺度待核对"
            if space == "3d" and not vertical:
                status += " · 地面待核对"
        else:
            trusted = reference in trusted_time and reference in images
            values = (
                self.kinematics.update(points[reference], t, "2d", context, trusted=trusted)
                if reference in images
                else {}
            )
            status = f"二维投影 · {reference}"
            if not points.get(reference):
                reason = views.get(reference, {}).get("reason", "主机位暂无新画面")
            if reason:
                quality["reasons"].append(reason)
                status += f" · {reason}"
        if not trusted:
            status += " · 时间待核对，暂停导数"
        quality.update(
            filter=dict(
                cutoff_hz=6.0 if spatial else 0.0,
                slope_window_s=Kinematics.window,
                max_gap_s=Kinematics.max_gap,
                causal=True,
            ),
            time_trusted=trusted,
            metric_scale=space == "3d" and bool(scale),
            vertical=space == "3d" and bool(vertical),
            segment_changed=changed,
            latency_ms=1000 * (time.perf_counter() - start),
        )
        return dict(
            points2d=points,
            scores=scores,
            points3d=spatial,
            raw3d=raw3d,
            metrics=values,
            metrics2d=metrics2d,
            quality=quality,
            space=space,
            backend=self.backend,
            status=status,
            com=com,
            time_s=t,
            primary_updated=t is not None,
        )

    def close(self):
        if self.mono is not None:
            self.mono.close()
            self.mono = None
        if getattr(self.tracking, "pool", None) is not None:
            self.tracking.pool.shutdown(wait=True)
        self.tracking = None
        self.per_view.clear()
        self.previous.clear()
