"""Optional flip test for RTMPose-X HALPE26 inside one offline pose stage."""
from __future__ import annotations

from dataclasses import dataclass
from functools import wraps
from importlib import import_module

import numpy as np

from .environment import installed_pose2sim_version
from .live_geometry import HALPE_26


def _opposite(key):
    return {"L": "R", "R": "L"}.get(key[0], key[0]) + key[1:]


_FLIP = [HALPE_26.index(_opposite(k)) for k in HALPE_26]


def fused_response(model, crop):
    """Average SimCC responses before decoding. Only horizontal bins reverse."""
    first = model.inference(crop)
    second = model.inference(np.ascontiguousarray(crop[:, ::-1]))
    if len(first) != 2 or len(second) != 2:
        raise ValueError("镜像融合需要横纵两组坐标响应。")
    result = []
    for axis, (a, b, size) in enumerate(zip(first, second, model.model_input_size)):
        if (a.shape != (1, len(_FLIP), 2 * size) or b.shape != a.shape
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("镜像融合需要有效的 HALPE26 坐标响应。")
        reflected = b[:, _FLIP]
        if axis == 0:
            reflected = reflected[:, :, ::-1]
        result.append(.5 * (a + reflected))
    return result


@dataclass
class _Usage:
    crops: int = 0
    failure: str | None = None


class MirrorPose:
    """Keep RTMLib's boxes, affine transforms, decoding and output order."""
    def __init__(self, model):
        if model.to_openpose or tuple(model.model_input_size) != (288, 384):
            raise ValueError("镜像融合需要精度优先的身体与足部模型。")
        self.model = model
        self.usage = _Usage()

    def __call__(self, image, bboxes=()):
        if not len(bboxes):
            bboxes = [[0, 0, image.shape[1], image.shape[0]]]
        points, scores = [], []
        for box in bboxes:
            crop, center, scale = self.model.preprocess(image, box)
            try:
                outputs = fused_response(self.model, crop)
                xy, score = self.model.postprocess(outputs, center, scale)
            except Exception as exc:
                # Pose2Sim catches per-frame inference errors as missed detections.
                # Surface a failed model contract before publishing any results.
                self.usage.failure = str(exc)
                raise
            points.append(xy)
            scores.append(score)
            self.usage.crops += 1
        return np.concatenate(points), np.concatenate(scores)


def run_pose_stage(pipeline, records):
    """The CLI is isolated. Bind the optional model to its trial, including worker threads."""
    requested = {id(r.config): r for r in records if r.config.get("pose", {}).get("mirror_pose") is True}
    if installed_pose2sim_version() != "0.10.51":
        if requested:
            raise ValueError("当前姿态引擎版本不支持镜像融合，请关闭该选项再分析。")
        return pipeline.poseEstimation()
    module = import_module("Pose2Sim.poseEstimation")
    setup = module.setup_model_class_mode
    workers = {key: [] for key in requested}
    initialized = set()

    @wraps(setup)
    def with_mirror(pose_model, mode, config_dict):
        skeleton, original, mode = setup(pose_model, mode, config_dict)
        key = id(config_dict)
        if key in requested and (mode != "performance" or pose_model.upper() not in ("BODY_WITH_FEET", "HALPE_26")):
            record = requested.pop(key)
            record.warn("现有识别配置不支持镜像融合，本次沿用原模型。")

        def create(**kwargs):
            solution = original(**kwargs)
            initialized.add(key)
            if key in requested:
                solution.pose_model = MirrorPose(solution.pose_model)
                # Holding a model reference here retains every GPU session in a batch.
                workers[key].append(solution.pose_model.usage)
            return solution

        return skeleton, create, mode

    module.setup_model_class_mode = with_mirror
    try:
        pipeline.poseEstimation()
    finally:
        module.setup_model_class_mode = setup
    for record in records:
        if id(record.config) in initialized and id(record.config) not in requested:
            record.note_pose(mirror_used=False)
    for key, record in requested.items():
        for worker in workers[key]:
            if worker.failure is not None:
                raise ValueError(f"镜像融合失败，请检查识别模型。{worker.failure}")
        crops = sum(worker.crops for worker in workers[key])
        if crops:
            record.note_pose(mirror_used=True, crops=crops, fusion="halpe26-simcc-flip-v1")
            print(f"镜像融合已处理 {crops} 个人体区域。", flush=True)
        else:
            record.warn("没有重新识别的人体区域，本次未应用镜像融合。")
