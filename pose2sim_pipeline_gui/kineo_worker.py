"""Isolated CPU worker using the original Kineo calibration stages.

The GUI only exchanges JSON and numeric, pickle-free arrays with this process.
No user-controlled Hydra configs or serialized Python objects are loaded.
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path


def solve(run: Path, source: Path, moge: Path, model: Path) -> None:
    sys.path[:0] = [str(source), str(moge)]
    import cv2
    import numpy as np
    import torch
    from kineo import annotations as ann
    from kineo.annotations.global_scale import (
        GlobalScaleAnnotation, GlobalScaleAnnotations, GlobalScaleAnnotationsMetadata,
    )
    from kineo.pipeline.pipeline import Pipeline
    from kineo.pipeline.stages.annotations_export import AnnotationsExportStage, AnnotationsExportRuntimeConfig
    from kineo.pipeline.stages.bundle_adjustment import BundleAdjustmentStage, BundleAdjustmentRuntimeConfig
    from kineo.pipeline.stages.bundle_adjustment_sampling import (
        BundleAdjustmentSamplingStage, BundleAdjustmentSamplingRuntimeConfig,
    )
    from kineo.pipeline.stages.global_scale_application import GlobalScaleApplicationStage
    from kineo.pipeline.stages.keypoints_pairs_sampling import (
        KeypointsPairsSamplingStage, KeypointsPairsSamplingRuntimeConfig,
    )
    from kineo.pipeline.stages.mvs_triangulation import MVSTriangulationStage
    from kineo.pipeline.stages.scene_reorientation import SceneReorientationStage, SceneReorientationRuntimeConfig
    from kineo.pipeline.stages.sfm_camera_extrinsics_initialization import (
        SfMCameraExtrinsicsInitializationStage, SfMCameraExtrinsicsInitializationRuntimeConfig,
    )

    data = json.loads((run / "input.json").read_text(encoding="utf-8"))
    cameras = data["cameras"]
    names = [c["name"] for c in cameras]
    with np.load(run / "points.npz", allow_pickle=False) as arrays:
        points = torch.from_numpy(arrays["points"]).float()
        timeline = torch.from_numpy(arrays["times"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    random.seed(19)
    np.random.seed(19)
    torch.manual_seed(19)
    cv2.setRNGSeed(19)
    pipeline = Pipeline([], device=torch.device("cpu"))

    class FirstFrame:
        def __init__(self, camera):
            self.resolution_hw = tuple(reversed(camera["size"]))
            self.path = camera["video"]

        def load_frame_at(self, index):
            if index != 0:
                raise ValueError("仅使用首帧初始化内参。")
            capture = cv2.VideoCapture(self.path)
            try:
                ok, frame = capture.read()
            finally:
                capture.release()
            if not ok or frame.shape[:2] != self.resolution_hw:
                raise ValueError(f"首帧读取失败或分辨率异常 · {self.path}")
            return torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)

    views = [dict(view_id=c["name"], frame_loader=FirstFrame(c), audio_loader=None) for c in cameras]
    fmt = ann.COCO_17_KEYPOINTS_FORMAT
    annotations = {
        "global_time_reference": ann.GlobalTimeReferenceAnnotations(
            ann.GlobalTimeReferenceAnnotationsMetadata(),
            [ann.GlobalTimeReferenceAnnotation(timeline, {})],
        ),
        "keypoints_2d": ann.Keypoints2DAnnotations(
            ann.Keypoints2DAnnotationsMetadata(formats=[fmt]),
            [ann.Keypoints2DAnnotation(name, i, "0", p[:, :2], p[:, 2], fmt.name)
             for i, row in enumerate(points) for name, p in zip(names, row)],
        ),
    }

    def execute(stage):
        print(f"[Kineo] {stage.name}", flush=True)
        # Pipeline.run calls torch.cuda.synchronize() even for CPU. The stage
        # interface itself is CPU compatible and returns its outputs in-place.
        stage.forward("trial", pipeline, views, annotations, {}, stage.runtime_cfg)

    estimate = data["intrinsics"] == "moge"
    if estimate:
        from kineo.pipeline.stages.moge_intrinsics_estimation import (
            MoGeIntrinsicsEstimationRuntimeConfig, MoGeIntrinsicsEstimationStage,
        )
        execute(MoGeIntrinsicsEstimationStage("MoGe 估计各机位内参", 8, str(model),
                MoGeIntrinsicsEstimationRuntimeConfig(use_cache=False, use_half_precision=False)))
    else:
        annotations["cameras_intrinsics"] = ann.CameraIntrinsicsAnnotations(
            ann.CameraIntrinsicsAnnotationsMetadata(),
            [ann.CameraIntrinsicsAnnotation(
                c["name"], 0, torch.tensor(c["matrix"], dtype=torch.float32),
                torch.tensor(c["distortions"], dtype=torch.float32),
                ann.CameraDistortionModel.BROWN_CONRADY, tuple(reversed(c["size"])),
            ) for c in cameras],
        )
    execute(KeypointsPairsSamplingStage("匹配关键点", 40, KeypointsPairsSamplingRuntimeConfig(
        max_points_pairs=4000, pair_avg_conf_score_thr=0.5)))
    execute(SfMCameraExtrinsicsInitializationStage("初算外参", 50,
        SfMCameraExtrinsicsInitializationRuntimeConfig(n_refinement_iters=200)))
    execute(BundleAdjustmentSamplingStage("选取优化样本", 55,
        BundleAdjustmentSamplingRuntimeConfig(n_kp_samples=400, min_kp_score=0.5)))
    for pass_id in range(3 if estimate else 1):
        execute(BundleAdjustmentStage(["优化外参", "优化焦距", "优化镜头畸变"][pass_id],
            60 + pass_id * 10, BundleAdjustmentRuntimeConfig(
                optimize_distortion_coefficients=pass_id == 2, optimize_focal_length=pass_id > 0,
                n_iters=300, dist_coeffs_regularization_weight=1.0 if pass_id == 2 else 0.0)))
    execute(MVSTriangulationStage("三维重建", 90))
    # A measured distance imposes metric scale without requiring a licensed
    # SMPL body model or treating a predicted body size as ground truth.
    centers = {a.view_id: -a.R.T @ a.t for a in annotations["cameras_extrinsics"].annotations}
    distance = torch.linalg.norm(centers[names[0]] - centers[names[1]]).item()
    if not math.isfinite(distance) or distance <= 1e-6:
        raise ValueError("无法确定前两台相机的相对位置。")
    annotations["global_scale"] = GlobalScaleAnnotations(
        GlobalScaleAnnotationsMetadata(), [GlobalScaleAnnotation(0, data["baseline_m"] / distance)])
    execute(GlobalScaleApplicationStage("按实测间距定标", 110))
    execute(SceneReorientationStage("估计竖直方向和地面", 120, SceneReorientationRuntimeConfig()))
    execute(AnnotationsExportStage("导出相机参数", 140, AnnotationsExportRuntimeConfig(
        annotations_keys=["cameras_intrinsics", "cameras_extrinsics", "global_scale"],
        output_path_template="exports/{annotation_key}.json")))


if __name__ == "__main__":
    solve(*(Path(arg).resolve() for arg in sys.argv[1:]))
