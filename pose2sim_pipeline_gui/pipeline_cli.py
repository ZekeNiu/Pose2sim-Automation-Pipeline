from __future__ import annotations

import argparse
import os
import sys
import traceback
from contextlib import nullcontext
from pathlib import Path

from .calibration_compat import upgrade_image_labels
from .analysis_evidence import EffectiveSettings, run_trial_stage
from .config_builder import adapt_official_fields
from .environment import (
    pose2sim_intrinsics_video_extraction_bug_present,
    pose2sim_uses_percent_trimmed_extrema,
    uses_modern_calibration,
)
from .kineo_compat import rectified_reprojection
from .paths import WORKSPACE_ROOT, output_dir
from .project_state import calibration_import_pending
from .report import generate_reports_for_project
from .sync_selection import manual_selection


CALIBRATION_VIDEO_EXTENSIONS = {"mp4", "mov", "avi", "mkv", "wmv", "m4v", "webm"}
CALIBRATION_IMAGE_EXTENSIONS = ("png", "jpg", "jpeg", "bmp", "tif", "tiff")

STEP_LABELS = {
    "calibration": "相机校准",
    "poseEstimation": "2D 姿态识别",
    "synchronization": "多机位同步",
    "personAssociation": "人物匹配",
    "triangulation": "3D 三角化",
    "filtering": "3D 坐标滤波",
    "markerAugmentation": "标记点增强",
    "kinematics": "OpenSim 缩放与逆运动学",
    "reports": "报告生成",
}


DEFAULT_STEPS = [
    "calibration",
    "poseEstimation",
    "synchronization",
    "personAssociation",
    "triangulation",
    "filtering",
    "markerAugmentation",
    "kinematics",
    "reports",
]


def _report_output(directory: Path) -> Path:
    root = WORKSPACE_ROOT / "projects"
    key = directory.relative_to(root).as_posix() if directory.is_relative_to(root) else directory.name
    return output_dir(key)


def should_run_marker_augmentation(config_dicts: list[dict]) -> bool:
    return any(bool(config.get("kinematics", {}).get("use_augmentation", True)) for config in config_dicts)


def _intrinsics_image_extension(project_dir: Path | None) -> str | None:
    if project_dir is None:
        return None
    intrinsics_dir = project_dir / "calibration" / "intrinsics"
    if not intrinsics_dir.exists():
        return None
    for extension in CALIBRATION_IMAGE_EXTENSIONS:
        if any(intrinsics_dir.rglob(f"*.{extension}")):
            return extension
    return None


def normalize_config_dicts_for_runtime(config_dicts: list[dict], project_dir: Path | None = None) -> None:
    intrinsics_image_extension = None
    if pose2sim_intrinsics_video_extraction_bug_present():
        intrinsics_image_extension = _intrinsics_image_extension(project_dir)
    uses_percent_trimmed_extrema = pose2sim_uses_percent_trimmed_extrema()
    for config in config_dicts:
        adapt_official_fields(config)
        config.setdefault("synchronization", {}).setdefault("synchronization_gui", False)
        if os.environ.get("MOTIONLAB_SYNC_UI") == "1":
            # Imported demos often request several blocking native windows.
            # Only override interactive display for this isolated desktop run.
            config.setdefault("pose", {}).update(display_detection=False, run_pose_editor=False)
            config["synchronization"]["display_sync_plots"] = False
            config.setdefault("filtering", {})["display_figures"] = False
        if uses_percent_trimmed_extrema:
            kinematics = config.get("kinematics", {})
            value = kinematics.get("trimmed_extrema_percent")
            unit = kinematics.get("motionlab_trim_unit")
            if isinstance(value, (int, float)) and (unit == "ratio" or (not unit and 0 < value <= 1)):
                kinematics["trimmed_extrema_percent"] = float(value) * 100
                kinematics["motionlab_trim_unit"] = "percent"
                print(f"旧版体段剔除比例 {value:g} 按 {value * 100:g}% 使用，请核对设置。", flush=True)

        if intrinsics_image_extension:
            intrinsics = config.get("calibration", {}).get("calculate", {}).get("intrinsics", {})
            extension = str(intrinsics.get("intrinsics_extension", "")).lower().lstrip(".")
            if extension in CALIBRATION_VIDEO_EXTENSIONS:
                intrinsics["intrinsics_extension"] = intrinsics_image_extension


def prepare_calibration(session_dir: Path, calibration: dict) -> None:
    if calibration.get("calibration_type") != "calculate":
        return
    folder = session_dir / "calibration"
    if calibration_import_pending(session_dir, "intrinsics"):
        calibration.setdefault("calculate", {}).setdefault("intrinsics", {})["overwrite_intrinsics"] = True
        print("已导入新的内参资料，本次重新计算内参。", flush=True)
    if uses_modern_calibration():
        changed = upgrade_image_labels(folder)
        if changed:
            print(f"已备份并适配 {changed} 条旧校准标注，请在官方窗口核对。", flush=True)


def run_steps(project_dir: Path, steps: list[str], skip_synchronization: bool = False) -> None:
    accelerate = False
    if "poseEstimation" in steps:
        from .acceleration import enable_cuda
        accelerator = enable_cuda()
        print(accelerator, flush=True)
        accelerate = "CUDA 已加载" in accelerator
    from Pose2Sim.Pose2Sim import Pose2SimPipeline

    project_dir = project_dir.resolve()
    os.chdir(project_dir)
    if not (project_dir / "Config.toml").exists():
        raise FileNotFoundError(f"未找到配置文件: {project_dir / 'Config.toml'}")
    pipeline = Pose2SimPipeline(str(project_dir))
    normalize_config_dicts_for_runtime(pipeline.config_dicts, project_dir)
    # Upstream auto-selection checks torch even for independent ONNX CUDA runtimes.
    if accelerate:
        for config in pipeline.config_dicts:
            pose = config.get("pose", {})
            if pose.get("backend", "auto") == pose.get("device", "auto") == "auto":
                pose.update(backend="onnxruntime", device="cuda")
                if pose.get("parallel_workers_pose") == "auto":
                    pose["parallel_workers_pose"] = 1
    records = [EffectiveSettings(c, skip_synchronization) for c in pipeline.config_dicts]
    stage_methods = {
        "calibration": pipeline.calibration,
        "poseEstimation": pipeline.poseEstimation,
        "synchronization": pipeline.synchronization,
        "personAssociation": pipeline.personAssociation,
        "triangulation": pipeline.triangulation,
        "filtering": pipeline.filtering,
        "kinematics": pipeline.kinematics,
    }

    synchronized = associated = False
    for step in steps:
        if step == "synchronization" and skip_synchronization:
            print("使用已对齐的时间轴，跳过动作同步。", flush=True)
            continue
        print(f"\n==== 开始：{STEP_LABELS.get(step, step)} ====", flush=True)
        if step == "calibration":
            prepare_calibration(Path(pipeline.session_dir), pipeline.config_dicts[0].get("calibration", {}))
        if step == "reports":
            generate_reports_for_project(project_dir, _report_output(project_dir))
        elif step == "poseEstimation":
            from .pose_fusion import run_pose_stage
            run_pose_stage(pipeline, records)
        elif step == "markerAugmentation":
            if not should_run_marker_augmentation(pipeline.config_dicts):
                print("跳过标记点增强：当前 Config 已关闭 use_augmentation。", flush=True)
                continue
            run_trial_stage(pipeline, records, step)
        elif step == "kinematics":
            if any(c.get("kinematics", {}).get("make_bvh") for c in pipeline.config_dicts):
                print("已按原配置启用 BVH 导出。Pose2Sim 0.10.51 与 OpenSim 4.5.2 组合下动画可能静止，请核对。", flush=True)
            run_trial_stage(pipeline, records, step)
            from .analysis_quality import audit_trial

            for record in records:
                audit_trial(record.root)
        else:
            if step not in stage_methods:
                raise ValueError(f"未知运行阶段: {step}")
            if not skip_synchronization and (step == "personAssociation" or (step == "triangulation" and associated)):
                from .live_sources import check_sync_gaps, validate_association

                for config in pipeline.config_dicts:
                    project = config["project"]
                    trial = Path(project["project_dir"])
                    frame_range = project.get("frame_range", "auto")
                    if step == "personAssociation":
                        check_sync_gaps(trial, frame_range=frame_range)
                    else:
                        validate_association(trial, sync_required=synchronized, frame_range=frame_range)
            sync = manual_selection(pipeline.config_dicts) if step == "synchronization" else nullcontext()
            with sync, rectified_reprojection(step, pipeline.config_dicts):
                stage_methods[step]()
            if step == "synchronization":
                synchronized = True
            elif step == "personAssociation":
                associated = True
        print(f"==== 完成：{STEP_LABELS.get(step, step)} ====", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Pose2Sim Chinese GUI pipeline commands.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--project-dir", required=True)
    run_parser.add_argument("--steps", nargs="*", default=DEFAULT_STEPS)
    run_parser.add_argument("--skip-synchronization", action="store_true")

    report_parser = subparsers.add_parser("reports")
    report_parser.add_argument("--project-dir", required=True)

    args = parser.parse_args(argv)
    try:
        project_dir = Path(args.project_dir)
        project_dir.resolve().relative_to(WORKSPACE_ROOT.resolve())
        if args.command == "run":
            run_steps(project_dir, args.steps, skip_synchronization=args.skip_synchronization)
        elif args.command == "reports":
            generate_reports_for_project(project_dir, _report_output(project_dir))
        return 0
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
