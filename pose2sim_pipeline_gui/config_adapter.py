from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import toml

from .config_builder import build_config_dict
from .analysis_options import SCIENCE_FIELDS
from .models import PipelineSettings


@dataclass(frozen=True)
class ConfigApplyResult:
    path: Path
    changed: bool
    backup_path: Path | None = None


def load_config(path: Path) -> dict[str, Any]:
    return toml.load(path) if path.exists() else {}


def _first_float(value: Any, default: float | None = None) -> float | None:
    if isinstance(value, list):
        return float(value[0]) if value else default
    if value in {None, "", "auto"}:
        return default
    return float(value)


def _float_list(value: Any) -> list[float]:
    if isinstance(value, list):
        return [float(item) for item in value]
    if value in {None, "", "auto"}:
        return []
    return [float(value)]


def _frame_range(value: Any) -> tuple[int | None, int | None]:
    if isinstance(value, list) and len(value) >= 2:
        return int(value[0]), int(value[1])
    return None, None


def _sync_times(value: Any) -> list[float]:
    if isinstance(value, list):
        return [float(item) for item in value]
    return []


def _trimmed_extrema_percent(value: Any, unit: str | None = None) -> float:
    if value in {None, ""}:
        return 50.0
    numeric = float(value)
    return numeric * 100 if unit == "ratio" or (not unit and 0 < numeric <= 1) else numeric


def _speed_preset_from_pose(mode: Any) -> str:
    if mode == "lightweight":
        return "fast"
    if mode == "performance":
        return "accurate"
    return "balanced" if mode in ("balanced", None) else "custom"


def _get(config, path, default=None):
    for part in path:
        if not isinstance(config, dict) or part not in config:
            return default
        config = config[part]
    return config


def settings_from_config(project_name: str, config: dict[str, Any]) -> PipelineSettings:
    project = config.get("project", {})
    pose = config.get("pose", {})
    synchronization = config.get("synchronization", {})
    calibration = config.get("calibration", {})
    convert = calibration.get("convert", {})
    calculate = calibration.get("calculate", {})
    intrinsics = calculate.get("intrinsics", {})
    extrinsics = calculate.get("extrinsics", {})
    board = extrinsics.get("static", extrinsics.get("board", {}))
    scene_points = extrinsics.get("scene", {}).get("object_coords_3d")
    filtering = config.get("filtering", {})
    butterworth = filtering.get("butterworth", {})
    marker_augmentation = config.get("markerAugmentation", {})
    kinematics = config.get("kinematics", {})

    frame_start, frame_end = _frame_range(project.get("frame_range"))
    calibration_type = calibration.get("calibration_type", "calculate")
    if calibration_type == "convert":
        calibration_mode = "convert"
    else:
        method = extrinsics.get("extrinsics_method", "scene")
        calibration_mode = "board" if method in {"board", "chess_static", "charuco_static"} else method

    participant_height = project.get("participant_height")
    participant_mass = project.get("participant_mass")
    trim = kinematics.get("trimmed_extrema_percent", 50.0)
    unit = kinematics.get("motionlab_trim_unit")
    # Respect upstream defaults in sparse imported configurations.
    original = PipelineSettings(project_name, reject_outliers=False)
    science = {
        name: copy.deepcopy(_get(config, path, getattr(original, name)))
        for name, path in SCIENCE_FIELDS.items()
    }
    return PipelineSettings(
        project_name=project_name,
        multi_person=bool(project.get("multi_person", False)),
        participant_height_m=_first_float(participant_height),
        participant_heights_m=_float_list(participant_height),
        participant_mass_kg=_first_float(participant_mass, 70.0) or 70.0,
        participant_masses_kg=_float_list(participant_mass),
        default_height_m=float(kinematics.get("default_height", 1.70)),
        frame_start=frame_start,
        frame_end=frame_end,
        pose_mode=str(pose.get("mode", "balanced")),
        pose_model=str(pose.get("pose_model", "Body_with_feet")),
        speed_preset=_speed_preset_from_pose(pose.get("mode")),
        mirror_pose=pose.get("mirror_pose") is True,
        detection_interval=pose.get("det_frequency", 4),
        pose_confidence=float(pose.get("average_likelihood_threshold", pose.get("average_likelihood_threshold_pose", 0.5))),
        calibration_mode=calibration_mode,
        intrinsics_board_type=intrinsics.get("board_type", "chess"),
        extrinsics_board_type="charuco" if extrinsics.get("extrinsics_method")=="charuco_static" else "chess",
        intrinsic_resolution=int(intrinsics.get("marker_resolution", 5)),
        extrinsic_resolution=int(board.get("marker_resolution", 5)),
        intrinsics_inner_corners=tuple(intrinsics.get("corners_nb", intrinsics.get("intrinsics_corners_nb", [4, 7]))),
        intrinsics_square_size_mm=float(intrinsics.get("square_size", intrinsics.get("intrinsics_square_size", 35.0))),
        intrinsics_extension=str(intrinsics.get("intrinsics_extension", "mp4")),
        extrinsics_inner_corners=tuple(board.get("corners_nb", board.get("extrinsics_corners_nb", [4, 7]))),
        extrinsics_square_size_mm=float(board.get("square_size", board.get("extrinsics_square_size", 45.0))),
        extrinsics_extension=str(extrinsics.get("extrinsics_extension", "mp4")),
        extrinsics_board_position=str(board.get("board_position", "horizontal")),
        scene_points_text=repr(scene_points) if scene_points else "",
        external_calibration_format=str(convert.get("convert_from", "qualisys")),
        skip_synchronization=False,
        sync_times_seconds=_sync_times(synchronization.get("approx_time_maxspeed")),
        sync_search_range_seconds=float(synchronization.get("time_range_around_maxspeed", 2.0)),
        tracking_mode=str(pose.get("tracking_mode", "sports2d")),
        tracked_keypoint=str(
            config.get("personAssociation", {}).get("single_person", {}).get("tracked_keypoint", "Neck")
        ),
        manual_sync_selection=bool(synchronization.get("synchronization_gui", False)),
        marker_augmentation=bool(kinematics.get("use_augmentation", True)),
        use_simple_model=bool(kinematics.get("use_simple_model", False)),
        save_overlay_video="to_video" in pose.get("save_video", "to_video"),
        feet_on_floor=bool(marker_augmentation.get("feet_on_floor", False)),
        right_left_symmetry=bool(kinematics.get("right_left_symmetry", True)),
        filter_cutoff_hz=float(butterworth.get("cut_off_frequency", 6.0)),
        large_hip_knee_angles=float(kinematics.get("large_hip_knee_angles", 90.0)),
        trimmed_extrema_percent=_trimmed_extrema_percent(trim, unit),
        legacy_trim_ratio=not unit and 0 < float(trim or 0) <= 1,
        **science,
    )


def _set_nested(target: dict[str, Any], source: dict[str, Any], path: tuple[str, ...]) -> None:
    target_cursor: dict[str, Any] = target
    source_cursor: dict[str, Any] = source
    for key in path[:-1]:
        target_cursor = target_cursor.setdefault(key, {})
        source_cursor = source_cursor.get(key, {})
    key = path[-1]
    if key in source_cursor:
        target_cursor[key] = source_cursor[key]


def _set_nested_if_missing(target: dict[str, Any], source: dict[str, Any], path: tuple[str, ...]) -> None:
    target_cursor: dict[str, Any] = target
    source_cursor: dict[str, Any] = source
    for key in path[:-1]:
        target_cursor = target_cursor.setdefault(key, {})
        source_cursor = source_cursor.get(key, {})
    key = path[-1]
    if key in source_cursor and key not in target_cursor:
        target_cursor[key] = source_cursor[key]


GUI_MANAGED_PATHS = [
    ("project", "project_dir"),
    ("project", "multi_person"),
    ("project", "participant_height"),
    ("project", "participant_mass"),
    ("project", "frame_range"),
    ("pose", "pose_model"),
    ("pose", "mode"),
    ("pose", "mirror_pose"),
    ("pose", "det_frequency"),
    ("pose", "save_video"),
    ("pose", "tracking_mode"),
    ("pose", "average_likelihood_threshold"),
    ("pose", "average_likelihood_threshold_pose"),
    ("synchronization", "synchronization_gui"),
    ("synchronization", "approx_time_maxspeed"),
    ("synchronization", "time_range_around_maxspeed"),
    ("personAssociation", "single_person", "tracked_keypoint"),
    ("filtering", "butterworth", "cut_off_frequency"),
    ("markerAugmentation", "feet_on_floor"),
    ("kinematics", "use_augmentation"),
    ("kinematics", "use_simple_model"),
    ("kinematics", "right_left_symmetry"),
    ("kinematics", "default_height"),
    ("kinematics", "large_hip_knee_angles"),
    ("kinematics", "trimmed_extrema_percent"),
    ("kinematics", "motionlab_trim_unit"),
    *SCIENCE_FIELDS.values(),
]

DEFAULT_COMPATIBILITY_PATHS = [
    ("filtering", "filter_ik"),
    ("kinematics", "filter_ik"),
    ("kinematics", "ik_filter_type"),
]

CONVERT_CALIBRATION_PATHS = [
    ("calibration", "calibration_type"),
    ("calibration", "convert", "convert_from"),
]

CONVERT_CALIBRATION_DEFAULT_PATHS = [
    ("calibration", "convert", "qualisys", "binning_factor"),
]


def merged_config(project_dir: Path, existing_config: dict[str, Any], settings: PipelineSettings) -> dict[str, Any]:
    generated = build_config_dict(project_dir, settings)
    merged = copy.deepcopy(existing_config)
    old = settings_from_config(settings.project_name, existing_config)
    # Compare editor values rather than re-serializing every managed field.
    # This keeps custom pose modes, image exports and sparse native defaults
    # intact if the only change was to a different part of the form.
    old.scene_points_text = settings.scene_points_text
    old.calibration_mode = settings.calibration_mode
    baseline = build_config_dict(project_dir, old)
    for path in GUI_MANAGED_PATHS:
        if (path == ("pose", "mirror_pose") and "mirror_pose" in existing_config.get("pose", {})
                and (old.pose_model, old.speed_preset) != (settings.pose_model, settings.speed_preset)):
            # Do not activate a dormant key from an unsupported/custom model
            # simply by changing the preset. Only an explicit selection counts.
            _set_nested(merged, generated, path)
            continue
        if path != ("project", "project_dir") and path[1] not in {"trimmed_extrema_percent", "motionlab_trim_unit"}:
            if _get(generated, path) == _get(baseline, path):
                continue
        _set_nested(merged, generated, path)
    for path in DEFAULT_COMPATIBILITY_PATHS:
        _set_nested_if_missing(merged, generated, path)
    if settings.calibration_mode == "convert":
        for path in CONVERT_CALIBRATION_PATHS:
            _set_nested(merged, generated, path)
        for path in CONVERT_CALIBRATION_DEFAULT_PATHS:
            _set_nested_if_missing(merged, generated, path)
    else:
        if settings.calibration_mode not in {"scene", "board"}:
            raise ValueError("此项目使用其他外参方法，请保留原配置或选择支持的校准方式。")
        calibration = merged.setdefault("calibration", {})
        calibration["calibration_type"] = "calculate"
        defaults = generated["calibration"]["calculate"]
        calc = calibration.setdefault("calculate", {})
        intr = calc.setdefault("intrinsics", defaults["intrinsics"])
        ext = calc.setdefault("extrinsics", defaults["extrinsics"])
        # Preserve legacy fields until the user explicitly edits board settings.
        if any(k in intr for k in ("board_type", "corners_nb", "square_size")):
            intr["square_size"] = float(settings.intrinsics_square_size_mm)
        else:
            intr.setdefault("intrinsics_corners_nb", list(settings.intrinsics_inner_corners))
            intr["intrinsics_square_size"] = float(settings.intrinsics_square_size_mm)
            intr["intrinsics_extension"] = settings.intrinsics_extension
        if "static" in ext or ("board" not in ext and "static" in defaults["extrinsics"]):
            board = ext.setdefault("static", {})
            board.setdefault("corners_nb", list(settings.extrinsics_inner_corners))
            board["square_size"] = float(settings.extrinsics_square_size_mm)
            board_method = "charuco_static" if ext.get("extrinsics_method") == "charuco_static" else "chess_static"
        else:
            board = ext.setdefault("board", {})
            board.setdefault("extrinsics_corners_nb", list(settings.extrinsics_inner_corners))
            board["extrinsics_square_size"] = float(settings.extrinsics_square_size_mm)
            ext["extrinsics_extension"] = settings.extrinsics_extension
            board_method = "board"
        board["board_position"] = settings.extrinsics_board_position
        if settings.edit_board:
            intr.update(board_type=settings.intrinsics_board_type,
                        corners_nb=list(settings.intrinsics_inner_corners),
                        square_size=settings.intrinsics_square_size_mm,
                        marker_resolution=settings.intrinsic_resolution)
            if "static" not in defaults["extrinsics"]:
                raise ValueError("编辑标定板类型需要 Pose2Sim 0.10.50 或更新版本。")
            ext.setdefault("static",{}).update(defaults["extrinsics"]["static"])
            board_method = "charuco_static" if settings.extrinsics_board_type=="charuco" else "chess_static"
        if settings.calibration_mode == "scene":
            ext["extrinsics_method"] = "scene"
            ext.setdefault("scene", {})["object_coords_3d"] = defaults["extrinsics"]["scene"]["object_coords_3d"]
        else:
            ext["extrinsics_method"] = board_method
    return merged


def config_text(config: dict[str, Any]) -> str:
    return toml.dumps(config)
