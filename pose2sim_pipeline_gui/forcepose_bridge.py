from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import toml

from .environment import installed_pose2sim_version
from .forcepose_data import (
    ForcePoseSettings, PreparedPose, file_hash, frame_number, prepare_sequence, probe_timeline, read_keypoints,
)
from .forcepose_runtime import (
    FORCEPOSE_PYTHON, MODEL_NAME, REPO_DIR, UPSTREAM_COMMIT, WEIGHTS_PATH, WORKER,
    ForcePoseProcess, check_forcepose_environment,
)
from .paths import CODE_ROOT, OUTPUTS_DIR, PROJECTS_DIR, SPORTS3D_PYTHON, WORKSPACE_ROOT, assert_under_workspace
from .project_state import VIDEO_EXTENSIONS


ADAPTER_VERSION = "forcepose-2d-v1"


@dataclass(frozen=True)
class ForcePoseResult:
    output_dir: Path
    report_path: Path
    metadata_path: Path
    sample_count: int


def trial_videos(trial: Path) -> list[Path]:
    folder = trial / "videos" if (trial / "videos").is_dir() else trial
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS) if folder.is_dir() else []


def list_forcepose_trials(project: Path) -> list[Path]:
    result = [project] if trial_videos(project) else []
    excluded = {"forcepose", "source", "videos", "calibration", "caliscope_workspace", "pose", "pose-sync", "pose-associated", "pose-3d", "kinematics"}
    if project.is_dir():
        result.extend(child for child in sorted(project.iterdir())
                      if child.is_dir() and child.name not in excluded and not child.name.startswith(".") and trial_videos(child))
    return result


def load_trial_config(trial: Path) -> tuple[dict, list[Path]]:
    candidates = [trial.parent / "Config.toml", trial / "Config.toml"]
    config = {}
    sources = []
    def merge(target, update):
        for key, value in update.items():
            if isinstance(value, dict) and isinstance(target.get(key), dict):
                merge(target[key], value)
            else:
                target[key] = copy.deepcopy(value)
    for path in candidates:
        if path.is_file() and path.parent != PROJECTS_DIR:
            merge(config, toml.load(path))
            sources.append(path)
    return config, sources


def find_pose_directory(trial: Path, camera: Path) -> Path | None:
    from .live_sources import recorded_video_issue

    for stage in ("pose-associated", "pose-sync", "pose"):
        directory = trial / stage / f"{camera.stem}_json"
        if directory.is_dir() and any(directory.glob("*.json")):
            # Do not use detections from a video that has since been replaced.
            if not recorded_video_issue(camera, directory.glob("*.json")):
                return directory
    return None


def result_root(trial: Path, camera: str) -> Path:
    from .project_folders import is_category

    relative = trial.resolve().relative_to(PROJECTS_DIR.resolve())
    # Only remaining components inside a project are batch-trial names.
    depth = 1
    while depth < len(relative.parts) and is_category(PROJECTS_DIR.joinpath(*relative.parts[:depth])):
        depth += 1
    return OUTPUTS_DIR.joinpath(*relative.parts[:depth]) / "forcepose" / Path(*relative.parts[depth:]) / Path(camera).stem


def save_settings(trial: Path, settings: ForcePoseSettings) -> None:
    settings.validate()
    folder = trial / "forcepose"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "settings.json").write_text(json.dumps(settings.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")


def load_settings(trial: Path) -> dict:
    try:
        return json.loads((trial / "forcepose" / "settings.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def signature(settings: ForcePoseSettings, files: list[Path]) -> str:
    digest = hashlib.sha256(json.dumps(settings.to_dict(), sort_keys=True).encode())
    digest.update(ADAPTER_VERSION.encode())
    for path in sorted(set(files)):
        digest.update(str(path.resolve()).encode("utf-8"))
        digest.update(file_hash(path).encode())
    return digest.hexdigest()


def context_files(trial: Path, video: Path) -> list[Path]:
    _, configs = load_trial_config(trial)
    return sorted(set([*configs, *list((trial / "pose-3d").glob("*.trc")),
                       *list((trial / "pose" / f"{video.stem}_json").glob("*.json"))]))


def private_pose_destination(trial: Path, video: Path, config: dict) -> Path:
    identity = {"video_sha256": file_hash(video), "pose": config.get("pose", {}), "adapter": ADAPTER_VERSION,
                "pose2sim": installed_pose2sim_version()}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    return trial / "forcepose" / "pose_input" / key


def latest_result(trial: Path, camera: str) -> ForcePoseResult | None:
    root = result_root(trial, camera)
    try:
        record = json.loads((root / "latest.json").read_text(encoding="utf-8"))
        folder = (root / record["run"]).resolve()
        folder.relative_to(root.resolve())
        metadata = folder / "metadata.json"
        data = json.loads(metadata.read_text(encoding="utf-8"))
        if not (folder / "受力估算报告.html").is_file():
            return None
        return ForcePoseResult(folder, folder / "受力估算报告.html", metadata, data["sample_count"])
    except (OSError, ValueError, KeyError):
        return None


def result_is_current(trial: Path, settings: ForcePoseSettings, result: ForcePoseResult) -> bool:
    try:
        data = json.loads(result.metadata_path.read_text(encoding="utf-8"))
        files = [Path(path) for path in data["signature_files"]]
        pose_folder = Path(data["pose_directory"])
        video = next((path for path in trial_videos(trial) if path.name == settings.camera), None)
        if video is None:
            return False
        if [str(path) for path in context_files(trial, video)] != data.get("context_files"):
            return False
        current_folder = find_pose_directory(trial, video)
        if current_folder is not None and current_folder != pose_folder:
            return False
        if sorted(str(path) for path in pose_folder.glob("*.json")) != data["pose_files"]:
            return False
        return signature(settings, files) == data["input_signature"]
    except (OSError, ValueError, KeyError):
        return False


def _keypoint_digest(path: Path) -> str | None:
    people = json.loads(path.read_text(encoding="utf-8")).get("people", [])
    if len(people) != 1:
        return None
    points = people[0].get("pose_keypoints_2d", [])
    if not points:
        return None
    return hashlib.sha256(np.asarray(points, dtype=float).tobytes()).hexdigest()


def resolve_source_offset(pose_files: list[Path], raw_folder: Path) -> int | None:
    raw_by_digest: dict[str, list[int]] = {}
    for path in raw_folder.glob("*.json"):
        digest = _keypoint_digest(path)
        if digest:
            raw_by_digest.setdefault(digest, []).append(frame_number(path))
    candidates = []
    for path in pose_files:
        digest = _keypoint_digest(path)
        raw = raw_by_digest.get(digest, [])
        if len(raw) == 1:
            candidates.append(raw[0] - frame_number(path))
    if len(candidates) >= 2 and len(set(candidates)) == 1:
        return candidates[0]
    return None


def _project_frame_rate(trial: Path, config: dict) -> float:
    trcs = sorted((trial / "pose-3d").glob("*.trc"))
    rates = set()
    for path in trcs:
        with path.open(encoding="utf-8-sig") as stream:
            lines = [stream.readline() for _ in range(3)]
        rates.add(float(lines[2].split()[0]))
    if len(rates) == 1:
        return rates.pop()
    if len(rates) > 1:
        raise ValueError("项目中存在不同帧率的三维结果，请先确认本次试次的运动资料。")
    fps = config.get("project", {}).get("frame_rate", "auto")
    if isinstance(fps, (int, float)) and fps > 0:
        return float(fps)
    videos = trial_videos(trial)
    if not videos:
        raise ValueError("找不到同步时间基准对应的视频。")
    return float(round(probe_timeline(videos[0]).fps))


def load_pose_input(trial: Path, video: Path, pose_dir: Path, settings: ForcePoseSettings, config: dict) -> tuple[PreparedPose, list[Path]]:
    timeline = probe_timeline(video)
    files = sorted(pose_dir.glob("*.json"), key=frame_number)
    numbers = [frame_number(path) for path in files]
    if not numbers or len(set(numbers)) != len(numbers):
        raise ValueError("姿态帧编号不完整或重复，请重新识别视频。")
    model = config.get("pose", {}).get("pose_model", "Body_with_feet")
    ids = np.arange(numbers[0], numbers[-1] + 1)
    if len(ids) > len(timeline.times) * 3:
        raise ValueError("姿态结果与视频长度不匹配，请重新识别。")
    coordinates = np.full((len(ids), 17, 2), np.nan)
    confidence = np.zeros((len(ids), 17))
    for number, path in zip(numbers, files):
        coordinates[number - ids[0]], confidence[number - ids[0]] = read_keypoints(path, model)
    synchronized = pose_dir.parent.name in {"pose-sync", "pose-associated"}
    if synchronized:
        fps = _project_frame_rate(trial, config)
        times = ids / fps
        offset = resolve_source_offset(files, trial / "pose" / f"{video.stem}_json")
        source_frames = ids.astype(float) + offset if offset is not None else np.full(len(ids), np.nan)
        time_basis = "pose2sim_frame_numbers"
        reference_files = [*sorted((trial / "pose-3d").glob("*.trc")),
                           *sorted((trial / "pose" / f"{video.stem}_json").glob("*.json"))]
    else:
        if ids[0] < 0 or ids[-1] >= len(timeline.times):
            raise ValueError("姿态帧编号超出视频范围，请重新识别该机位。")
        times = timeline.times[ids]
        source_frames = ids.astype(float)
        offset = 0
        time_basis = "source_video_timestamps"
        reference_files = []
    metadata = {
        "pose_model": model, "pose_directory": str(pose_dir), "pose_files": sorted(str(path) for path in files),
        "source_video": str(video), "source_fps": timeline.fps, "time_basis": time_basis,
        "source_frame_offset": offset, "frame_number_start": int(ids[0]),
        "mean_keypoint_confidence": float(np.where(np.isfinite(confidence), confidence, 0).mean()),
        "coordinate_frame": "ForcePose training reference; x=medio-lateral, y=vertical, z=anterior-posterior",
        "opensim_ground_registered": False, "force_channels": ["Fx1", "Fy1", "Fz1", "Fx2", "Fy2", "Fz2"],
        "channel_sides": {"1": "left_force_plate", "2": "right_force_plate"},
        "time_reference_files": [str(path) for path in reference_files],
    }
    prepared = prepare_sequence(times, coordinates, source_frames, timeline.width, timeline.height, settings, metadata)
    return prepared, files


def prepare_private_pose(trial: Path, video: Path, destination: Path) -> None:
    from .config_builder import build_config_dict
    from .models import PipelineSettings
    from Pose2Sim.poseEstimation import estimate_pose_all

    config, _ = load_trial_config(trial)
    defaults = build_config_dict(destination, PipelineSettings(project_name=trial.name))
    defaults["pose"].update(config.get("pose", {}))
    defaults["project"]["project_dir"] = str(destination)
    defaults["project"]["frame_range"] = "all"
    defaults["project"]["multi_person"] = False
    defaults["pose"].update(pose_model="Body_with_feet", overwrite_pose=True, output_format="openpose",
                           save_video="none", save_images="none", display_detection=False, run_pose_editor=False)
    destination.mkdir(parents=True, exist_ok=True)
    video_dir = destination / "videos"
    video_dir.mkdir(exist_ok=True)
    linked = video_dir / video.name
    if not linked.exists():
        try:
            linked.hardlink_to(video)
        except OSError:
            shutil.copy2(video, linked)
    # Pose2Sim recursively discovers files named Config.toml as analysis trials.
    (destination / "pose_input_config.toml").write_text(toml.dumps(defaults), encoding="utf-8")
    estimate_pose_all(defaults)
    (destination / "complete.json").write_text(json.dumps({"video_hash": file_hash(video)}), encoding="utf-8")


def run_forcepose(trial: Path, settings: ForcePoseSettings, process: ForcePoseProcess, on_log=print) -> ForcePoseResult:
    from .forcepose_report import generate_force_reports

    trial = assert_under_workspace(trial)
    settings.validate()
    process.check_cancelled()
    on_log("STAGE 1 检查资料")
    status = check_forcepose_environment()
    if not status.ready:
        raise RuntimeError(status.message + "，请先安装 ForcePose 组件。")
    videos = {path.name: path for path in trial_videos(trial)}
    if settings.camera not in videos:
        raise ValueError("所选机位已不存在，请重新选择视频。")
    video = videos[settings.camera]
    config, config_files = load_trial_config(trial)
    if config.get("project", {}).get("multi_person", False):
        raise ValueError("该试次设置为多人。受力估算首版需要单人试次。")
    save_settings(trial, settings)
    on_log("STAGE 2 准备姿态")
    pose_dir = find_pose_directory(trial, video)
    if pose_dir is None:
        private = private_pose_destination(trial, video, config)
        complete = private / "complete.json"
        if not complete.is_file() or not any((private / "pose" / f"{video.stem}_json").glob("*.json")):
            process.run([str(SPORTS3D_PYTHON), "-m", "pose2sim_pipeline_gui.forcepose_bridge", "prepare-pose",
                         "--trial", str(trial), "--camera", settings.camera, "--destination", str(private)],
                        on_log, cwd=CODE_ROOT)
        pose_dir = private / "pose" / f"{video.stem}_json"
        config = copy.deepcopy(config)
        config.setdefault("pose", {})["pose_model"] = "Body_with_feet"
        config_files.append(private / "pose_input_config.toml")
    context = context_files(trial, video)
    pose_files = sorted(pose_dir.glob("*.json"))
    signature_files = [video, *pose_files, *config_files, *context,
                       WEIGHTS_PATH, REPO_DIR / "common" / "model_poseformer.py", WORKER,
                       Path(__file__), Path(__file__).with_name("forcepose_data.py")]
    before = signature(settings, signature_files)
    prepared, _ = load_pose_input(trial, video, pose_dir, settings, config)
    work = trial / "forcepose" / "jobs"
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="job_", dir=work) as temporary:
        process.check_cancelled()
        input_path, output_path = Path(temporary) / "input.npz", Path(temporary) / "prediction.npz"
        np.savez_compressed(input_path, coordinates=prepared.coordinates, segments=prepared.segments)
        on_log("STAGE 3 估算受力")
        process.run([str(FORCEPOSE_PYTHON), str(WORKER), "--repo", str(REPO_DIR), "--weights", str(WEIGHTS_PATH),
                     "--input", str(input_path), "--output", str(output_path)], on_log)
        with np.load(output_path, allow_pickle=False) as data:
            forces = data["forces_n_per_kg"]
            device = str(data["device"])
        process.check_cancelled()
        if (signature(settings, signature_files) != before or context_files(trial, video) != context
                or sorted(pose_dir.glob("*.json")) != pose_files):
            raise RuntimeError("运行过程中输入资料发生变化，请重新运行受力估算。")
        metadata = dict(prepared.metadata)
        metadata.update(settings=settings.to_dict(), input_signature=before,
                        signature_files=[str(path) for path in signature_files], sample_count=len(prepared.times),
                        context_files=[str(path) for path in context], adapter_version=ADAPTER_VERSION,
                        upstream_commit=UPSTREAM_COMMIT, model_name=MODEL_NAME, model_sha256=file_hash(WEIGHTS_PATH),
                        device=device, created_at=datetime.now(timezone.utc).isoformat(),
                        force_units="N/kg; exported STO uses N", available_quantities=["force"],
                        absent_quantities=["center_of_pressure", "free_moment"])
        on_log("STAGE 4 生成结果")
        root = result_root(trial, settings.camera)
        root.mkdir(parents=True, exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d_%H%M%S_"), dir=root))
        generate_force_reports(run_dir, prepared, forces, settings.mass_kg, metadata)
        process.check_cancelled()
        if (signature(settings, signature_files) != before or context_files(trial, video) != context
                or sorted(pose_dir.glob("*.json")) != pose_files):
            raise RuntimeError("生成报告时输入资料发生变化，请重新运行。")
        (root / "latest.json").write_text(json.dumps({"run": run_dir.name}), encoding="utf-8")
        return ForcePoseResult(run_dir, run_dir / "受力估算报告.html", run_dir / "metadata.json", len(prepared.times))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["prepare-pose", "run"])
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--mass", type=float)
    args = parser.parse_args()
    trial = assert_under_workspace(args.trial)
    if args.command == "prepare-pose":
        if args.destination is None:
            parser.error("destination required")
        video = next((path for path in trial_videos(trial) if path.name == args.camera), None)
        if video is None:
            raise ValueError("找不到所选视频。")
        prepare_private_pose(trial, video, assert_under_workspace(args.destination))
    else:
        if args.mass is None:
            parser.error("mass required")
        result = run_forcepose(trial, ForcePoseSettings(args.camera, args.mass), ForcePoseProcess())
        print(result.report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
