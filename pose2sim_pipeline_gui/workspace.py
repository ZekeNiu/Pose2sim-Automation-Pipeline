from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

from .caliscope_bridge import (
    CaliscopeImportResult,
    CaliscopeWorkspacePrepResult,
    copy_caliscope_export_to_pose2sim,
    ensure_caliscope_workspace,
    find_caliscope_export,
    prepare_caliscope_workspace,
    validate_caliscope_export,
)
from .config_adapter import ConfigApplyResult, config_text, load_config, merged_config
from .config_builder import build_config_dict, write_config
from .environment import pose2sim_intrinsics_video_extraction_bug_present
from .models import PipelineSettings
from .paths import PROJECTS_DIR, assert_under_workspace, ensure_workspace, output_dir, project_dir, project_key
from .project_state import ProjectStatus, inspect_project
from .video import VideoInfo, extract_calibration_video_frames, inspect_video, normalize_video


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".m4v", ".webm"}
TRIAL_RECORD = Path("source/videos/recordings.json")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ANALYSIS_RESULT_DIRS = ["pose", "pose-sync", "pose-associated", "pose-3d", "kinematics"]
ANALYSIS_RESULT_FILES = ["logs.txt", "opensim.log"]


@dataclass(frozen=True)
class ConfigPreviewResult:
    path: Path
    changed: bool
    existing_text: str
    merged_text: str
    backup_required: bool = False


class ProjectWorkspace:
    def __init__(self, name: str):
        from .project_folders import check_project_key

        ensure_workspace()
        self.name = project_key(name)
        self.project_dir = project_dir(self.name)
        self.output_dir = output_dir(self.name)
        check_project_key(self.name)

    def create(self) -> None:
        for directory in [
            self.project_dir,
            self.output_dir,
            self.project_dir / "source" / "videos",
            self.project_dir / "source" / "calibration_intrinsics",
            self.project_dir / "source" / "calibration_extrinsics",
            self.project_dir / "videos",
            self.project_dir / "calibration" / "intrinsics",
            self.project_dir / "calibration" / "extrinsics",
        ]:
            assert_under_workspace(directory).mkdir(parents=True, exist_ok=True)

    def status(self) -> ProjectStatus:
        return inspect_project(self.project_dir)

    def backup_config(self) -> Path | None:
        config_path = self.project_dir / "Config.toml"
        if not config_path.exists():
            return None
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        backup_path = self.project_dir / f"Config.backup_{stamp}.toml"
        shutil.copy2(config_path, backup_path)
        return backup_path

    def write_config(self, settings: PipelineSettings, overwrite: bool = False, backup: bool = True) -> Path:
        self.create()
        config_path = self.project_dir / "Config.toml"
        if config_path.exists() and not overwrite:
            raise FileExistsError(
                f"{config_path} 已存在。为保护已有项目，GUI 不会自动覆盖。请选择备份并覆盖，或直接按现有 Config 运行。"
            )
        if config_path.exists() and backup:
            self.backup_config()
        return write_config(self.project_dir, settings)

    def apply_settings_to_config(self, settings: PipelineSettings) -> ConfigApplyResult:
        self.create()
        config_path = self.project_dir / "Config.toml"
        preview = self.preview_settings_to_config(settings)
        if not preview.changed:
            return ConfigApplyResult(path=config_path, changed=False)

        backup_path = self.backup_config() if config_path.exists() else None
        with tempfile.TemporaryDirectory(dir=self.project_dir) as folder:
            pending = Path(folder) / "Config.toml"
            pending.write_text(preview.merged_text, encoding="utf-8")
            pending.replace(config_path)
        return ConfigApplyResult(path=config_path, changed=True, backup_path=backup_path)

    def preview_settings_to_config(self, settings: PipelineSettings) -> ConfigPreviewResult:
        config_path = self.project_dir / "Config.toml"
        generated = build_config_dict(self.project_dir, settings)
        if not config_path.exists():
            return ConfigPreviewResult(
                path=config_path,
                changed=True,
                existing_text="",
                merged_text=config_text(generated),
                backup_required=False,
            )

        existing = load_config(config_path)
        existing_text = config_text(existing)
        merged = merged_config(self.project_dir, existing, settings)
        merged_text = config_text(merged)
        return ConfigPreviewResult(
            path=config_path,
            changed=existing_text != merged_text,
            existing_text=existing_text,
            merged_text=merged_text,
            backup_required=True,
        )

    def calibration_extension(self, kind: str) -> str:
        if kind not in {"intrinsics", "extrinsics"}:
            raise ValueError("kind 必须是 intrinsics 或 extrinsics")
        folder = self.project_dir / "calibration" / kind
        if not folder.exists():
            return "mp4"
        files = sorted(path for path in folder.rglob("*") if path.is_file())
        if kind == "intrinsics":
            for path in files:
                suffix = path.suffix.lower()
                if suffix in IMAGE_EXTENSIONS:
                    return suffix.lstrip(".")
        for path in files:
            suffix = path.suffix.lower().lstrip(".")
            if suffix:
                return suffix
        return "mp4"

    def prepare_intrinsics_image_frames(self, overwrite: bool = False) -> dict[str, int]:
        if not pose2sim_intrinsics_video_extraction_bug_present():
            return {}

        base_dir = self.project_dir / "calibration" / "intrinsics"
        if not base_dir.exists():
            return {}

        prepared: dict[str, int] = {}
        for cam_dir in sorted(path for path in base_dir.iterdir() if path.is_dir()):
            if not overwrite and any(path.suffix.lower() in IMAGE_EXTENSIONS for path in cam_dir.iterdir() if path.is_file()):
                continue
            generated_count = 0
            video_files = sorted(path for path in cam_dir.iterdir() if path.suffix.lower() in VIDEO_EXTENSIONS)
            for video_file in video_files:
                frames = extract_calibration_video_frames(
                    video_file,
                    cam_dir,
                    extract_every_N_sec=1,
                    overwrite=overwrite,
                )
                generated_count += len(frames)
            if generated_count:
                prepared[cam_dir.name] = generated_count
        return prepared

    def import_trial_videos(self, files: list[Path]) -> list[VideoInfo]:
        if not files:
            return []
        # Re-selecting this trial's complete working set would replace the
        # originals with normalized copies and encode each video a second time.
        current = self.project_dir / "videos"
        expected = [current / f"cam{i:02d}.mp4" for i in range(1, len(files) + 1)]
        if current.is_dir() and all(
            path.absolute() == target.absolute() for path, target in zip(files, expected)
        ):
            active = {p for p in current.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS}
            if active == set(expected):
                return [inspect_video(path) for path in expected]
        if (self.project_dir / TRIAL_RECORD).exists():
            raise ValueError(f"试次「{self.name}」已有机位记录。请在 MotionLab 的「视频 → 核对录像与机位」中添加或修正。")
        self.create()
        infos: list[VideoInfo] = []
        with tempfile.TemporaryDirectory(dir=self.project_dir, prefix=".import-") as tmp:
            stage = Path(tmp)
            raw = stage / "source" / "videos"
            active = stage / "videos"
            raw.mkdir(parents=True)
            active.mkdir()
            for index, file_path in enumerate(files, start=1):
                cam = f"cam{index:02d}"
                source = raw / f"{cam}{file_path.suffix.lower()}"
                shutil.copy2(file_path, source)
                output = active / f"{cam}.mp4"
                info_before = inspect_video(source)
                info_after = normalize_video(source, output)
                infos.append(replace(info_after, rotation=info_before.rotation,
                                     path=self.project_dir / "videos" / output.name))
            (raw / ".imported").touch()
            self.publish_videos(stage)
        return infos

    def publish_videos(self, stage: Path) -> None:
        """Exchange the whole import, including its original files and assignment record."""
        archive = self.project_dir / "source/_archive" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        moves = []
        try:
            for relative in (Path("source/videos"), Path("videos")):
                target = self.project_dir / relative
                if target.exists():
                    backup = (archive if any(target.iterdir()) else stage / "previous") / relative
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    target.rename(backup)
                    moves.append((backup, target))
                (stage / relative).rename(target)
                moves.append((target, stage / relative))
        except OSError:
            for src, dest in reversed(moves):
                src.rename(dest)
            raise

    def import_intrinsics(self, files: list[Path]) -> list[Path]:
        return self._import_calibration_media("intrinsics", files)

    def import_extrinsics(self, files: list[Path]) -> list[Path]:
        return self._import_calibration_media("extrinsics", files)

    def _import_calibration_media(self, kind: str, files: list[Path]) -> list[Path]:
        if not files:
            return []
        self.create()
        raw = self.project_dir / "source" / f"calibration_{kind}"
        active = self.project_dir / "calibration" / kind
        labels = active.parent / "Image_points.json"
        intrinsic = kind == "intrinsics"
        pre_extract = intrinsic and pose2sim_intrinsics_video_extraction_bug_present()
        outputs: list[Path] = []
        # Pose2Sim reuses any matching PNG. Publish a complete set only after all cameras succeed.
        with tempfile.TemporaryDirectory(dir=raw.parent) as temp:
            stage = Path(temp)
            (stage / raw.name).mkdir()
            (stage / kind).mkdir()
            for index, file_path in enumerate(files, start=1):
                cam = f"cam{index:02d}"
                suffix = file_path.suffix.lower()
                source = stage / raw.name / f"{cam}{suffix}"
                shutil.copy2(file_path, source)
                stem = Path(cam) / f"{cam}_intrinsics" if intrinsic else Path(cam)
                relative = stem.with_suffix(suffix if suffix in IMAGE_EXTENSIONS else ".mp4")
                output = stage / kind / relative
                output.parent.mkdir(exist_ok=True)
                if suffix in IMAGE_EXTENSIONS:
                    shutil.copy2(source, output)
                else:
                    normalize_video(source, output)
                    if pre_extract:
                        extract_calibration_video_frames(output, output.parent, extract_every_N_sec=1, overwrite=True)
                outputs.append(active / relative)
            (stage / raw.name / ".imported").touch()
            targets = [raw, active]
            if labels.is_file():
                data = json.loads(labels.read_text(encoding="utf-8-sig"))
                if data.get(kind):
                    data[kind] = []
                    (stage / labels.name).write_text(json.dumps(data, indent=2), encoding="utf-8")
                    targets.append(labels)
            archive = raw.parent / "_archive" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            moves = []
            try:
                for target in targets:
                    if target.is_dir() and not any(target.iterdir()):
                        backup = stage / f"empty_{target.name}"
                    else:
                        archive.mkdir(parents=True, exist_ok=True)
                        backup = archive / target.name
                    target.rename(backup)
                    moves.append((backup, target))
                    replacement = stage / target.name
                    replacement.rename(target)
                    moves.append((target, replacement))
            except OSError:
                for src, dest in reversed(moves):
                    src.rename(dest)
                raise
        return outputs

    def import_external_calibration(self, files: list[Path]) -> list[Path]:
        self.create()
        outputs: list[Path] = []
        calibration_dir = self.project_dir / "calibration"
        calibration_dir.mkdir(parents=True, exist_ok=True)
        for file_path in files:
            target = calibration_dir / file_path.name
            shutil.copy2(file_path, target)
            outputs.append(target)
        return outputs

    def caliscope_workspace(self) -> Path:
        self.create()
        return ensure_caliscope_workspace(self.project_dir)

    def prepare_caliscope_workspace(self) -> CaliscopeWorkspacePrepResult:
        self.create()
        return prepare_caliscope_workspace(self.project_dir)

    def trial_video_count(self) -> int:
        folder = self.project_dir / "videos"
        if not folder.exists():
            return 0
        return len([path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".mp4"])

    def import_caliscope_calibration(self, settings: PipelineSettings) -> CaliscopeImportResult:
        self.create()
        workspace_dir = self.caliscope_workspace()
        source_path = find_caliscope_export(workspace_dir)
        validation = validate_caliscope_export(source_path, expected_camera_count=self.trial_video_count() or None)
        target_path, archived_path = copy_caliscope_export_to_pose2sim(source_path, self.project_dir)
        converted_settings = replace(
            settings,
            calibration_mode="convert",
            external_calibration_format="caliscope",
        )
        config_result = self.apply_settings_to_config(converted_settings)
        return CaliscopeImportResult(
            source_path=source_path,
            target_path=target_path,
            camera_count=validation.camera_count,
            config_path=config_result.path,
            config_changed=config_result.changed,
            archived_calibration_path=archived_path,
            config_backup_path=config_result.backup_path,
        )

    def analysis_inputs_newer_than_outputs(self, *, ignore_video_times: bool = False) -> bool:
        status = self.status()
        if not status.mot_files:
            return False
        newest_result_time = max(path.stat().st_mtime for path in status.mot_files if path.exists())
        input_paths = [self.project_dir / "Config.toml"]
        for trial in {path.parent.parent for path in status.mot_files}:
            video_dir = trial / "videos"
            if not ignore_video_times and video_dir.is_dir():
                input_paths.extend(p for p in video_dir.iterdir() if p.suffix.lower() in VIDEO_EXTENSIONS)
            if not ignore_video_times:
                input_paths.append(trial / "source" / "videos" / ".imported")
        if status.calibration_type != "convert":
            input_paths.extend((self.project_dir / "source").glob("calibration_*/.imported"))
        calibration_dir = self.project_dir / "calibration"
        if calibration_dir.exists():
            input_paths.extend(path for path in calibration_dir.glob("*.toml") if path.is_file())
        return any(path.exists() and path.stat().st_mtime > newest_result_time for path in input_paths)

    def require_unreviewed_analysis(self) -> None:
        """Only revision-aware runs may process edited 2D inputs."""
        # Pose2Sim can recurse below the immediate trial children. Check for
        # both editor markers without importing the Qt editor in the Tk app.
        for source in self.project_dir.rglob("source"):
            if any((source / marker).is_file() for marker in ("pose_editor.json", "pose_editor.pending")):
                raise ValueError(
                    f"试次「{source.parent.name}」含手工校对记录。已停止重新识别，以保留手工点。"
                    "请在 MotionLab 中单独打开该校对版，从「分析」继续。"
                )

    def clear_analysis_results(self) -> list[Path]:
        self.require_unreviewed_analysis()
        removed: list[Path] = []
        for dirname in ANALYSIS_RESULT_DIRS:
            target = assert_under_workspace(self.project_dir / dirname)
            if target.exists():
                shutil.rmtree(target)
                removed.append(target)
        for filename in ANALYSIS_RESULT_FILES:
            target = assert_under_workspace(self.project_dir / filename)
            if target.exists():
                target.unlink()
                removed.append(target)
        if self.output_dir.exists():
            target = assert_under_workspace(self.output_dir)
            for item in target.iterdir():
                if item.name.lower() in {"forcepose", "metrics", "captures"}:
                    continue
                assert_under_workspace(item)
                if item.is_dir() and not item.is_symlink():
                    shutil.rmtree(item)
                else:
                    item.unlink()
                removed.append(item)
            if not any(target.iterdir()):
                target.rmdir()
        return removed


def list_projects() -> list[str]:
    from .project_folders import projects

    ensure_workspace()
    return projects()
