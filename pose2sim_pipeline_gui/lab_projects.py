"""Desktop project operations. Keep working files separate from saved results."""

from __future__ import annotations

from datetime import datetime
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import tempfile
import time

import toml

from .paths import WORKSPACE_ROOT, assert_under_workspace
from .workspace import ANALYSIS_RESULT_DIRS, ANALYSIS_RESULT_FILES, ProjectWorkspace, TRIAL_RECORD, VIDEO_EXTENSIONS


def videos(trial: Path) -> list[Path]:
    folder = trial / "videos"
    return sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def trial_dirs(project: Path) -> list[Path]:
    trials = [project] if videos(project) or (project / "kinematics").exists() or (project / TRIAL_RECORD).is_file() else []
    for path in sorted(project.glob("*")):
        if path.name.startswith(".") or path.name in {
            "source",
            "calibration",
            "caliscope_workspace",
            "forcepose",
        }:
            continue
        if path.is_dir() and (videos(path) or (path / TRIAL_RECORD).is_file()
                              or (path / "kinematics").exists() or (path / "pose-3d").exists()):
            trials.append(path)
    return trials or [project]


def fresh(name: str) -> ProjectWorkspace:
    from .project_folders import available

    available(name)
    return ProjectWorkspace(name)


def _publish_project(staged: Path, target: Path) -> None:
    """A newly copied directory can briefly be locked on Windows."""
    target.parent.mkdir(exist_ok=True, parents=True)
    delays = (.05, .1, .2, .4, .8)
    for attempt in range(len(delays) + 1):
        if target.exists():
            raise FileExistsError(f"已存在同名项目，请换一个名称。\n{target.name}")
        try:
            staged.rename(target)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == len(delays):
                raise
            time.sleep(delays[attempt])


def copy_project(name: str, source: Path, *, demo: bool = False, single: bool = False) -> ProjectWorkspace:
    from .trial_group import _copy_tree, copy_group

    w = fresh(name)
    source = source.resolve()
    if source in w.project_dir.resolve().parents:
        raise ValueError("无法将目录复制到其自身。")
    if not demo and copy_group(w, source, single=single):
        return w
    if not (source / "Config.toml").is_file() and not videos(source) and not (source / TRIAL_RECORD).is_file():
        raise ValueError("请选择包含配置、机位记录或工作录像的项目文件夹。")
    with tempfile.TemporaryDirectory(dir=WORKSPACE_ROOT) as tmp:
        new = Path(tmp) / "trial"
        _copy_tree(source, new)
        path = new / "Config.toml"
        if path.exists():
            config = toml.load(path)
            config.setdefault("project", {})["project_dir"] = str(w.project_dir)
            if demo:
                for area, keys in {
                    "pose": ["display_detection", "run_pose_editor", "blur_faces"],
                    "synchronization": ["synchronization_gui", "display_sync_plots"],
                    "filtering": ["display_figures"],
                    "kinematics": ["make_bvh"],
                }.items():
                    for key in keys:
                        config[area][key] = False
                config["pose"]["parallel_workers_pose"] = 1
                config["kinematics"]["parallel_workers_kinematics"] = 1
            path.write_text(toml.dumps(config), encoding="utf-8")
        _publish_project(new, w.project_dir)
    return w


def demo_project(name="MotionLab_Demo"):
    source = Path(find_spec("Pose2Sim").origin).parent / "Demo_SinglePerson"
    return copy_project(name, source, demo=True)


def latest_calibration(directory: Path, *, for_reuse=False) -> Path | None:
    files = [file for file in (directory / "calibration").glob("*.toml") if file.is_file()]
    current = max(files, key=lambda file: file.stat().st_mtime_ns, default=None)
    if for_reuse and current:
        if current.resolve() != current:
            raise ValueError("校准文件指向其他位置，请重新选择本次使用的相机参数。")
        if sum(p.stat().st_mtime_ns == current.stat().st_mtime_ns for p in files) > 1:
            raise ValueError("有多份同一时间的校准文件，请在校准页选择本次使用的参数。")
    return current if current and current.resolve() == current else None


def copy_calibration(cal: Path, target: Path):
    """Keep the review evidence attached when a calibration is reused in another trial."""
    relative = Path("source/calibration_reviews") / cal.with_suffix(".json").name
    proof = cal.parent.parent / relative
    if proof.is_file():
        if proof.resolve() != proof or json.loads(proof.read_text(encoding="utf-8")).get(
                "parameters_sha256") != hashlib.sha256(cal.read_bytes()).hexdigest():
            raise ValueError("标定记录不匹配，请核对原试次相机参数。")
        (target / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(proof, target / relative)
    elif cal.name.startswith("Calib_MotionLab_"):
        raise ValueError("缺少标定复核记录，请在校准页重新核对。")
    shutil.copy2(cal, target / "calibration" / cal.name)


def new_trial(src: ProjectWorkspace, name: str, reuse: bool, *, prepare=None) -> ProjectWorkspace:
    """A sibling trial is also readable by the original single-project pipeline."""
    out = fresh(name)
    if src.status().is_batch:
        raise ValueError("请在批处理项目之外新建单次测试。")
    with tempfile.TemporaryDirectory(dir=WORKSPACE_ROOT) as tmp:
        folder = Path(tmp) / "trial"
        folder.mkdir()
        if reuse:
            if src.status().calibration_pending:
                raise ValueError("校准资料正在等待重新计算，请先完成校准。")
            cal = latest_calibration(src.project_dir, for_reuse=True)
            if not cal:
                raise ValueError("尚无可复用的相机校准。")
            (folder / "calibration").mkdir()
            copy_calibration(cal, folder)
        config_path = src.project_dir / "Config.toml"
        if config_path.exists():
            cfg = toml.load(config_path)
            cfg.setdefault("project", {}).update(project_dir=str(out.project_dir), frame_range="auto")
            cfg.setdefault("synchronization", {})["approx_time_maxspeed"] = "auto"
            if reuse:
                cfg.setdefault("calibration", {})["calibration_type"] = "convert"
                cfg["calibration"].setdefault("convert", {})["convert_from"] = "anipose"
            (folder / "Config.toml").write_text(toml.dumps(cfg), encoding="utf-8")
        if prepare:
            prepare(folder)
        _publish_project(folder, out.project_dir)
    return out


def included_trials(project: Path):
    """Respect the effective Pose2Sim skip list in processing and input signatures."""
    from .project_state import inspect_project

    status = inspect_project(project)
    if not status.is_batch:
        return [Path(".")]
    base = toml.load(project / "Config.toml").get("project", {})
    trials = []
    for name in status.trial_names:
        config = project / name / "Config.toml"
        if not config.is_file():
            raise ValueError(f"批处理试次 {name} 缺少 Config.toml，未修改已有分析。")
        settings = toml.load(config).get("project", {})
        if name not in settings.get("exclude_from_batch", base.get("exclude_from_batch", [])):
            trials.append(Path(name))
    if not trials:
        raise ValueError("没有可运行的批处理试次。")
    return trials


def signature(project: Path) -> dict:
    paths = set()
    for trial in {project, *(project / t for t in included_trials(project))}:
        paths.update(videos(trial))
        paths.update((trial / "calibration").glob("*.toml"))
        paths.add(trial / "Config.toml")
        paths.add(trial / "source/analysis_time.json")
        subframe = trial / "source/subframe.json"
        if subframe.exists():
            paths.add(subframe)
            paths.update((trial / "pose-associated").glob("*/*.json"))
        # In a reviewed trial the 2D files are inputs, including their
        # camera/frame correspondence, not disposable detection results.
        review = trial / "source/pose_editor.json"
        if review.is_file():
            paths.add(review)
            # Synchronization and association are generated during a raw
            # review run. Only the original detections are inputs there.
            raw = json.loads(review.read_text(encoding="utf-8")).get("input_layer") == "pose"
            for layer in (("pose",) if raw else ("pose", "pose-sync", "pose-associated")):
                paths.update((trial / layer).glob("*/*.json"))
    record = {}
    for p in sorted(paths):
        if p.is_file():
            digest = hashlib.sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                    digest.update(block)
            record[p.relative_to(project).as_posix()] = digest.hexdigest()
    return record


def inputs_changed(w: ProjectWorkspace, skip_sync: bool = False) -> bool:
    path = w.project_dir / "source/motionlab_inputs.json"
    if w.analysis_inputs_newer_than_outputs(ignore_video_times=path.is_file()) or w.status().calibration_pending:
        return True
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved.pop("@skip_sync", False) != skip_sync or saved != signature(w.project_dir)
    return skip_sync or (w.project_dir / "source/pose_editor.json").is_file()


def remember_inputs(w: ProjectWorkspace, skip_sync: bool = False, *, verified=None):
    path = w.project_dir / "source/motionlab_inputs.json"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    inputs = signature(w.project_dir) if verified is None else verified
    tmp.write_text(
        json.dumps({**inputs, "@skip_sync": skip_sync}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def archive_results(w: ProjectWorkspace, *, preserve=(), before_move=None) -> Path:
    """Move previous results out of Pose2Sim's recursive trial search, leaving source intact."""
    root = assert_under_workspace(
        WORKSPACE_ROOT / ".lab/history" / w.name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    paths = [
        trial / n
        for trial in trial_dirs(w.project_dir)
        for n in ANALYSIS_RESULT_DIRS + ANALYSIS_RESULT_FILES
        if n not in preserve
    ]
    paths.extend(p for p in w.output_dir.glob("*") if p.name not in {"forcepose", "captures", "metrics"})
    paths.append(w.project_dir / "source/motionlab_inputs.json")
    if before_move:
        before_move(root)
    moves = []
    try:
        for src in paths:
            if not src.exists():
                continue
            dst = root / assert_under_workspace(src).relative_to(WORKSPACE_ROOT)
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
            moves.append((src, dst))
    except OSError:
        for src, dst in reversed(moves):
            dst.rename(src)
        raise
    return root
