"""Desktop project operations. Keep working files separate from saved results."""

from __future__ import annotations

from datetime import datetime
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import tempfile

import toml

from .paths import WORKSPACE_ROOT, assert_under_workspace, sanitize_project_name
from .workspace import ANALYSIS_RESULT_DIRS, ANALYSIS_RESULT_FILES, ProjectWorkspace, VIDEO_EXTENSIONS


def videos(trial: Path) -> list[Path]:
    folder = trial / "videos"
    return sorted(p for p in folder.glob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def trial_dirs(project: Path) -> list[Path]:
    trials = [project] if videos(project) or (project / "kinematics").exists() else []
    for path in sorted(project.glob("*")):
        if path.name.startswith(".") or path.name in {
            "source",
            "calibration",
            "caliscope_workspace",
            "forcepose",
        }:
            continue
        if path.is_dir() and (videos(path) or (path / "kinematics").exists() or (path / "pose-3d").exists()):
            trials.append(path)
    return trials or [project]


def fresh(name: str) -> ProjectWorkspace:
    if name != sanitize_project_name(name):
        raise ValueError("项目名称有不受支持的字符或结尾空格。")
    w = ProjectWorkspace(name)
    if w.project_dir.exists() or w.output_dir.exists():
        raise FileExistsError(f"已存在同名项目或结果，请换一个名称。\n{w.name}")
    return w


def copy_project(name: str, source: Path, *, demo: bool = False) -> ProjectWorkspace:
    w = fresh(name)
    if source.resolve() in w.project_dir.resolve().parents:
        raise ValueError("无法将目录复制到其自身。")
    if not (source / "Config.toml").is_file() and not videos(source):
        raise ValueError("请选择包含 Config.toml 或 videos 的项目文件夹。")
    with tempfile.TemporaryDirectory(dir=WORKSPACE_ROOT) as tmp:
        new = Path(tmp) / "trial"
        shutil.copytree(source, new)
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
        new.rename(w.project_dir)
    return w


def demo_project(name="MotionLab_Demo"):
    source = Path(find_spec("Pose2Sim").origin).parent / "Demo_SinglePerson"
    return copy_project(name, source, demo=True)


def new_trial(src: ProjectWorkspace, name: str, reuse: bool) -> ProjectWorkspace:
    """A sibling trial is also readable by the original single-project pipeline."""
    out = fresh(name)
    if src.status().is_batch:
        raise ValueError("请在批处理项目之外新建单次测试。")
    with tempfile.TemporaryDirectory(dir=WORKSPACE_ROOT) as tmp:
        folder = Path(tmp) / "trial"
        folder.mkdir()
        config_path = src.project_dir / "Config.toml"
        if config_path.exists():
            cfg = toml.load(config_path)
            cfg.setdefault("project", {}).update(project_dir=str(out.project_dir), frame_range="auto")
            cfg.setdefault("synchronization", {})["approx_time_maxspeed"] = "auto"
            if reuse:
                if src.status().calibration_pending:
                    raise ValueError("校准资料正在等待重新计算，请先完成校准。")
                calibs = list((src.project_dir / "calibration").glob("*.toml"))
                if not calibs:
                    raise ValueError("尚无可复用的相机校准。")
                cal = max(calibs, key=lambda f: f.stat().st_mtime_ns)
                (folder / "calibration").mkdir()
                shutil.copy2(cal, folder / "calibration" / cal.name)
                cfg["calibration"]["calibration_type"] = "convert"
                cfg["calibration"].setdefault("convert", {})["convert_from"] = "anipose"
            (folder / "Config.toml").write_text(toml.dumps(cfg), encoding="utf-8")
        folder.rename(out.project_dir)
    return out


def signature(project: Path) -> dict:
    paths = set()
    for trial in [project, *trial_dirs(project)]:
        paths.update(videos(trial))
        paths.update((trial / "calibration").glob("*.toml"))
        paths.add(trial / "Config.toml")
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
    if w.analysis_inputs_newer_than_outputs() or w.status().calibration_pending:
        return True
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        return saved.pop("@skip_sync", False) != skip_sync or saved != signature(w.project_dir)
    return skip_sync


def remember_inputs(w: ProjectWorkspace, skip_sync: bool = False):
    path = w.project_dir / "source/motionlab_inputs.json"
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps({**signature(w.project_dir), "@skip_sync": skip_sync}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def archive_results(w: ProjectWorkspace) -> Path:
    """Move previous results out of Pose2Sim's recursive trial search, leaving source intact."""
    root = assert_under_workspace(
        WORKSPACE_ROOT / ".lab/history" / w.name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    paths = [
        trial / n for trial in trial_dirs(w.project_dir) for n in ANALYSIS_RESULT_DIRS + ANALYSIS_RESULT_FILES
    ]
    paths.extend(p for p in w.output_dir.glob("*") if p.name not in {"forcepose", "captures", "metrics"})
    paths.append(w.project_dir / "source/motionlab_inputs.json")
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
