"""Run a time-alignment comparison in a new workspace. Publish only finished trials."""
from __future__ import annotations

from copy import copy
from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile

from . import paths
from .analysis_run import _exclusive, _identity, _check_results, _fix_references, _safe, _watch, _Plan
from .analysis_time import MAP, verify_timeline
from .lab_projects import fresh, _publish_project, copy_calibration, signature, remember_inputs, videos


RECORD = "source/subframe.json"
STEPS = ["triangulation", "filtering", "markerAugmentation", "kinematics", "reports"]


def _check(runner):
    if runner.cancelled:
        raise InterruptedError("已停止对齐。")


def _observations(root):
    return {p: _identity(p) for name in ("pose", "pose-associated")
            for p in (root / name).glob("*/*.json")}


def _duplicate(source, dest, runner, *, child=False):
    _check(runner)
    if child:
        paths.reject_link(source)
    else:
        paths.workspace_path(source)
    if source.is_dir():
        dest.mkdir(parents=True, exist_ok=True)
        for item in source.iterdir():
            _duplicate(item, dest / item.name, runner, child=True)
    else:
        dest.parent.mkdir(exist_ok=True, parents=True)
        with source.open("rb") as src, dest.open("xb") as out:
            for data in iter(lambda: src.read(4 * 1024**2), b""):
                _check(runner)
                out.write(data)
        shutil.copystat(source, dest)


def _inputs(w):
    from .analysis_inputs import check_calibration
    from .trial_group import calibration_changed
    from .subframe import eligibility

    root = w.project_dir
    eligible, problem = eligibility(root)
    if not eligible:
        raise ValueError(problem)
    status = w.status()
    if status.is_batch or not status.has_kinematics or not status.has_config:
        raise ValueError("请先完成单个试次的识别和人物匹配。")
    if status.calibration_pending or calibration_changed(root):
        raise ValueError("机位或标定有变动，请先完成常规分析。")
    cal = check_calibration(root, videos(root))
    before = signature(root)
    manifest = root / "source/motionlab_inputs.json"
    if manifest.exists():
        prior = json.loads(paths.workspace_path(manifest).read_text(encoding="utf-8"))
        if prior != {**before, "@skip_sync": True}:
            raise ValueError("已保存的分析与当前输入不一致。请先按当前设置重新分析。")
    return before, cal


def _publish_new(target, staged):
    """Both destinations must be new. Move results back if the second rename fails."""
    from .project_folders import available
    available(target.name)
    _publish_project(staged.output_dir, target.output_dir)
    identity = _identity(target.output_dir)
    try:
        _publish_project(staged.project_dir, target.project_dir)
    except BaseException:
        if _identity(target.output_dir) == identity:
            _publish_project(target.output_dir, staged.output_dir)
        raise


def run_trial(workspace, runner, log, strategy):
    """The original settings, video, timeline, points and results remain untouched."""
    from .config_adapter import load_config, config_text
    from .subframe import apply_subframe

    root = workspace.project_dir
    if strategy not in ("auto", "linear"):
        raise ValueError("请重新选择对齐方法。")
    _check(runner)
    with _exclusive(workspace) as runs:
        log("正在核对已保存的分析、录像和标定…")
        before, cal = _inputs(workspace)
        watch = _Plan([Path(".")], True, False, None)
        watched = _watch(workspace, watch)
        poses = _observations(root)
        required = sum(v.stat().st_size for v in videos(root)) + sum(v[-1] for v in poses.values() if v)
        if shutil.disk_usage(root).free < required + 64*1024**2:
            raise ValueError("工作区空间不足，无法另存对齐结果。原分析保持不变。")
        stamp = datetime.now().strftime("%m%d_%H%M%S_%f")
        method = "自动对齐" if strategy == "auto" else "线性插值"
        name = root.with_name(f"{root.name[:32]}_{method}_{stamp}").relative_to(paths.PROJECTS_DIR).as_posix()
        target = fresh(name)
        with _exclusive(target), tempfile.TemporaryDirectory(dir=runs) as temp:
            stage = _safe(Path(temp))
            staged = copy(target)
            new = staged.project_dir = stage / "projects" / name
            staged.output_dir = stage / "outputs" / name
            log("正在复制工作录像和已匹配的关键点…")
            for component in ("Config.toml", MAP, "pose", "pose-associated"):
                _duplicate(root / component, new / component, runner)
            for video in videos(root):
                _duplicate(video, new / "videos" / video.name, runner)
            (new / "calibration").mkdir()
            copy_calibration(cal, new)
            _check(runner)
            log("正在按各机位原始帧时间核对关键点…")
            evidence = apply_subframe(root, new, source_name=workspace.name, strategy=strategy,
                                      log=log, stopped=lambda: runner.cancelled)
            _check(runner)
            count = evidence["summary"]["estimated"]
            if count <= 0:
                raise ValueError("没有可插值的点位，已保留原帧配对。")
            config = load_config(new / "Config.toml")
            config.setdefault("project", {})["project_dir"] = str(target.project_dir)
            (new / "Config.toml").write_text(config_text(config), encoding="utf-8")
            log(f"已估计 {count} 个关键点，正在重新计算三维轨迹和关节角…")
            prior = runner.workspace_root
            runner.workspace_root = stage
            try:
                result = runner.run_steps(new, STEPS.copy(), True, log)
            finally:
                runner.workspace_root = prior
            _check(runner)
            if not result.ok:
                raise ValueError(result.error_summary or "未能完成对齐，原分析保持不变。")
            _check_results(staged, [Path(".")], check_pose=False)
            _fix_references(stage)
            verify_timeline(new)
            if (signature(root) != before or _observations(root) != poses
                    or _watch(workspace, watch) != watched):
                raise ValueError("对齐期间原试次发生变化，请重新核对。")
            remember_inputs(staged, True)
            _check(runner)
            _publish_new(target, staged)
    return target


def base_workspace(w):
    from .subframe import read_summary
    from .trial_recordings import _digest
    from .workspace import ProjectWorkspace

    header = read_summary(w.project_dir)
    if header is None:
        return w
    base = ProjectWorkspace(header["source"])
    path = paths.workspace_path(base.project_dir / MAP)
    if (base.name == w.name or not path.is_file() or (base.project_dir / RECORD).exists()
            or _digest(path) != header["timeline_sha256"]):
        raise ValueError("原分析已移动或同步记录已变更，请从项目列表打开对应试次。")
    return base
