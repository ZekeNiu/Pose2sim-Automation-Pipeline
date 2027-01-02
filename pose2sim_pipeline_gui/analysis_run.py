"""Run MotionLab's desktop pipeline in a private workspace, publish on success.

Pose2Sim writes in-place, including during calibration. Only the worker sees
the temporary workspace. The desktop's active results are untouched until the
short, journalled exchange at the end of a complete run.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from copy import copy
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from xml.sax.saxutils import escape

import toml

from . import paths
from .lab_projects import included_trials, inputs_changed, remember_inputs, signature, videos
from .workspace import ANALYSIS_RESULT_DIRS, ANALYSIS_RESULT_FILES, ConfigPreviewResult

_RESULTS = (*ANALYSIS_RESULT_DIRS, *ANALYSIS_RESULT_FILES)
_MANIFEST = "source/motionlab_inputs.json"


def _safe(path):
    if paths.assert_under_workspace(path) != path:
        raise ValueError(f"分析目录指向其他位置，已停止写入。{path}")
    return path


def _runs(w):
    root = paths.WORKSPACE_ROOT
    if w.project_dir != root / "projects" / w.name or w.output_dir != root / "outputs" / w.name:
        raise ValueError("项目或输出目录已改变，请重新打开。")
    _safe(w.project_dir)
    _safe(w.output_dir)
    key = hashlib.sha256(w.name.casefold().encode()).hexdigest()[:16]
    return _safe(root / ".lab/runs" / key)


@contextmanager
def _exclusive(w):
    from PySide6.QtCore import QLockFile

    runs = _runs(w)
    runs.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(runs / "analysis.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise ValueError("该项目已有分析正在运行，请等待完成或先取消任务。")
    try:
        for pending in sorted(runs.glob("*/pending.json")):
            stage = _safe(pending.parent)
            _rollback(w, stage)
            # A directory returned from the public project may contain edits
            # made between a crash and this restart. Retain this one exception
            # to automatic cleanup alongside the other history snapshots.
            saved = _history(w, stage).with_name(stage.name + "_interrupted")
            saved.parent.mkdir(exist_ok=True, parents=True)
            stage.rename(_safe(saved))
        yield runs
    finally:
        lock.unlock()


def recover_analysis(w):
    """Repair an interrupted exchange before the desktop loads this project."""
    if next(_runs(w).glob("*/pending.json"), None):
        with _exclusive(w):
            pass


def _identity(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return [stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size]


def _history(w, stage):
    if stage.parent != _runs(w) or not re.fullmatch(r"\d{8}_\d{6}_\d{6}", stage.name):
        raise ValueError("分析记录中的暂存位置异常。")
    return _safe(paths.WORKSPACE_ROOT / ".lab/history" / w.name / stage.name)


def _locations(w, stage, history, relative):
    key = Path(relative)
    if key.anchor or ".." in key.parts or ":" in relative or len(key.parts) < 3:
        raise ValueError("分析记录的目标超出当前项目。")
    depth = 1 + len(Path(w.name).parts)
    if len(key.parts) <= depth:
        raise ValueError("分析记录的目标超出当前项目。")
    prefix, target = Path(*key.parts[:depth]), Path(*key.parts[depth:])
    if prefix == Path("projects", w.name):
        allowed = (
            target.as_posix() in {
                _MANIFEST, "source/videos", "source/motionlab_trial.json",
                "source/pose_editor.json", "source/pose_editor.pending", "videos", "forcepose",
            }
            # A phone upload adds only the missing original(s). The journal can
            # restore the assignment without archiving unchanged, large videos.
            or re.fullmatch(r"source/videos/(?:cam[0-9]{2}\.mp4|recordings\.json|\.imported)",
                            target.as_posix())
            or (len(target.parts) == 1 and (
                target.name in (*_RESULTS, "Config.toml", "calibration")
                or re.fullmatch(r"Config\.backup_\d{8}_\d{6}_\d{6}\.toml", target.name)
            ))
            or (len(target.parts) == 2 and target.name in _RESULTS
                and target.parts[0].lower() not in {"videos", "source", "calibration", "forcepose"})
        )
    else:
        allowed = (prefix == Path("outputs", w.name) and len(target.parts) <= 3
                   and (target == Path("forcepose") or target.parts[0].lower() not in {"metrics", "captures", "forcepose"}))
    if not allowed:
        raise ValueError("分析记录的目标超出当前项目的结果范围。")
    return tuple(_safe(base / key) for base in (paths.WORKSPACE_ROOT, stage, history))


def _move(src, dest, expected):
    if _identity(src) != expected or dest.exists():
        raise ValueError(f"切换期间文件已改变，已暂停并保留备份。{src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    src.rename(dest)


def _rollback(w, stage):
    # Moves are reversible even if interrupted between the two renames, or
    # during recovery itself. Never overwrite an independently replaced file.
    pending = _safe(stage / "pending.json")
    history = _history(w, stage)
    plan = json.loads(pending.read_text(encoding="utf-8"))
    errors = []
    for relative, old, new in reversed(plan):
        live, incoming, backup = _locations(w, stage, history, relative)
        # An unstarted target (or a previously rolled-back one) might have
        # changed independently. It must not block restoring earlier moves.
        if not backup.exists() and (not new or incoming.exists()):
            continue
        try:
            if new and not incoming.exists():
                _move(live, incoming, new)
            if old and backup.exists():
                _move(backup, live, old)
            if _identity(live) != old:
                errors.append(relative)
        except (ValueError, OSError):
            errors.append(relative)
    if errors:
        raise ValueError(f"无法自动还原 {errors[0]}。请关闭占用文件后重新打开项目。备份位于 {history}")
    pending.unlink()
    if history.is_dir():
        for parent, _, _ in os.walk(history, topdown=False):
            if not any(Path(parent).iterdir()):
                Path(parent).rmdir()


def _publish(w, stage, targets):
    history = _history(w, stage)
    plan = []
    for path in sorted(set(targets)):
        rel = path.relative_to(paths.WORKSPACE_ROOT).as_posix()
        live, incoming, backup = _locations(w, stage, history, rel)
        if backup.exists():
            raise ValueError("历史结果目录已存在，请稍后重试。")
        old, new = _identity(live), _identity(incoming)
        if old or new:
            plan.append((rel, old, new))

    # The journal must exist before any public filename disappears. Unlinking
    # it is the commit point. A later cancellation cannot undo this transaction.
    pending = stage / "pending.json"
    temp = stage / "plan.tmp"
    with temp.open("x", encoding="utf-8") as f:
        json.dump(plan, f)
        f.flush()
        os.fsync(f.fileno())
    temp.rename(pending)
    try:
        for relative, old, new in plan:
            live, incoming, backup = _locations(w, stage, history, relative)
            if old:
                _move(live, backup, old)
            if new:
                _move(incoming, live, new)
        pending.unlink()
    except Exception:
        _rollback(w, stage)
        raise
    return history


def _copy(src, dst):
    if not _safe(src).exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        # Do not follow directory junctions or symlinks out of the project.
        for child in src.iterdir():
            _copy(child, dst / child.name)
        dst.mkdir(exist_ok=True)
    else:
        shutil.copy2(src, dst)


@dataclass(frozen=True)
class _Plan:
    trials: list[Path]
    skip: bool
    reviewed: bool
    preview: ConfigPreviewResult | None
    steps: tuple[str, ...] = ()
    preserve: tuple[str, ...] = ()

    @property
    def reports_only(self):
        return self.steps == ("reports",)

    @property
    def calibration_only(self):
        return self.steps == ("calibration",)

    @property
    def calibrates(self):
        return "calibration" in self.steps or (not self.steps and not self.reviewed)

    @property
    def detects(self):
        return not self.reviewed and (not self.steps or "poseEstimation" in self.steps)


def _resume_steps(w, steps, skip):
    # A missing upstream stage invalidates all dependent downstream results.
    # Reuse inputs only, never the outputs of a step about to run.
    needed = set(steps)
    if needed == {"reports"}:
        return ("reports",), ()
    keep = []
    if "poseEstimation" not in needed:
        keep.append("pose")
        record = w.project_dir / _MANIFEST
        if record.exists() and inputs_changed(w, skip):
            raise ValueError("旧二维结果与当前项目输入不同，请使用完整分析。")
    else:
        needed.update(["synchronization", "personAssociation"])
    if skip:
        needed.discard("synchronization")
    elif "synchronization" not in needed:
        keep.append("pose-sync")
    if needed.intersection({"synchronization", "calibration"}):
        needed.add("personAssociation")
    if "personAssociation" not in needed:
        keep.append("pose-associated")
    else:
        needed.add("triangulation")
    if "triangulation" not in needed:
        keep.append("pose-3d")
    else:
        needed.update(["filtering", "kinematics"])
        if w.status().marker_augmentation_enabled:
            needed.add("markerAugmentation")
    order = ("calibration", "poseEstimation", "synchronization", "personAssociation",
             "triangulation", "filtering", "markerAugmentation", "kinematics", "reports")
    if "reports" not in needed or needed.difference(order):
        raise ValueError("无法识别缺失阶段，请重新检查项目。")
    return tuple(s for s in order if s in needed), tuple(keep)


def _plan(w, reviewed, skip, full, calibration_only, preview, steps):
    trials = included_trials(w.project_dir)
    from .analysis_time import synchronized
    if any((w.project_dir / rel / "source/subframe.json").exists() for rel in trials):
        if (calibration_only or full or preview or reviewed or tuple(steps) not in ((), ("reports",))
                or len(trials) != 1 or trials[0] != Path(".") or inputs_changed(w, True)):
            raise ValueError("请回到原分析调整参数或重新计算。已保留对齐结果。")
        return _Plan(trials, True, False, None, ("reports",))
    if synchronized(w.project_dir):
        skip = True
    if calibration_only:
        return _Plan(trials, False, False, preview, ("calibration",))
    preserve = ()
    if tuple(steps) == ("reports",):
        return _Plan(trials, skip, reviewed, None, ("reports",))
    if reviewed:
        info = json.loads((w.project_dir / "source/pose_editor.json").read_text(encoding="utf-8"))
        if info.get("trial") == w.project_dir.relative_to(paths.WORKSPACE_ROOT).as_posix():
            raise ValueError("校对来源与当前项目相同，请重新核对。")
        preserve = ("pose",)
        if info.get("input_layer") == "pose-associated":
            preserve = ("pose", "pose-sync", "pose-associated")
            skip = not (w.project_dir / "pose-sync").is_dir()
    if steps:
        if reviewed or preview or full:
            raise ValueError("请将补齐阶段与参数修改或校对分析分开运行。")
        steps, preserve = _resume_steps(w, steps, skip)
    elif not (full or preview) and all(
        next((w.project_dir / t / "kinematics").glob("*.mot"), None) for t in trials
    ) and not inputs_changed(w, skip):
        steps = ("reports",)
    plan = _Plan(trials, skip, reviewed, preview, steps, preserve)
    if not plan.reports_only:
        from .trial_group import MEMBER, info
        from .trial_recordings import RECORD, inspect_sheet, read_sheet

        if info(w).calibration_changed:
            raise ValueError("机位已变动。请先重新校准，再计算三维结果。")

        for rel in trials:
            trial = w.project_dir / rel
            if (trial / RECORD).exists() or (trial / MEMBER).exists():
                sheet = read_sheet(trial)
                if not sheet.trial_id:
                    continue  # A legacy take may have a note but no assignment ledger.
                status = inspect_sheet(trial, sheet, verify=True)
                if not status.ready:
                    raise ValueError(f"试次「{trial.name}」请先在视频页核对录像与机位。\n" + "\n".join(status.issues))
    if plan.detects or (reviewed and not plan.reports_only):
        for rel in trials:
            if len(videos(w.project_dir / rel)) < 2:
                raise ValueError(f"试次 {(w.project_dir / rel).name} 不足两个机位，已保留上次分析结果。")
    if not plan.reports_only and not w.status().is_batch:
        from .analysis_time import capture_record, verify_timeline
        from .lab_projects import latest_calibration
        from .project_state import calibration_import_pending

        root = w.project_dir
        cal = latest_calibration(root, for_reuse=True)
        pending = calibration_import_pending(root)
        if not cal:
            if not w.status().has_calibration_source:
                raise ValueError("请先在「校准」导入相机参数，或核对内外参标定资料。")
        elif plan.calibrates and not pending:
            # Use the exact, active TOML. A default 'calculate' setting must
            # never reopen upstream point pickers or require old board videos.
            from .pipeline_cli import DEFAULT_STEPS
            plan = _Plan(trials, skip, reviewed, preview,
                         tuple(s for s in (steps or DEFAULT_STEPS) if s != "calibration"), preserve)
        verify_timeline(root)
        if capture_record(root):
            raise ValueError("请先通过「视频同步」核对原片时间。")
    return plan


def _prepare(w, staged, plan):
    for rel in set([Path("."), *plan.trials]):
        source = w.project_dir / rel
        target = staged.project_dir / rel
        keep = ["Config.toml", "calibration", "source/analysis_time.json", "source/subframe.json", "source/calibration_reviews",
                "source/videos/recordings.json"]
        keep.extend(p.relative_to(source) for p in (source / "source").glob("calibration_*/.imported"))
        if not plan.calibration_only:
            keep.append("videos")
            if plan.reviewed:
                keep.append("source/pose_editor.json")
            if plan.reports_only:
                keep.extend((*_RESULTS, _MANIFEST))
            else:
                keep.extend(plan.preserve)
                if not (plan.detects or plan.reviewed):
                    keep.append(_MANIFEST)
        for name in keep:
            _copy(source / name, target / name)
        if plan.reports_only:
            from .video_provenance import copy_replay_cache

            for video in videos(source):
                copy_replay_cache(video, target / "videos" / video.name,
                                  staged.project_dir.parents[len(Path(staged.name).parts)])
    if plan.preview:
        from .config_adapter import config_text, load_config

        config = staged.project_dir / "Config.toml"
        if (config_text(load_config(config)) if config.exists() else "") != plan.preview.existing_text:
            raise ValueError("已保存的参数发生变化，请重新核对配置。")
        config.parent.mkdir(exist_ok=True, parents=True)
        staged.backup_config()
        config.write_text(plan.preview.merged_text, encoding="utf-8")
    if plan.calibrates:
        staged.prepare_intrinsics_image_frames(overwrite=False)


def _check_frames(trial, frame_range):
    from .live_sources import _pose_files

    for video in videos(trial):
        records = _pose_files(trial / "pose" / (video.stem + "_json"))
        if not records or len(records) != max(records) - min(records) + 1:
            raise ValueError(f"试次 {trial.name} 的 {video.stem} 二维检测记录不完整。")
        start, stop = (frame_range if isinstance(frame_range, list) and len(frame_range) == 2
                       else (0, None))
        observed_end = max(records) + 1
        if stop != observed_end:
            import cv2

            cap = cv2.VideoCapture(str(video))
            try:
                advertised = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                # A container can estimate length incorrectly. Match the actual
                # decodable frames before treating this as a partial run.
                count = advertised
                if advertised != observed_end:
                    count = 0
                    while cap.grab():
                        count += 1
                if count:
                    stop = min(count, stop) if stop is not None else count
            finally:
                cap.release()
        if min(records) != start or observed_end != stop:
            raise ValueError(f"试次 {trial.name} 的 {video.stem} 二维帧范围与录像或配置不一致。")


def _check_results(staged, trials, *, check_pose):
    def present(path):
        return path.is_file() and path.stat().st_size > 0

    if trials != [Path(".")] and not present(staged.output_dir / "index.html"):
        raise ValueError("批处理报告未生成，已保留原结果。")
    root_settings = toml.load(staged.project_dir / "Config.toml").get("project", {}) if check_pose else {}
    for rel in trials:
        trial = staged.project_dir / rel
        reports = staged.output_dir / rel / "reports"
        if not any(map(present, (trial / "kinematics").glob("*.mot"))) or not all(
            present(reports / f"{trial.name}_关节活动度.{suffix}") for suffix in ("html", "xlsx")
        ):
            raise ValueError(f"试次 {trial.name} 的运动文件或分析报告未完整生成，已保留原结果。")
        if check_pose:
            cfg = toml.load(trial / "Config.toml").get("project", {})
            _check_frames(trial, cfg.get("frame_range", root_settings.get("frame_range")))


def _fix_references(stage):
    """Pose2Sim may retain absolute paths in user-requested OpenSim setup files."""
    root = paths.WORKSPACE_ROOT
    for folder in stage.rglob("kinematics"):
        for path in folder.glob("*.xml"):
            raw = path.read_bytes()
            updated = raw
            for base, actual in [(str(stage), str(root)), (stage.as_posix(), root.as_posix())]:
                updated = updated.replace(escape(base).encode(), escape(actual).encode())
            if updated != raw:
                path.write_bytes(updated)


def _targets(w, staged, plan):
    if plan.preview:
        yield w.project_dir / "Config.toml"
        for backup in staged.project_dir.glob("Config.backup_*.toml"):
            yield w.project_dir / backup.name
    if plan.calibrates:
        yield w.project_dir / "calibration"
    if plan.calibration_only:
        return
    if not plan.reports_only:
        for rel in plan.trials:
            for name in _RESULTS:
                if name not in plan.preserve or name == "pose-3d":
                    yield w.project_dir / rel / name
        for name in ANALYSIS_RESULT_FILES:
            yield w.project_dir / name
        if plan.detects or plan.reviewed:
            yield w.project_dir / _MANIFEST
    for path in staged.output_dir.iterdir():
        if path.name in {"captures", "metrics", "forcepose"}:
            raise ValueError(f"输出目录与独立数据重名。{path.name}")
        dest = w.output_dir / path.name
        if not plan.reports_only or path.name == "index.html":
            yield dest
        elif path.name != "reports" and not dest.exists() and Path(path.name) not in plan.trials:
            yield dest
    for rel in plan.trials:
        trial = staged.output_dir / rel
        dest = w.output_dir / rel
        if plan.reports_only:
            # Retain manually exported reports and add any missing output copies.
            for path in (trial / "reports").iterdir():
                yield dest / "reports" / path.name
            for path in trial.iterdir():
                if path.name != "reports" and not (dest / path.name).exists():
                    yield dest / path.name
        elif rel == Path("."):
            # In particular, don't leave a former pose-sync after a hardware run.
            for name in _RESULTS:
                yield dest / name


def _watch(w, plan):
    # The input signature covers the camera parameters but not user changes to
    # calibration labels, footage imports or previously saved trajectories.
    files = {w.project_dir / _MANIFEST}
    for rel in set([Path("."), *plan.trials]):
        trial = w.project_dir / rel
        files.update((trial / "calibration").rglob("*"))
        files.update((trial / "source").glob("calibration_*/.imported"))
        files.update((trial / "kinematics").glob("*.mot"))
        files.update((trial / "source").glob("pose_editor.*"))
    return {f: _identity(f) for f in files}


def run_analysis(w, runner, log, *, skip=False, full=False, calibration_only=False, preview=None, steps=()):
    """Return True only if the requested update was committed, False on cancellation."""
    from .pose_editor import is_revision, _revision_lock

    with _exclusive(w) as runs:
        reviewed = is_revision(w.project_dir)
        if not calibration_only and (not reviewed or w.status().is_batch):
            w.require_unreviewed_analysis()
        with _revision_lock(w.project_dir) if reviewed else nullcontext():
            if runner.cancelled:
                return False
            plan = _plan(w, reviewed, skip, full, calibration_only, preview, steps)
            stage = runs / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            stage.mkdir()
            prior = getattr(runner, "workspace_root", None)
            runner.workspace_root = stage
            try:
                return _execute(w, stage, runner, log, plan)
            finally:
                runner.workspace_root = prior
                if not (stage / "pending.json").exists():
                    try:
                        shutil.rmtree(_safe(stage))
                    except OSError:
                        log(f"暂存文件仍在使用，保留于 {stage}")


def _execute(w, stage, runner, log, plan):
    from .pose_editor import resume_revision

    staged = copy(w)
    staged.project_dir = stage / "projects" / w.name
    staged.output_dir = stage / "outputs" / w.name
    log("正在准备分析副本，原始结果将保留至完成。")
    watched = _watch(w, plan)
    before = signature(w.project_dir)
    _prepare(w, staged, plan)
    if runner.cancelled:
        return False
    if plan.reports_only:
        log("复用现有运动结果，仅重新生成报告。")
        result = runner.generate_reports(staged.project_dir, log)
    elif plan.reviewed:
        try:
            resume_revision(staged, runner, log, plan.skip, full=True)
        except InterruptedError:
            if runner.cancelled:
                return False
            raise
        result = None
    elif plan.steps:
        result = runner.run_steps(staged.project_dir, list(plan.steps), plan.skip, log)
    else:
        result = runner.run_all(staged.project_dir, plan.skip, log)
    if runner.cancelled:
        return False
    if result is not None and not result.ok:
        raise ValueError(result.error_summary or "分析未完成，已保留原有结果。")
    if plan.calibration_only:
        if not staged.status().has_calibration_toml or staged.status().calibration_pending:
            raise ValueError("未完成相机标定，已保留原标定与分析结果。")
    else:
        _check_results(staged, plan.trials, check_pose=plan.detects)
        if not plan.reports_only:
            _fix_references(stage)
            verified = signature(staged.project_dir)
            for rel in plan.trials:
                for path in videos(w.project_dir / rel):
                    key = path.relative_to(w.project_dir).as_posix()
                    if verified.get(key) != before.get(key):
                        raise ValueError("分析使用的录像已改变，已保留原结果。")
            if plan.detects:
                remember_inputs(staged, plan.skip, verified=verified)
    if signature(w.project_dir) != before or plan.trials != included_trials(w.project_dir) or _watch(w, plan) != watched:
        raise ValueError("分析期间项目输入发生变化，已保留原有结果，请核对后重试。")
    if runner.cancelled:
        return False
    history = _publish(w, stage, _targets(w, staged, plan))
    if history.exists():
        log(f"已保存上次结果　{history}")
    return True
