"""A trial's planned views, assigned originals and relationship to other takes.

Only the working set uses the pipeline's consecutive camera convention. Names
and paths recalled from JSON are for display, never instructions to open a file.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from uuid import uuid4

from . import workspace
from .lab_projects import new_trial, videos
from .paths import assert_under_workspace

RECORD = workspace.TRIAL_RECORD
RAW = RECORD.parent


@dataclass(frozen=True)
class Recording:
    path: Path
    camera: int = 0
    origin: str = ""
    digest: str = ""
    working_digest: str = ""
    original_stat: tuple[int, ...] = ()
    working_stat: tuple[int, ...] = ()


@dataclass(frozen=True)
class TrialSheet:
    plan: tuple[str, ...] = ()
    recordings: tuple[Recording, ...] = ()
    trial_id: str = ""
    retake_of: str = ""
    retake_id: str = ""
    reason: str = ""
    revision_of: str = ""
    # Keep the evidence even if the earlier take is offline.
    excluded: tuple[str, ...] = ()


@dataclass(frozen=True)
class Assessment:
    summary: str
    issues: tuple[str, ...]
    conflicts: tuple[str, ...]
    ready: bool
    complete: bool


def view_name(plan, camera):
    if not camera:
        return "待确认"
    if 1 <= camera <= len(plan):
        name = plan[camera - 1].strip()
        if name and not re.fullmatch(r"cam\s*0*\d+", name, re.I):
            return name
    return f"机位 {camera}"


camera_name = view_name


def view_names(trial: Path) -> tuple[str, ...]:
    """Human-readable names in stable pipeline order. Never infer missing slots."""
    if not (trial / RECORD).is_file() and not (trial / "source/motionlab_trial.json").is_file():
        return ()
    plan = read_sheet(trial).plan
    return tuple(view_name(plan, i) for i in range(1, len(plan) + 1))


def assess(sheet: TrialSheet) -> Assessment:
    """Same decision for the draft, the project list and pipeline publication."""
    plan = sheet.plan
    conflicts, issues = [], []
    if len(plan) > 99 or any(not s.strip() for s in plan) or len({s.strip().casefold() for s in plan}) != len(plan):
        conflicts.append("请使用不同的机位名称，每个位置填写一个名称，最多 99 个。")
    assigned, sources = {}, {}
    pending = 0
    for index, item in enumerate(sheet.recordings, 1):
        number = item.camera
        label = camera_name(plan, number)
        name = f"第 {index} 份 {Path(item.origin or item.path).name}"
        here = f"{label}（{name}）"
        if not number:
            pending += 1
            issues.append(f"{name} 归属待确认，请核对画面并选择机位。")
        elif not 1 <= number <= (len(plan) or 99):
            conflicts.append(f"{here} 不在计划内，请调整机位或修改计划。")
        elif number in assigned:
            conflicts.append(f"{assigned[number]} 与 {name} 占用同一机位，请重新分配或移除一份。")
        else:
            assigned[number] = here
        keys = [item.path, *filter(None, (item.digest, item.working_digest))]
        previous = next((sources[k] for k in keys if k in sources), None)
        if previous:
            conflicts.append(f"{previous} 与 {here} 重复使用同一录像，请移除重复项并选择对应原片。")
        sources.update(dict.fromkeys(keys, here))
    expected = len(plan) or max(assigned, default=0)
    missing = [camera_name(plan, n) for n in range(1, expected + 1) if n not in assigned]
    if missing and not plan:
        issues.insert(0, "机位编号不连续。请从机位 1 起连续分配，或先在机位页设置拍摄位置。")
    elif missing:
        issues.insert(0, f"缺少{'、'.join(missing)}，请添加同一次动作的录像。重新拍摄请新建项目。")
    if not plan:
        issues.append("未指定计划机位，无法判断是否收齐。可在机位页按校准顺序设置拍摄位置。")
    ready = bool(assigned and not (pending or missing or conflicts))
    complete = ready and bool(plan)
    count = f"{len(assigned)}/{len(plan)}"
    if conflicts:
        summary = "分配冲突 · 请核对"
    elif not plan:
        summary = (f"待确认 {pending} 份 · " if pending else "") + "未指定计划机位 · 无法判断是否收齐"
    elif pending:
        summary = f"待确认 {pending} 份 · 已核对 {count}"
    elif missing:
        summary = f"缺 {len(missing)} 路 · 已核对 {count}"
    else:
        summary = f"已收齐 {count}"
    return Assessment(summary, tuple(conflicts + issues), tuple(conflicts), ready, complete)


def _legacy(trial):
    # The old importer kept a raw file by stem and a normalized MP4. A
    # filename alone cannot establish the intended view of a legacy video.
    raw = videos(trial / "source")
    stems = {p.stem for p in raw}
    files = raw + [p for p in videos(trial) if p.stem not in stems]
    return TrialSheet(recordings=tuple(Recording(path=p) for p in files))


def _write(trial, sheet):
    path = trial / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(sheet)
    for item in data["recordings"]:
        item["path"] = item["path"].name
    path.write_text(json.dumps({"version": 1, **data}, indent=2, ensure_ascii=False), encoding="utf-8")


def read_sheet(trial: Path) -> TrialSheet:
    path = trial / RECORD
    if not path.exists():
        from .trial_group import _load

        member = _load(trial)
        if member and member.legacy_layout and member.layout is not None:
            from .trial_group import _plan
            return replace(_legacy(trial), plan=_plan(member.layout))
        if member and member.layout is not None:
            raise ValueError(f"项目「{trial.name}」的录像记录缺失。请从备份恢复 {RECORD}，保留现有原片。")
        return _legacy(trial)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.pop("version") != 1 or not re.fullmatch("[0-9a-f]{32}", data["trial_id"]):
            raise ValueError
        for key in ("plan", "excluded", "recordings"):
            if not isinstance(data[key], list):
                raise ValueError
        if not all(isinstance(v, str) for v in (*data["plan"], *data["excluded"], data["retake_of"],
                                                 data["retake_id"], data["reason"], data["revision_of"])):
            raise ValueError
        rows = []
        for item in data.pop("recordings"):
            name = item["path"]
            if (not re.fullmatch(r"(cam\d{2}|pending_\d+)\.[a-z0-9]+", name)
                    or Path(name).suffix not in workspace.VIDEO_EXTENSIONS
                    or type(item["camera"]) is not int or not isinstance(item["origin"], str)
                    or not re.fullmatch("[0-9a-f]{64}", item["digest"])
                    or not re.fullmatch("([0-9a-f]{64})?", item["working_digest"])):
                raise ValueError
            expected = f"cam{item['camera']:02d}" if item["camera"] else f"pending_{len(rows) + 1:02d}"
            if Path(name).stem != expected:
                raise ValueError
            item["path"] = trial / RAW / name
            for field in ("original_stat", "working_stat"):
                item[field] = tuple(item[field])
            rows.append(Recording(**item))
        data.update(plan=tuple(data["plan"]), excluded=tuple(data["excluded"]), recordings=tuple(rows))
        return TrialSheet(**data)
    except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
        raise ValueError(f"项目「{trial.name}」的录像记录无法读取。请核对或从备份恢复 {RECORD}，保留现有原片。") from exc


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def inspect_sheet(trial, sheet, *, verify=False):
    """Check local copies without consulting the operator's old import paths."""
    from .trial_group import _load, _plan

    result = assess(sheet)
    if not sheet.trial_id:
        return result
    issues = []
    member = _load(trial)
    if member and (member.trial_id != sheet.trial_id or member.layout and _plan(member.layout) != sheet.plan):
        issues.append("试次或机位与录像记录不一致，请核对原片并恢复配套的试次资料。")
    working = set()
    for item in sheet.recordings:
        label = camera_name(sheet.plan, item.camera)
        files = [("原片", item.path, item.original_stat, item.digest)]
        if result.ready:
            target = _working_path(trial, item)
            working.add(target)
            files.append(("工作录像", target, item.working_stat, item.working_digest))
        for kind, path, stamp, digest in files:
            try:
                if not path.is_file():
                    problem = "缺失"
                elif path.resolve() != path.absolute() or not digest:
                    problem = "来源异常"
                elif verify:
                    if _digest(path) == digest:
                        continue
                    problem = "内容已改变"
                elif _stamp(path) != stamp:
                    problem = "文件信息已变化"
                else:
                    continue
            except OSError:
                problem = "无法读取"
            issues.append(f"{label} 的{kind} {path.name} {problem}，请恢复原文件或重新核对录像。")
    extra = set(videos(trial)) - working
    if extra:
        issues.append("工作目录有未登记的录像，请核对后重新导入：" + "、".join(sorted(p.name for p in extra)))
    extra_raw = set(videos(trial / "source")) - {row.path for row in sheet.recordings}
    if extra_raw:
        issues.append("发现未登记的原片，请核对并添加：" + "、".join(sorted(p.name for p in extra_raw)))
    if issues:
        return Assessment("录像异常 · 请核对", tuple(issues) + result.issues, result.conflicts, False, False)
    return result


def protected(w, sheet):
    """Do not detach results or legacy media from the inputs they describe."""
    root = w.project_dir
    return bool((not sheet.trial_id and sheet.recordings)
                or ((root / "source/realtime").is_dir() and not (root / "source/captures").is_dir())
                or any((root / d).exists() for d in workspace.ANALYSIS_RESULT_DIRS)
                or any((root / "source" / p).exists() for p in ("motionlab_inputs.json", "pose_editor.json", "pose_editor.pending"))
                or next(w.output_dir.glob("*"), None))


def _identities(sheet):
    return {value for r in sheet.recordings for value in (r.digest, r.working_digest) if value}


def next_trial(w, name, reuse):
    """A new action may share the view plan, never the previous assignment."""
    source = read_sheet(w.project_dir)
    if not source.plan:
        return new_trial(w, name, reuse)
    sheet = TrialSheet(plan=source.plan, trial_id=uuid4().hex)
    return new_trial(w, name, reuse, prepare=lambda folder: _write(folder, sheet))


def create_retake(w, name, reason):
    if not reason.strip():
        raise ValueError("请填写补拍原因。")
    source = read_sheet(w.project_dir)
    exclude = _identities(source) | set(source.excluded)
    if not source.trial_id:
        exclude.update(_digest(p) for p in {*(r.path for r in source.recordings), *videos(w.project_dir)})
    sheet = TrialSheet(plan=source.plan, trial_id=uuid4().hex, retake_of=w.name, retake_id=source.trial_id,
                       reason=reason.strip(), excluded=tuple(sorted(exclude)))
    return new_trial(w, name, False, prepare=lambda folder: _write(folder, sheet))


def _check_other_trials(trial, sheet, previous, inputs):
    """A repeated file in a related take is an error in either direction."""
    from .trial_group import _group, _load
    from . import project_folders, paths

    members = dict(_group(trial))
    by_content = {digest: [(trial.name, False)] for digest in _identities(previous)}
    owner = _load(trial)
    for key in project_folders.projects():
        other = paths.PROJECTS_DIR / key
        if not (other / RECORD).is_file():
            continue
        if other == trial:
            continue
        try:
            prior = read_sheet(other)
            peer = _load(other)
        except ValueError:
            continue
        if prior.trial_id == sheet.trial_id:
            continue
        related = (other in members or (owner and peer and (
                       owner.trial_id == peer.parent_id or owner.parent_id == peer.trial_id or
                       (owner.parent_id and owner.parent_id == peer.parent_id) or owner.group_id == peer.group_id)) or prior.trial_id == sheet.retake_id or prior.retake_id == sheet.trial_id
                   or (prior.retake_of and prior.retake_of == sheet.retake_of)
                   or prior.retake_of == trial.name or sheet.retake_of == other.name)
        title = f"{key} · {members[other].title}" if other in members else key
        for digest in _identities(prior):
            by_content.setdefault(digest, []).append((title, related))
    owners = {}
    for index, (item, source) in enumerate(zip(sheet.recordings, inputs), 1):
        label = f"第 {index} 份 " + camera_name(sheet.plan, item.camera)
        digests = {item.digest, item.working_digest} - {""}
        matches = [match for key in digests for match in by_content.get(key, ())]
        conflict = next((name for name, related in matches if related), None)
        if conflict or digests.intersection(sheet.excluded):
            raise ValueError(f"项目「{trial.name}」{label} "
                             f"与「{conflict or sheet.retake_of or '其他试次'}」的录像重复。"
                             "请移除这份录像，选择本次动作的原片。")
        if matches:
            owners[label] = {name for name, _ in matches}
        elif source.path.is_relative_to(paths.PROJECTS_DIR) and source.path.parent.name == "videos":
            parent = source.path.parent.parent
            if parent.name == "source":
                parent = parent.parent
            owners[label] = {parent.relative_to(paths.PROJECTS_DIR).as_posix()}
    if owners and not set.intersection(*owners.values()):
        locations = "、".join(f"{key} 来自「{'、'.join(sorted(names))}」" for key, names in owners.items())
        raise ValueError(f"项目「{trial.name}」混入不同试次的录像。{locations}。请分开导入。")


def _prepare(folder, trial, sheet, previous):
    raw = folder / RAW
    active = folder / "videos"
    raw.mkdir(parents=True)
    active.mkdir()
    rows = []
    for index, item in enumerate(sheet.recordings, 1):
        prefix = f"cam{item.camera:02d}" if item.camera else f"pending_{index:02d}"
        dest = raw / (prefix + item.path.suffix.lower())
        label = camera_name(sheet.plan, item.camera)
        if item.path.suffix.lower() not in workspace.VIDEO_EXTENSIONS or not item.path.is_file():
            raise ValueError(f"项目「{trial.name}」{label} 找不到可导入的录像 {item.path.name}，请重新选择。")
        try:
            before = _stamp(item.path)
            original = hashlib.sha256()
            with item.path.open("rb") as src, dest.open("xb") as dst:
                for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
                    original.update(chunk)
                    dst.write(chunk)
            shutil.copystat(item.path, dest)
            digest = _digest(dest)
        except OSError as exc:
            raise ValueError(f"项目「{trial.name}」{label} 无法复制 {item.path.name}，请检查源文件和可用空间。\n{exc}") from exc
        if digest != original.hexdigest():
            raise ValueError(f"项目「{trial.name}」{label} 的原片复制不完整，请检查存储设备后重试。")
        if not before[0] or before != _stamp(item.path) or (item.digest and item.digest != digest):
            raise ValueError(f"项目「{trial.name}」{label} 的 {item.path.name} 已改变或为空。请核对后重新添加原片。")
        rows.append(Recording(dest, item.camera, item.origin or str(item.path), digest, original_stat=_stamp(dest)))
    staged = replace(sheet, recordings=tuple(rows))
    result = assess(staged)
    if result.conflicts:
        raise ValueError(f"项目「{trial.name}」" + "\n".join(result.conflicts))
    _check_other_trials(trial, staged, previous, sheet.recordings)
    if result.ready:
        known = {r.digest: r for r in previous.recordings if r.working_digest}
        for index, item in enumerate(rows):
            target = active / f"cam{item.camera:02d}.mp4"
            prior = known.get(item.digest)
            old = trial / "videos" / f"cam{prior.camera:02d}.mp4" if prior else None
            reused = False
            if old and old.is_file():
                shutil.copy2(old, target)
                reused = _digest(target) == prior.working_digest
            if not reused:
                try:
                    workspace.normalize_video(item.path, target)
                    if not target.is_file() or not target.stat().st_size:
                        raise RuntimeError("未生成有效工作录像。")
                except (RuntimeError, OSError) as exc:
                    label = camera_name(sheet.plan, item.camera)
                    raise ValueError(f"项目「{trial.name}」{label} 的 {Path(item.origin).name} 转码失败。请检查原片和可用空间。\n{exc}") from exc
            digest = prior.working_digest if reused else _digest(target)
            rows[index] = replace(item, working_digest=digest, working_stat=_stamp(target))
        (raw / ".imported").touch()
        staged = replace(staged, recordings=tuple(rows))
        conflicts = assess(staged).conflicts
        if conflicts:
            raise ValueError(f"项目「{trial.name}」" + "\n".join(conflicts))
        _check_other_trials(trial, staged, previous, sheet.recordings)
    _write(folder, staged)


def _working_path(trial, row):
    # An old project can contain only a working AVI/MOV and no separate raw copy.
    mp4 = trial / "videos" / f"cam{row.camera:02d}.mp4"
    if not mp4.exists() and row.digest and row.digest == row.working_digest:
        return trial / "videos" / row.path.name
    return mp4


def _annotation_order(trial, previous, draft):
    """Pair operator-selected positions with unchanged, existing analysis channels."""
    if not draft.recordings or not assess(draft).ready:
        return None
    old = {r.path: r for r in previous.recordings}
    if len(old) != len(draft.recordings) or set(old) != {r.path for r in draft.recordings}:
        return None
    active = videos(trial)
    if len(active) != len(old):
        return None
    if previous.trial_id:
        # An explicit swap of *known* channels is a correction of analysis inputs.
        if any(old[r.path].camera != r.camera for r in draft.recordings):
            return None
        if not inspect_sheet(trial, previous).ready:
            return None
        return tuple(range(len(active)))
    order = {}
    for r in draft.recordings:
        match = re.fullmatch(r"cam([0-9]{2})", r.path.stem)
        if not match or r.path.parent not in (trial / RAW, trial / "videos"):
            return None
        channel = int(match[1])
        if not 1 <= channel <= len(active) or channel in order:
            return None
        work = active[channel-1]
        if work.stem != r.path.stem or (work != r.path and work.suffix.lower() != ".mp4"):
            return None
        if not draft.plan and channel != r.camera:
            return None
        order[channel] = r.camera - 1
    return tuple(order[i+1] for i in range(len(active)))


def keeps_inputs(trial, previous, draft):
    """Cheap preflight for the save prompt. Content is verified by the worker."""
    return _annotation_order(trial, previous, draft) is not None


def _save_annotation(trial, previous, final, member, order):
    from .trial_group import publishing_member

    if previous.trial_id:
        if not inspect_sheet(trial, previous, verify=True).ready:
            raise ValueError("录像内容已变化，请重新打开项目核对原片。")
        # Preserve verified evidence even if the editor rebuilt the rows.
        rows = {r.path: r for r in previous.recordings}
        final = replace(final, recordings=tuple(rows[r.path] for r in final.recordings))
    else:
        if final.plan:
            final = replace(final, plan=tuple(final.plan[i] for i in order))
            if member.layout:
                slots = member.layout["cameras"]
                member = replace(member, layout=dict(member.layout, cameras=[slots[i] for i in order]))
        incoming = {r.camera: r for r in final.recordings}
        work = videos(trial)
        rows = []
        for number, position in enumerate(order, 1):
            item = incoming[position+1]
            source, active = item.path, work[number-1]
            if any(p.resolve() != p or not p.is_file() for p in (source, active)):
                raise ValueError("原片或工作录像位置异常，请核对项目目录。")
            raw_stat, active_stat = _stamp(source), _stamp(active)
            raw_digest = _digest(source)
            digest = raw_digest if source == active else _digest(active)
            if (not raw_stat[0] or not active_stat[0] or
                    raw_stat != _stamp(source) or active_stat != _stamp(active)):
                raise ValueError("核对期间录像发生变化，请重新打开项目。")
            rows.append(Recording(source, number, item.origin or str(source), raw_digest, digest,
                                  raw_stat, active_stat))
        final = replace(final, recordings=tuple(rows))
        result = assess(final)
        if result.conflicts:
            raise ValueError("\n".join(result.conflicts))
        _check_other_trials(trial, final, previous, final.recordings)
    record = trial / RECORD
    if assert_under_workspace(record) != record:
        raise ValueError("原片目录指向其他位置。")
    record.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=trial, prefix=".annotate-") as tmp:
        stage = Path(tmp)
        _write(stage, final)
        copies = []
        for row in final.recordings:
            if row.path.parent == trial / RAW:
                continue
            dst = record.parent / row.path.name
            if dst.exists() or dst.is_symlink():
                raise ValueError(f"原片位置已占用，请先核对 {dst.name}。")
            copy = stage / RAW / row.path.name
            shutil.copy2(row.path, copy)
            if _digest(copy) != row.digest or _stamp(copy) != row.original_stat:
                raise ValueError("未能完整保留原片，请检查剩余空间。")
            copies.append((copy, dst))
        if read_sheet(trial) != previous:
            raise ValueError("录像记录已更新，请重新打开项目。")
        moved = []
        try:
            with publishing_member(trial, replace(member, legacy_layout=False)):
                for copy, dst in copies:
                    copy.rename(dst)
                    moved.append((copy, dst))
                (stage / RECORD).replace(record)
        except Exception:
            for copy, dst in reversed(moved):
                dst.rename(copy)
            raise


def _replace_inputs(w, runs, current, final, previous):
    """Commit a corrected take with its entire prior input/result set recoverable."""
    from datetime import datetime
    from .analysis_run import _copy, _publish, _safe
    from .trial_group import MEMBER, _store, calibration_fingerprint

    stage = runs / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = stage / "projects" / w.name
    dest.mkdir(parents=True)
    trial = w.project_dir
    try:
        _prepare(dest, trial, final, previous)
        fingerprint = calibration_fingerprint(trial)
        member = replace(current, legacy_layout=False, inherited_calibration="")
        if fingerprint:
            member = replace(member, expired_calibration=fingerprint)
        _store(dest, member)
        # Only known analysis outputs are retired. Raw captures and user files remain in place.
        targets = [trial / key for key in (
            RAW, "videos", MEMBER, "source/pose_editor.json", "source/pose_editor.pending",
            "source/motionlab_inputs.json", "forcepose", *workspace.ANALYSIS_RESULT_DIRS,
            *workspace.ANALYSIS_RESULT_FILES,
        )]
        for key in ("Config.toml", "calibration"):
            _copy(trial / key, dest / key)
            targets.append(trial / key)
        targets.extend(w.output_dir / key for key in (
            "reports", "index.html", "forcepose", "calibration", "Config.toml",
            *workspace.ANALYSIS_RESULT_DIRS, *workspace.ANALYSIS_RESULT_FILES,
        ))
        _publish(w, stage, targets)
    finally:
        if not (stage / "pending.json").exists():
            shutil.rmtree(_safe(stage), ignore_errors=True)


def save_sheet(w, sheet, *, target_name="", original=None, preserve_history=False, allow_archive=True):
    """Prepare away from live directories and publish only after all checks."""
    from .analysis_run import _exclusive
    from .trial_group import _identified, _plan, publishing_member, register_revision

    trial = w.project_dir
    with _exclusive(w) as runs:
        if w.status().is_batch:
            raise ValueError("请将要编辑的试次单独导入，保留批处理项目。")
        previous = read_sheet(trial)
        if original is not None and original != previous:
            raise ValueError(f"项目「{w.name}」的录像记录已更新。请重新打开项目后核对。")
        archived = protected(w, previous) and not target_name
        if archived and not preserve_history:
            raise ValueError(f"请另存「{w.name}」的修正版，保留原试次与结果。")
        if sheet == previous and previous.trial_id and not target_name:
            expected = assess(previous)
            if inspect_sheet(trial, previous) == expected and inspect_sheet(trial, previous, verify=True) == expected:
                return w
        current = _identified(w)
        final = replace(previous, plan=sheet.plan, recordings=sheet.recordings,
                        trial_id=current.trial_id,
                        revision_of=w.name if target_name else previous.revision_of)
        result = assess(final)
        if result.conflicts:
            raise ValueError(f"项目「{w.name}」" + "\n".join(result.conflicts))
        if target_name:
            def prepare(folder):
                _prepare(folder, trial, final, previous)
                register_revision(trial, folder, current, final)
            return new_trial(w, target_name, False, prepare=prepare)
        if current.layout and _plan(current.layout) != final.plan:
            raise ValueError("机位布置与录像计划不一致，请先在机位页完成调整。")
        if archived:
            order = _annotation_order(trial, previous, final)
            if order is not None:
                _save_annotation(trial, previous, final, current, order)
                return w
            if not allow_archive:
                raise ValueError("原录像或结果已改变。请重新打开项目，核对后再保存。")
            _replace_inputs(w, runs, current, final, previous)
            return w
        for p in (trial / RAW, trial / "videos", trial / "source/_archive"):
            if assert_under_workspace(p) != p:
                raise ValueError("录像或归档目录指向其他位置，请检查项目目录。")
        with tempfile.TemporaryDirectory(dir=trial, prefix=".import-") as tmp:
            stage = Path(tmp)
            _prepare(stage, trial, final, previous)
            (trial / "source").mkdir(exist_ok=True)
            with publishing_member(trial, current):
                w.publish_videos(stage)
    return w
