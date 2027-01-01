"""A logical project of independent single-trial workspaces.

Membership is explicit and travels with a trial. Neither directory prefixes
nor the number of videos identify a measurement. Pose2Sim still sees each
workspace separately and its batch discovery remains unchanged.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path
import re
import shutil
import tempfile
from uuid import uuid4

import toml

from . import lab_projects, paths, trial_recordings as recordings
from .caliscope_bridge import CAMERA_REQUIRED_FIELDS, IGNORED_TOML_SECTIONS
from .results_export import RESULT_DIRECTORIES, ROOT_RESULT_FILES
from .workspace import ProjectWorkspace

MEMBER = Path("source/motionlab_trial.json")


@dataclass(frozen=True)
class Member:
    group_id: str = ""
    trial_id: str = ""
    number: int = 1
    title: str = "试次 01"
    note: str = ""
    layout: dict | None = None
    revision: int = 0
    inherited_calibration: str = ""
    expired_calibration: str | None = None
    calibration_changed: bool = False
    # A first revision of an old project must leave even its directory
    # inventory intact. Bind the original by its existing filesystem ID.
    legacy_source: str = ""
    legacy_trial_id: str = ""
    parent_id: str = ""
    legacy_layout: bool = False


def _plan(layout):
    if (not isinstance(layout, dict) or layout.get("mode") not in ("capture", "import")
            or layout.get("scope") not in ("static", "line", "area")
            or not isinstance(layout.get("cameras"), list)):
        raise ValueError("请核对拍摄方式和机位布置。")
    names = []
    for slot in layout["cameras"]:
        if (not isinstance(slot, dict) or not isinstance(slot.get("name"), str)
                or "angle" not in slot or "distance" not in slot):
            raise ValueError("请核对机位名称。")
        for key in ("angle", "distance"):
            value = slot.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)
                                      or (key == "distance" and value <= 0)
                                      or (key == "angle" and abs(value) > 180)):
                raise ValueError("请核对机位角度和距离。")
        names.append(slot["name"].strip())
    result = recordings.assess(recordings.TrialSheet(plan=tuple(names)))
    if result.conflicts:
        raise ValueError(result.conflicts[0])
    return tuple(names)


def calibration_fingerprint(directory: Path) -> str:
    file = lab_projects.latest_calibration(directory)
    return recordings._digest(file) if file else ""


def calibration_changed(directory: Path) -> bool:
    """A marked physical move invalidates every calibration present at the time."""
    current = _load(directory)
    return _expired(directory, current) if current else False


def _expired(directory, member):
    if member.expired_calibration is None:
        return False
    digest = calibration_fingerprint(directory)
    return not digest or digest in member.expired_calibration.split(",")


def _load(directory):
    path = directory / MEMBER
    if not path.exists():
        return None
    try:
        if path.resolve() != path:
            raise ValueError
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.pop("version") != 1 or "calibration_changed" in data:
            raise ValueError
        member = Member(**data)
        if (not all(re.fullmatch("[a-f0-9]{32}", v) for v in (member.group_id, member.trial_id))
                or not all(isinstance(v, str) for v in (member.title, member.note, member.legacy_source))
                or type(member.number) is not int or member.number < 1
                or type(member.revision) is not int or member.revision < 0
                or (member.expired_calibration is not None and not isinstance(member.expired_calibration, str))
                or (member.legacy_source and not re.fullmatch("[a-f0-9]{32}", member.legacy_trial_id))
                or (member.parent_id and not re.fullmatch("[a-f0-9]{32}", member.parent_id))
                or type(member.legacy_layout) is not bool or not member.title.strip()):
            raise ValueError
        if member.layout is not None:
            _plan(member.layout)
        return member
    except (TypeError, ValueError, AttributeError, KeyError, OSError, OverflowError) as exc:
        raise ValueError(f"无法读取「{directory.name}」的试次资料，请从备份恢复 {MEMBER.name}。") from exc


def _store(directory, member):
    target = directory / MEMBER
    if paths.assert_under_workspace(target) != target:
        raise ValueError("试次资料指向其他目录，请检查项目位置。")
    target.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(member)
    data.pop("calibration_changed")
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        pending = Path(tmp) / target.name
        pending.write_text(json.dumps({"version": 1, **data}, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(target)


def _key(directory):
    stat = directory.stat()
    return f"{stat.st_dev}:{stat.st_ino}"


def _index(parent, *, keys=None):
    """Ignore malformed unrelated projects, but keep them visible as roots."""
    entries = {}
    legacy = {}
    local = parent.is_relative_to(paths.PROJECTS_DIR)
    if local:
        from .project_folders import projects
        candidates = [paths.PROJECTS_DIR / key for key in (projects() if keys is None else keys)]
    else:
        # External imports may only discover sibling metadata.
        candidates = [p.parents[1] for p in parent.glob(f"*/{MEMBER.as_posix()}")]
    for directory in candidates:
        if directory.name.startswith(".") or directory.resolve() != directory:
            continue
        try:
            data = _load(directory)
        except ValueError:
            continue
        if data is not None:
            entries[directory] = data
            if data.legacy_source:
                legacy[data.legacy_source] = data
    if legacy and local:
        for directory in candidates:
            if directory in entries or not directory.is_dir() or directory.resolve() != directory:
                continue
            source = legacy.get(_key(directory))
            if source and not (directory / MEMBER).exists():
                entries[directory] = Member(source.group_id, source.legacy_trial_id)
    return entries


def _group(directory):
    entries = _index(directory.parent)
    current = entries.get(directory)
    if current is None:
        return [(directory, _load(directory) or Member())]
    group = [(p, m) for p, m in entries.items() if m.group_id == current.group_id]
    identities = {(m.number, m.trial_id) for _, m in group}
    if (len({(m.number, m.revision) for _, m in group}) != len(group)
            or len(identities) != len({m.number for _, m in group})
            or len(identities) != len({m.trial_id for _, m in group})):
        raise ValueError("同一项目内有重复试次或编号冲突。请将手工复制的试次移出项目目录后重新打开。")
    return sorted(group, key=lambda pair: (pair[1].number, pair[1].revision, pair[0].name))


def list_group(w: ProjectWorkspace) -> list[ProjectWorkspace]:
    return [ProjectWorkspace(p.relative_to(paths.PROJECTS_DIR).as_posix()) for p, _ in _group(w.project_dir)]


def root(w: ProjectWorkspace) -> ProjectWorkspace:
    return list_group(w)[0]


def group_title(w: ProjectWorkspace) -> str:
    return root(w).name


def project_roots(names: list[str]) -> list[str]:
    entries = _index(paths.PROJECTS_DIR)
    roots = {}
    for name in names:
        member = entries.get(paths.PROJECTS_DIR / name)
        if member:
            entry = (member.number, member.revision, name)
            roots[member.group_id] = min(roots.get(member.group_id, entry), entry)
    keep = {entry[2] for entry in roots.values()}
    return [name for name in names if name in keep or paths.PROJECTS_DIR / name not in entries]


def info(w: ProjectWorkspace) -> Member:
    directory = w.project_dir
    member = _load(directory)
    if not member:
        member = _index(directory.parent).get(directory) or Member()
    return replace(member, calibration_changed=_expired(directory, member))


def _identified(w):
    current = info(w)
    sheet = recordings.read_sheet(w.project_dir)
    if sheet.trial_id and current.trial_id and current.trial_id != sheet.trial_id:
        raise ValueError("录像与试次标识不一致，请检查是否混入了其他试次的资料。")
    return replace(current, group_id=current.group_id or uuid4().hex,
                   trial_id=sheet.trial_id or current.trial_id or uuid4().hex)


def save_note(w: ProjectWorkspace, note: str, *, title: str | None = None) -> None:
    from .analysis_run import _exclusive

    with _exclusive(w):
        current = _identified(w)
        label = current.title if title is None else title.strip()
        if not label:
            raise ValueError("请填写试次名称。")
        _store(w.project_dir, replace(current, title=label, note=note.strip()))


def save_layout(w: ProjectWorkspace, data: dict, *, moved: bool = False) -> None:
    """Keep the visual layout and the legacy-compatible assignment plan in sync."""
    from .analysis_run import _exclusive

    plan = _plan(data)
    with _exclusive(w):
        if w.status().is_batch:
            raise ValueError("请将需要编辑的试次单独导入，保留原批处理项目。")
        current = _identified(w)
        trial = w.project_dir
        sheet = recordings.read_sheet(trial)
        changed = sheet.plan != plan or not sheet.trial_id
        if moved and recordings.protected(w, sheet):
            raise ValueError("本项目已有拍摄资料。重新拍摄请在项目列表中选择「基于此项目新建」。")
        expired = current.expired_calibration
        if moved:
            # Changing which of several old files is newest must not clear the warning.
            invalid = set(expired.split(",")) if expired else set()
            invalid.update(recordings._digest(p) for p in (trial / "calibration").glob("*.toml")
                           if p.is_file() and p.resolve() == p)
            expired = ",".join(sorted(invalid))
        member = replace(current, layout=data, expired_calibration=expired)
        if not sheet.trial_id and recordings.protected(w, sheet):
            # Legacy channels have no verified file-to-slot map. Never recreate
            # normalized media or assign by the order of the old filenames.
            _store(trial, replace(member, legacy_layout=True))
            return
        if not changed:
            _store(trial, member)
            return
        final = replace(sheet, plan=plan, trial_id=member.trial_id)
        result = recordings.assess(final)
        if result.conflicts:
            raise ValueError("\n".join(result.conflicts))
        if recordings.protected(w, sheet) and recordings.assess(sheet).ready != result.ready:
            raise ValueError("修改后会改变已有分析的录像输入。请先在视频页核对原片对应关系。")
        _publish_layout(w, sheet, final, member)


@contextmanager
def publishing_member(trial, member):
    """Roll back the project metadata if the paired recording swap fails."""
    before = _load(trial)
    if before == member:
        yield
        return
    _store(trial, member)
    try:
        yield
    except Exception:
        if before:
            _store(trial, before)
        else:
            (trial / MEMBER).unlink()
        raise


def _publish_layout(w, old, new, member):
    """Publish both records together; avoid copying large media for just a rename."""
    trial = w.project_dir
    with tempfile.TemporaryDirectory(dir=trial, prefix=".layout-") as tmp:
        stage = Path(tmp)
        if recordings.assess(old).ready == recordings.assess(new).ready:
            recordings._write(stage, new)
            record = trial / recordings.RECORD
            if paths.assert_under_workspace(record) != record:
                raise ValueError("录像记录指向其他目录，请检查项目位置。")
            record.parent.mkdir(parents=True, exist_ok=True)
            with publishing_member(trial, member):
                (stage / recordings.RECORD).replace(record)
        else:
            recordings._prepare(stage, trial, new, old)
            with publishing_member(trial, member):
                w.publish_videos(stage)


def _available(prefix, suffix, reserved=()):
    for n in range(10000):
        tail = suffix + (f"_{n}" if n else "")
        name = Path(prefix).with_name(Path(prefix).name[:80 - len(tail)] + tail).as_posix()
        if name in reserved:
            continue
        try:
            lab_projects.fresh(name)
            return name
        except FileExistsError:
            pass
    raise ValueError("找不到可用的试次目录名称，请检查项目目录。")


def safe_revision_name(w: ProjectWorkspace) -> str:
    return _available(w.name, "_修正")


def _check_calibration(directory, plan):
    file = lab_projects.latest_calibration(directory)
    try:
        rows = toml.loads(file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError("无法读取原校准，请重新校准后再沿用。") from exc
    cameras = [v for k, v in rows.items()
               if k not in IGNORED_TOML_SECTIONS and isinstance(v, dict) and "matrix" in v]
    if not cameras or any(not all(k in c for k in CAMERA_REQUIRED_FIELDS) for c in cameras):
        raise ValueError("原相机参数不完整，请重新校准后再沿用。")
    if plan and len(cameras) != len(plan):
        raise ValueError(f"校准涉及 {len(cameras)} 个机位，当前计划为 {len(plan)} 个。请重新校准。")


def create_member(w: ProjectWorkspace, reuse: bool = False, *, layout=None,
                  expected_calibration: str | None = None) -> ProjectWorkspace:
    from .analysis_run import _exclusive

    with _exclusive(w):
        if w.status().is_batch:
            raise ValueError("请在单次项目中新增试次。")
        current = _identified(w)
        if layout is None:
            layout = current.layout
        if reuse and (current.calibration_changed or layout != current.layout):
            raise ValueError("机位布置已变，请重新校准。")
        if reuse:
            digest = calibration_fingerprint(w.project_dir)
            if expected_calibration is not None and digest != expected_calibration:
                raise ValueError("相机参数已更改，请重新核对本次使用的校准。")
        sheet = recordings.read_sheet(w.project_dir)
        plan = _plan(layout) if layout is not None else sheet.plan
        group = _group(w.project_dir)
        number = max(m.number for _, m in group) + 1
        prefix = group[0][0].relative_to(paths.PROJECTS_DIR).as_posix()
        name = _available(prefix, f"_试次{number:02d}")
        member = Member(current.group_id, uuid4().hex, number, f"试次 {number:02d}", layout=layout,
                        **_legacy_ref(w.project_dir, current))
        excluded = set()
        for directory, _ in group:
            previous = recordings.read_sheet(directory)
            excluded.update(recordings._identities(previous))
            excluded.update(previous.excluded)
            if not previous.trial_id:
                excluded.update(recordings._digest(p) for p in
                                {*(r.path for r in previous.recordings), *lab_projects.videos(directory)})

        def prepare(directory):
            inherited = calibration_fingerprint(directory) if reuse else ""
            if reuse:
                if inherited != digest or calibration_fingerprint(w.project_dir) != digest:
                    raise ValueError("相机参数在复制时已更改，请重新核对本次使用的校准。")
                _check_calibration(directory, plan)
            _store(directory, replace(member, inherited_calibration=inherited))
            recordings._write(directory, recordings.TrialSheet(plan=plan, trial_id=member.trial_id,
                                                               excluded=tuple(sorted(excluded))))

        return lab_projects.new_trial(w, name, reuse, prepare=prepare)


def derived_name(w):
    """Increment the leaf only. A classification never implies common settings."""
    parent = Path(w.name).parent
    leaf = Path(w.name).name
    match = re.search(r"(\d+)$", leaf)
    start = int(match[0]) + 1 if match else 2
    prefix = leaf[:match.start()] if match else leaf + " "
    for i in range(start, start + 10000):
        tail = f"{i:02d}"
        key = (parent / (prefix[:80-len(tail)] + tail)).as_posix()
        try:
            lab_projects.fresh(key)
            return key
        except FileExistsError:
            continue
    raise ValueError("请填写新项目的名称。")


def derive(w, name, *, reuse=False, expected_calibration=None):
    """Explicit project lineage, independent of the user's directory hierarchy."""
    from .analysis_run import _exclusive

    with _exclusive(w):
        current = _identified(w)
        sheet = recordings.read_sheet(w.project_dir)
        if reuse:
            if current.calibration_changed or calibration_fingerprint(w.project_dir) != expected_calibration:
                raise ValueError("校准已变更，请重新核对。")
            _check_calibration(w.project_dir, sheet.plan)
        excluded = set(sheet.excluded) | recordings._identities(sheet)
        if not sheet.trial_id:
            excluded.update(recordings._digest(p) for p in
                            {*(r.path for r in sheet.recordings), *lab_projects.videos(w.project_dir)})
        member = Member(uuid4().hex, uuid4().hex, title=Path(name).name, layout=current.layout,
                        parent_id=current.trial_id, inherited_calibration=expected_calibration if reuse else "")

        def prepare(directory):
            if reuse and calibration_fingerprint(directory) != expected_calibration:
                raise ValueError("校准内容已改变，请重新核对。")
            _store(directory, member)
            recordings._write(directory, recordings.TrialSheet(
                plan=sheet.plan, trial_id=member.trial_id, excluded=tuple(sorted(excluded))))

        with publishing_member(w.project_dir, current):
            return lab_projects.new_trial(w, name, reuse, prepare=prepare)


def _legacy_ref(directory, member):
    if not (directory / MEMBER).exists():
        return dict(legacy_source=_key(directory), legacy_trial_id=member.trial_id)
    return dict(legacy_source=member.legacy_source, legacy_trial_id=member.legacy_trial_id)


def register_revision(trial, folder, current, sheet):
    """A revision preserves trial identity and has its own immutable inputs."""
    members = [m for _, m in _group(trial) if m.trial_id == current.trial_id]
    revision = max((member.revision for member in members), default=0) + 1
    title = next((m.title for m in members if not m.revision), current.title)
    layout = current.layout
    if layout and _plan(layout) != sheet.plan:
        layout = None
    revised = replace(current, title=f"{title} · 修正 {revision}", revision=revision, layout=layout,
                      inherited_calibration="", expired_calibration=None, **_legacy_ref(trial, current))
    _store(folder, revised)


def _copy_tree(source, destination, *, outputs=False):
    def reject_links(directory, names):
        ignored = {".motionlab-hidden"}
        if outputs and Path(directory) == source:
            # User files or build directories can coexist with desktop output.
            ignored = set(names).difference(RESULT_DIRECTORIES, ROOT_RESULT_FILES,
                                            {"index.html", "reports", "forcepose", "captures", "metrics"})
        for name in names:
            if name in ignored:
                continue
            path = Path(directory) / name
            if path.resolve() != path:
                raise ValueError(f"项目包含指向其他位置的文件或文件夹，请检查 {path}。")
        return ignored

    if source.resolve() != source:
        raise ValueError("项目目录指向其他位置，请选择原目录。")
    shutil.copytree(source, destination, ignore=reject_links)


def copy_group(target, source, *, single=False):
    """Clone all present members together, keeping take IDs but not workspace membership."""
    if not source.is_relative_to(paths.PROJECTS_DIR) and not (source / MEMBER).exists():
        return False
    group = _group(source)
    if single:
        group = [(source, _identified(ProjectWorkspace(source.relative_to(paths.PROJECTS_DIR).as_posix())))]
    if not group[0][1].group_id:
        return False
    if len({folder.name for folder, _ in group}) != len(group):
        raise ValueError("关联项目存在同名目录，请分别导入或先重命名。")
    destinations = {group[0][0].name: target}
    for folder, member in group[1:]:
        suffix = f"_试次{member.number:02d}"
        if member.revision:
            suffix += f"_修正{member.revision}"
        name = _available(target.name, suffix, {w.name for w in destinations.values()})
        destinations[folder.name] = lab_projects.fresh(name)
    clone_id = uuid4().hex
    with tempfile.TemporaryDirectory(dir=paths.WORKSPACE_ROOT) as temp:
        pending = []
        for index, (folder, member) in enumerate(group):
            w = destinations[folder.name]
            staged = Path(temp) / f"trial{index}"
            if folder in staged.parents:
                raise ValueError("无法将目录复制到其自身。")
            _copy_tree(folder, staged)
            config = staged / "Config.toml"
            if config.exists():
                settings = toml.load(config)
                settings.setdefault("project", {})["project_dir"] = str(w.project_dir)
                config.write_text(toml.dumps(settings), encoding="utf-8")
            _store(staged, replace(member, group_id=clone_id, legacy_source="", legacy_trial_id=""))
            sheet = recordings.read_sheet(staged)
            if sheet.trial_id:
                if sheet.trial_id != member.trial_id:
                    raise ValueError(f"「{folder.name}」的试次和录像标识不一致，请核对来源。")
                if sheet.revision_of in destinations:
                    recordings._write(staged, replace(sheet, revision_of=destinations[sheet.revision_of].name))
            pending.append((staged, w.project_dir))
            # An external folder name alone never authorizes reading ../outputs.
            if not folder.is_relative_to(paths.PROJECTS_DIR):
                continue
            outputs = paths.OUTPUTS_DIR / folder.relative_to(paths.PROJECTS_DIR)
            if outputs.is_dir():
                reports = Path(temp) / f"outputs{index}"
                _copy_tree(outputs, reports, outputs=True)
                pending.append((reports, w.output_dir))
        identities = {staged: _key(staged) for staged, _ in pending}
        try:
            for staged, destination in pending:
                lab_projects._publish_project(staged, destination)
        except Exception:
            for staged, destination in reversed(pending):
                if (not staged.exists() and destination.is_dir() and destination.resolve() == destination
                        and _key(destination) == identities[staged]):
                    destination.rename(staged)
            raise
    return True
