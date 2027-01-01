"""Reconcile Explorer renames within one workspace. Never infer a move from a name.

Only an explicit synchronize() or a successful in-app operation updates the index.
Folder notifications are hints. Directory identities, not events, establish continuity.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace

from . import paths, project_folders as tree


@dataclass
class SyncResult:
    moved: dict[str, str] = field(default_factory=dict)
    missing: set[str] = field(default_factory=set)
    blocked: dict[str, str] = field(default_factory=dict)
    watched: tuple[Path, ...] = ()
    issues: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Location:
    identity: str
    folder: bool
    output: str = ""
    history: str = ""
    member: str = ""


@dataclass
class _Index:
    items: dict[str, _Location] = field(default_factory=dict)
    orphan: set[str] = field(default_factory=set)
    blocked: dict[str, str] = field(default_factory=dict)


def _index_file():
    return paths.workspace_path(paths.WORKSPACE_ROOT / ".lab/project-locations.json")


def _read(file: Path) -> _Index:
    if not file.exists():
        return _Index()
    try:
        data = json.loads(file.read_bytes())
        if data["version"] != 1:
            raise ValueError
        items = {paths.project_key(key): _Location(**value) for key, value in data["items"].items()}
        for item in items.values():
            if (type(item.folder) is not bool or not item.identity or
                    not all(isinstance(x, str) for x in (item.identity, item.output, item.history, item.member))):
                raise ValueError
        orphan = {paths.project_key(key) for key in data["orphan"]}
        blocked = {paths.project_key(key): str(message) for key, message in data["blocked"].items()}
        return _Index(items, orphan, blocked)
    except (TypeError, ValueError, AttributeError, KeyError) as exc:
        raise ValueError(f"项目位置记录异常，请从备份恢复后重试。{file}") from exc


def _save(file: Path, state: _Index):
    data = dict(version=1, items={key: asdict(item) for key, item in state.items.items()},
                orphan=sorted(state.orphan), blocked=state.blocked)
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True).encode()
    if file.exists() and file.read_bytes() == payload:
        return
    stream = tempfile.NamedTemporaryFile(dir=file.parent, delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(file)
    finally:
        pending.unlink(missing_ok=True)


@contextmanager
def _locked(file: Path):
    from PySide6.QtCore import QLockFile

    file.parent.mkdir(exist_ok=True)
    lock = QLockFile(str(paths.workspace_path(file.with_suffix(".lock"))))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise ValueError("另一个窗口正在整理项目，请稍后重试。")
    try:
        yield _read(file)
    finally:
        lock.unlock()


def _identity(directory: Path, *, optional=False) -> str:
    # DirEntry.stat() can return a zero file number on Windows. Use Path.lstat()
    # and include birth time where available because file numbers can be reused.
    try:
        info = directory.lstat()
    except FileNotFoundError:
        if optional:
            return ""
        raise
    paths.reject_link(directory, info)
    if not info.st_ino or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"无法确认目录身份，请核对项目位置。{directory}")
    birth = getattr(info, "st_birthtime_ns", info.st_ctime_ns if os.name == "nt" else 0)
    return f"{info.st_dev}:{info.st_ino}:{birth}"


def _mirrors(key):
    return tuple(_identity(path, optional=True) for path in tree._locations(key)[1:])


def _member(directory):
    # Revisions and legitimate copies may share a trial ID. A member is only
    # supporting evidence and never authorizes attaching another path's files.
    file = directory / "source/motionlab_trial.json"
    paths.reject_link(file.parent)
    paths.reject_link(file)
    try:
        record = json.loads(file.read_bytes())
        return f'{record["group_id"]}:{record["trial_id"]}:{record.get("revision", 0)}'
    except FileNotFoundError:
        return ""
    except (ValueError, KeyError, TypeError):
        return "?"


def _check_mirrors(key, item, *, moving=False, actual=None):
    if actual is None:
        actual = _mirrors(key)
    for before, now in zip((item.output, item.history), actual):
        if before != now and (before or moving):
            raise ValueError(f"「{key}」的结果或历史目录已改变，请恢复原目录后重试。")
    return actual


def check_location(key: str) -> None:
    """Protect stale selections even between a directory change and the next scan."""
    state = _read(_index_file())
    if not state.items and not state.blocked and not state.orphan:
        return
    for name, problem in state.blocked.items():
        if key.casefold().startswith(name.casefold() + "/"):
            raise ValueError(problem)
    names = {name.casefold(): name for name in (*state.items, *state.blocked)}
    known = names.get(key.casefold(), key)
    if known in state.blocked:
        raise ValueError(state.blocked[known])
    directory = paths.project_dir(key)
    identity = _identity(directory) if directory.exists() else ""
    if known in state.items:
        item = state.items[known]
        if known != key or item.identity != identity or item.folder:
            raise ValueError(f"「{key}」的位置已改变，请重新打开项目列表。")
        _check_mirrors(key, item)
    elif (identity and any(item.identity == identity for item in state.items.values())
          or key.casefold() in state.orphan and any(_mirrors(key))):
        raise ValueError(f"「{key}」的位置或资料归属待核对，请重新打开项目列表。")


@contextmanager
def local_change(pairs, removed):
    """Publish an in-app rename/delete before its filesystem undo stack commits."""
    file = _index_file()
    if not file.exists():
        yield lambda: None
        return
    with _locked(file) as state:
        updated = {}
        for key, item in state.items.items():
            if key == removed:
                continue
            for source, target in pairs:
                if key == source or key.startswith(source + "/"):
                    if not paths.project_dir(key).exists():
                        raise ValueError(f"「{key}」位置有变，请先重新打开项目列表。")
                    key = target + key[len(source):]
                    break
            if key in updated:
                raise ValueError(f"「{key}」已有位置记录，请先核对同名项目。")
            updated[key] = item
        state.items = updated
        yield lambda: _save(file, state)


def _lock_analysis(stack, old, new):
    from PySide6.QtCore import QLockFile

    from .analysis_run import _runs

    # _exclusive normally recovers pending analysis at the original path. That
    # path is missing here. Do not recreate it or replay a journal on a new owner.
    for key in sorted({old.casefold(): old, new.casefold(): new}.values(), key=str.casefold):
        project, output, _ = tree._locations(key)
        runs = _runs(SimpleNamespace(name=key, project_dir=project, output_dir=output))
        paths.workspace_path(runs).mkdir(parents=True, exist_ok=True)
        lock = QLockFile(str(paths.workspace_path(runs / "analysis.lock")))
        lock.setStaleLockTime(0)
        if not lock.tryLock(0):
            raise ValueError("项目正在分析，请结束任务后重试。")
        stack.callback(lock.unlock)
        if next(runs.glob("*/pending.json"), None):
            raise ValueError(f"分析尚未恢复，请移回「{old}」并重新打开项目。")


def _follow(old: str, new: str, item: _Location, locks: ExitStack, undo: ExitStack):
    source, *before = tree._locations(old)
    target, *after = tree._locations(new)
    if source != target and source.exists():
        raise ValueError(f"原位置「{old}」被占用，请先移走同名副本。")
    if any(a != b and b.exists() for a, b in zip(before, after)):
        raise ValueError("目标已有同名结果或历史，请换一个项目名称。")
    _lock_analysis(locks, old, new)
    if _identity(target) != item.identity:
        raise ValueError("项目位置再次改变，请稍后重试。")
    _check_mirrors(old, item, moving=True)
    tree._apply_edits(undo, old, new, external=True)
    for a, b in zip(before, after):
        tree._relocate(a, b, undo)


def _scan(result: SyncResult):
    groups, found = [""], {}
    for parent in groups:
        try:
            folders, leaves = tree.contents(parent, include_hidden=True)
            groups.extend(folders)
            # Validate each set of parents once. Leaves were enumerated by
            # contents() and _identity reads their file numbers without following links.
            output = paths.workspace_path(paths.OUTPUTS_DIR / parent)
            history = paths.workspace_path(paths.WORKSPACE_ROOT / ".lab/history" / parent)
        except (ValueError, OSError) as exc:
            if not parent:
                raise
            result.blocked[parent] = str(exc)
            continue
        for key in folders + leaves:
            try:
                directory = paths.PROJECTS_DIR / key
                identity = _identity(directory)
                if key in folders:
                    found[key] = _Location(identity, True)
                else:
                    found[key] = _Location(identity, False, _identity(output / directory.name, optional=True),
                                           _identity(history / directory.name, optional=True), _member(directory))
            except (ValueError, OSError) as exc:
                result.blocked[key] = f"「{key}」无法核对位置。{exc}"
    result.watched = tuple(paths.PROJECTS_DIR / key for key in groups)
    return found


def _orphans(groups, keys):
    """Remember occupied names. Never traverse unrelated build or output trees."""
    orphan = set()
    for group in groups:
        for root in (paths.OUTPUTS_DIR, paths.WORKSPACE_ROOT / ".lab/history"):
            directory = paths.workspace_path(root / group)
            if not directory.is_dir():
                continue
            for path in directory.iterdir():
                try:
                    key = paths.project_key(path.relative_to(root).as_posix()).casefold()
                except ValueError:
                    continue
                if key not in keys:
                    orphan.add(key)
    return orphan


def _check_nested(key, missing):
    """A move into another project must not silently become a batch import."""
    if missing:
        for path in paths.project_dir(key).iterdir():
            paths.reject_link(path)
            if path.is_dir() and _identity(path) in missing:
                raise ValueError(f"其他项目或文件夹被放进了当前项目，请先移出「{path.name}」。")


def synchronize() -> SyncResult:
    """Refresh at startup, on activation, or after coalesced directory changes."""
    paths.ensure_workspace()
    result = SyncResult()
    file = _index_file()
    with _locked(file) as state, ExitStack() as locks, ExitStack() as rollback:
        found = _scan(result)
        owners = {entry.identity: key for key, entry in state.items.items()}
        previous = {key.casefold(): key for key in state.items}
        counts = Counter(item.identity for item in found.values())
        members = Counter(item.member for item in found.values())
        recorded = {item.member for item in state.items.values()}
        missing = owners.keys() - counts.keys()
        updated = {}
        for key, item in found.items():
            old = owners.get(item.identity)
            prior = state.items.get(old)
            occupant = previous.get(key.casefold())
            try:
                if any(key.startswith(blocked + "/") for blocked in result.blocked):
                    raise ValueError("请先核对上级文件夹。")
                if counts[item.identity] != 1:
                    raise ValueError("存在多份目录记录，请先核对项目位置。")
                if occupant and occupant != old and not (item.folder and state.items[occupant].folder):
                    raise ValueError("此位置属于另一份项目，请先将新放入的副本移到其他位置。")
                if prior and prior.folder != item.folder:
                    raise ValueError("目录类型有变，请恢复原项目结构。")
                if not prior and key.casefold() in state.orphan and any(_mirrors(key)):
                    raise ValueError("此名称已有其他结果或历史，请改用新名称。")
                if not item.folder:
                    _check_nested(key, missing)
                    if prior and prior.member and item.member != prior.member:
                        raise ValueError("测量标识有变，请核对该项目的原始记录。")
                    if (not prior and item.member and item.member != "?"
                            and (members[item.member] > 1 or item.member in recorded)):
                        raise ValueError("存在相同测量记录，请将副本移出后在软件内另存项目副本。")
                    if old and old != key:
                        if item.member == "?":
                            raise ValueError("无法读取测量记录，请核对项目目录。")
                        with ExitStack() as undo:
                            _follow(old, key, prior, locks, undo)
                            rollback.enter_context(undo.pop_all())
                        item = _Location(item.identity, False, prior.output, prior.history, item.member)
                    elif prior:
                        _check_mirrors(key, prior, actual=(item.output, item.history))
                if old and old != key:
                    result.moved[old] = key
                updated[key] = item
            except (ValueError, OSError) as exc:
                result.blocked[key] = f"「{key}」暂不能同步。{exc}"

        for key, prior in state.items.items():
            if key in updated or key in result.moved:
                continue
            if not prior.folder:
                if not counts[prior.identity]:
                    result.missing.add(key)
                if key not in result.blocked:
                    try:
                        if paths.project_dir(key).exists():
                            result.blocked[key] = f"无法识别「{key}」，请检查原项目目录和访问权限。"
                    except (ValueError, OSError) as exc:
                        result.blocked[key] = f"「{key}」位置异常。{exc}"
                # Never remove output/history merely because a project disappeared.
                if prior.output or prior.history or counts[prior.identity] or key in result.blocked:
                    updated[key] = prior
        groups = ["", *(key for key, item in updated.items() if item.folder and key not in result.blocked)]
        orphan = _orphans(groups, {key.casefold() for key in updated})
        _save(file, _Index(updated, orphan, result.blocked))
        rollback.pop_all()
    result.issues = tuple(result.blocked.values())
    return result
