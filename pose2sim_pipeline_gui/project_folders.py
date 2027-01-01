"""Physical project folders, including plain directories created in Explorer.

Pose2Sim batch directories are opaque projects, including all their nested trials.
The same relative key locates a project, its output and its history. Only the
active configuration is rebased. Capture provenance and former versions stay intact.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import toml

from . import paths

FOLDER = ".motionlab-folder"
HIDDEN = ".motionlab-hidden"
_MARK = b"MotionLab 1\n"


def _locations(key: str) -> tuple[Path, Path, Path]:
    return (paths.project_dir(key), paths.output_dir(key),
            paths.workspace_path(paths.WORKSPACE_ROOT / ".lab/history" / paths.project_key(key)))


def _marked(directory: Path, marker: str) -> bool:
    file = directory / marker
    try:
        info = file.lstat()
    except FileNotFoundError:
        return False
    paths.reject_link(file, info)
    if info.st_size != len(_MARK) or file.read_bytes() != _MARK:
        raise ValueError(f"项目标记异常，请核对文件。{file}")
    return True


def _mark(directory: Path, marker: str) -> None:
    with (directory / marker).open("xb") as stream:
        stream.write(_MARK)


def is_folder(key: str) -> bool:
    return not key or is_category(paths.project_dir(key))


def is_category(directory: Path) -> bool:
    """Use the same category boundary for the picker and batch result paths."""
    paths.reject_link(directory)
    return _kind(directory) == FOLDER


def hidden(key: str) -> bool:
    return _marked(paths.project_dir(key), HIDDEN)


def _folder(key: str) -> Path:
    if not key:
        return paths.workspace_path(paths.PROJECTS_DIR)
    directory = paths.project_dir(key)
    while directory != paths.PROJECTS_DIR:
        if not is_category(directory):
            raise ValueError(f"请选择项目列表中的文件夹。{key}")
        directory = directory.parent
    return paths.PROJECTS_DIR / key


def check_project_key(key: str) -> None:
    """Disallow writing into a batch, a project's internal paths or a category."""
    from .project_locations import check_location

    key = paths.project_key(key)
    _folder(key.rpartition("/")[0])
    if is_folder(key):
        raise ValueError(f"「{key}」是文件夹，请选择其中的项目。")
    check_location(key)


def _looks_like_project(directory: Path) -> bool:
    return directory.is_dir() and any((directory / item).exists() for item in (
        "Config.toml", "videos", "source/videos", "source/motionlab_trial.json",
        "kinematics", "pose-3d", "calibration", "forcepose",
    ))


def _kind(directory: Path) -> str:
    if not directory.is_dir():
        return ""
    if _marked(directory, FOLDER):
        return FOLDER
    # A batch root (including an old Config.toml-only project) is opaque.
    # Never inspect its trial directories as separate projects.
    if _looks_like_project(directory):
        return "project"
    for item in directory.iterdir():
        paths.reject_link(item)
        if not item.is_dir():
            return ""
    return FOLDER


def _project(key: str) -> Path:
    check_project_key(key)
    directory = paths.project_dir(key)
    if not _looks_like_project(directory):
        raise ValueError(f"无法识别项目，请核对原始目录。{key}")
    return directory


def contents(parent: str = "", *, include_hidden=False) -> tuple[list[str], list[str]]:
    """Return visible folders and projects, both relative to the project root."""
    folder = _folder(parent)
    groups, leaves = [], []
    if not folder.exists():
        return groups, leaves
    for child in folder.iterdir():
        if child.name.startswith("."):
            continue
        key = child.relative_to(paths.PROJECTS_DIR).as_posix()
        try:
            paths.project_leaf(child.name)
            paths.reject_link(child)
            kind = _kind(child)
            if kind == FOLDER:
                groups.append(key)
            elif kind and (not _marked(child, HIDDEN) or include_hidden):
                leaves.append(key)
        except (ValueError, OSError):
            # An inaccessible entry cannot make unrelated projects unavailable.
            continue
    return sorted(groups, key=str.casefold), sorted(leaves, key=str.casefold)


def _walk():
    pending = [""]
    while pending:
        groups, leaves = contents(pending.pop())
        yield groups, leaves
        pending.extend(groups)


def folders() -> list[str]:
    return sorted((key for groups, _ in _walk() for key in groups), key=str.casefold)


def projects() -> list[str]:
    return sorted((key for _, leaves in _walk() for key in leaves), key=str.casefold)


def available(key: str) -> None:
    key = paths.project_key(key)
    _folder(key.rpartition("/")[0])
    if any(p.exists() for p in _locations(key)):
        raise FileExistsError(f"已有同名项目、文件夹、结果或历史资料，请换一个名称。{key}")


def create_folder(key: str) -> None:
    paths.ensure_workspace()
    available(key)
    directory = paths.project_dir(key)
    directory.mkdir()
    try:
        _mark(directory, FOLDER)
    except Exception:
        directory.rmdir()
        raise


def hide(key: str) -> None:
    _mark(_project(key), HIDDEN)


def restore(key: str) -> None:
    directory = _project(key)
    if _marked(directory, HIDDEN):
        (directory / HIDDEN).unlink()


def _check_tree(directory: Path) -> None:
    """Reject junctions, symlinks and unreadable entries before changing any tree."""
    pending = [directory]
    while pending:
        # A long recording can have thousands of per-frame pose files. On
        # Windows a DirEntry already carries the required attribute bits.
        with os.scandir(pending.pop()) as entries:
            for child in entries:
                paths.reject_link(child.path, child.stat(follow_symlinks=False))
                if child.is_dir(follow_symlinks=False):
                    pending.append(Path(child.path))


def _check_project(key: str, *, mirrors: str = "") -> list[Path]:
    from .project_state import _child_project_dirs
    from .results_export import RESULT_DIRECTORIES, ROOT_RESULT_FILES

    project = paths.project_dir(key)
    _, output, history = _locations(mirrors or key)
    for directory in (project, output, history):
        if directory.exists():
            _check_tree(directory)
    children = _child_project_dirs(project)
    # The shared outputs root also contains installers, private QA and build data.
    # A matching project basename alone never grants access to arbitrary folders.
    if output.exists():
        allowed = {"index.html", "reports", "metrics", "captures", "forcepose", "_root",
                   *RESULT_DIRECTORIES, *ROOT_RESULT_FILES, *(c.name for c in children)}
        for item in output.iterdir():
            if item.name not in allowed:
                raise ValueError(f"结果目录中有未识别的资料，请先核对归属。{item}")
    return [project, *children]


def _children(key: str) -> list[str]:
    """Include hidden projects in folder transactions. Never discard unknown data."""
    directory, output, history = _locations(key)
    _folder(key)
    children = []
    for path in directory.iterdir():
        if path.name == FOLDER:
            continue
        paths.reject_link(path)
        if not path.is_dir():
            raise ValueError(f"文件夹中有未归类的资料，请先将其移出。{path}")
        children.append(paths.project_key(f"{key}/{path.name}"))
    for root in (output, history):
        if root.exists():
            for item in root.iterdir():
                paths.reject_link(item)
                if f"{key}/{item.name}" not in children:
                    raise ValueError(f"有无法对应到项目的资料，请先核对。{item}")
    return children


def _contained(key: str):
    if is_folder(key):
        for child in _children(key):
            yield from _contained(child)
    else:
        _project(key)
        yield key


def _config_bytes(raw: bytes, target: Path) -> bytes:
    """Change one TOML value, retaining comments, custom fields and line endings."""
    text = raw.decode("utf-8-sig")
    config = toml.loads(text)
    current = config.get("project", {}).get("project_dir")
    if current is None or current == str(target):
        return raw
    # Validate the complete parsed result before publication. Refuse ambiguous
    # or nonstandard layouts rather than silently rewriting the rest of a file.
    config["project"]["project_dir"] = str(target)
    value = json.dumps(str(target), ensure_ascii=False)
    for match in re.finditer(r"""(?m)^[ \t]*(?:project\.)?project_dir[ \t]*=[ \t]*("(?:[^"\\\r\n]|\\.)*"|'[^'\r\n]*')""", text):
        edited = text[:match.start(1)] + value + text[match.end(1):]
        if toml.loads(edited) == config:
            return edited.encode("utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf-8")
    raise ValueError(f"无法安全更新项目路径，请检查 Config.toml 中的 project_dir。{target.name}")


def _kineo_edits(trial: Path, target: Path, old: bytes, new: bytes):
    """Keep one verified calibration undo point valid through a path-only change."""
    pointer = trial / ".kineo/active.json"
    if not pointer.is_file():
        return
    original = pointer.read_bytes()
    record = json.loads(original)
    if record.get("config") != hashlib.sha256(old).hexdigest():
        return
    info = record.get("old_config")
    if info:
        run = record["run"]
        if not re.fullmatch("[0-9a-f]{32}", run):
            raise ValueError("校准记录异常，请核对标定备份。")
        file = pointer.parent / run / "previous_config.bin"
        if not file.is_file():
            return
        before = file.read_bytes()
        if info["digest"] != hashlib.sha256(before).hexdigest():
            return
        after = _config_bytes(before, target)
        if before != after:
            yield file, before, after
            info["digest"] = hashlib.sha256(after).hexdigest()
    record["config"] = hashlib.sha256(new).hexdigest()
    yield pointer, original, json.dumps(record).encode()


def _edits(source: Path, destination: Path, trials: list[Path], *, original: Path | None = None):
    manifest = source / "source/motionlab_inputs.json"
    old_manifest = manifest.read_bytes() if manifest.is_file() else None
    signatures = json.loads(old_manifest) if old_manifest is not None else {}
    changed = False
    for trial in trials:
        file = trial / "Config.toml"
        if not file.is_file():
            continue
        old = file.read_bytes()
        new = _config_bytes(old, destination / trial.relative_to(source))
        if old != new:
            yield file, old, new
            yield from _kineo_edits(trial, destination / trial.relative_to(source), old, new)
            name = file.relative_to(source).as_posix()
            # Never validate an already modified input by moving it.
            if signatures.get(name) == hashlib.sha256(old).hexdigest():
                signatures[name] = hashlib.sha256(new).hexdigest()
                changed = True
    if changed:
        yield manifest, old_manifest, json.dumps(signatures, ensure_ascii=False, indent=2).encode()
    original = original or source
    force = paths.OUTPUTS_DIR / original.relative_to(paths.PROJECTS_DIR) / "forcepose"
    if force.is_dir():
        from .lab_force import relocation_evidence

        for file, before, after in relocation_evidence(original, destination):
            if not paths.workspace_path(file).is_relative_to(force):
                raise ValueError("受力结果不在本次项目目录中。")
            yield file, before, after


def _replace(file: Path, data: bytes, stamp: os.stat_result) -> None:
    stream = tempfile.NamedTemporaryFile(dir=file.parent, delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            stream.write(data)
        os.utime(pending, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        pending.replace(file)
    finally:
        pending.unlink(missing_ok=True)


def _relocate(source: Path, dest: Path, undo: ExitStack) -> None:
    """Rename on the same volume. No recursive copy/delete fallback."""
    from .lab_projects import _publish_project

    if dest.exists() and source != dest:
        raise FileExistsError(f"目标已存在，请更换名称。{dest}")
    if not source.exists():
        return
    missing = []
    parent = dest.parent
    while not parent.exists():
        missing.append(parent)
        parent = parent.parent
    for path in reversed(missing):
        path.mkdir()
        undo.callback(path.rmdir)
    if source == dest:  # Windows case-only rename.
        source.rename(dest)
    else:
        # A freshly written report or provenance receipt may still be held
        # briefly on Windows. Keep the existing bounded, no-overwrite retry.
        _publish_project(source, dest)
    undo.callback(dest.rename, source)


def _apply_edits(undo: ExitStack, old: str, new: str, *, external=False) -> None:
    trials = _check_project(new if external else old, mirrors=old)
    edits = _edits(trials[0], paths.project_dir(new), trials, original=paths.project_dir(old))
    for file, before, after in edits:
        if before is None:
            with file.open("xb") as stream:
                undo.callback(file.unlink)
                stream.write(after)
            continue
        stamp = file.stat()
        _replace(file, after, stamp)
        undo.callback(_replace, file, before, stamp)


def _locks(stack: ExitStack, names: list[str]) -> None:
    from .analysis_run import _exclusive
    from .workspace import ProjectWorkspace

    for name in sorted(names, key=str.casefold):
        stack.enter_context(_exclusive(ProjectWorkspace(name)))


def _transfer(pairs: list[tuple[str, str]], *, dissolve_key: str = "") -> None:
    from .project_locations import local_change

    projects_to_move = {}
    for old, new in pairs:
        if paths.project_dir(old) != paths.project_dir(new):
            available(new)
        for project in _contained(old):
            projects_to_move[project] = new + project[len(old):]
    with ExitStack() as locks, ExitStack() as undo:
        commit = locks.enter_context(local_change(pairs, dissolve_key))
        _locks(locks, list(projects_to_move))
        for old, new in projects_to_move.items():
            _apply_edits(undo, old, new)
        for old, new in pairs:
            for source, dest in zip(_locations(old), _locations(new)):
                _relocate(source, dest, undo)
        if dissolve_key:
            directory, output, history = _locations(dissolve_key)
            for mirror in (output, history):
                if mirror.exists():
                    mirror.rmdir()
                    undo.callback(mirror.mkdir)
            if _marked(directory, FOLDER):
                (directory / FOLDER).unlink()
                undo.callback(_mark, directory, FOLDER)
            directory.rmdir()
            undo.callback(directory.mkdir)
        commit()
        undo.pop_all()


def move(key: str, target_key: str) -> None:
    """Move or rename a project or category using a complete destination key."""
    old, new = paths.project_key(key), paths.project_key(target_key)
    if old == new:
        return
    if paths.project_dir(old) in paths.project_dir(new).parents:
        raise ValueError("不能将文件夹移动到自身或下级目录。")
    _transfer([(old, new)])


def dissolve(key: str) -> None:
    """Remove only the category. Refuse to merge any colliding child projects."""
    key = paths.project_key(key)
    prefix = key.rpartition("/")[0]
    _transfer([(child, (Path(prefix) / Path(child).name).as_posix())
               for child in _children(key)], dissolve_key=key)


def remove(key: str) -> None:
    """Permanently remove one confirmed local project. Never follow source metadata."""
    from .project_locations import local_change

    key = paths.project_key(key)
    _project(key)
    with ExitStack() as locks, ExitStack() as undo:
        commit = locks.enter_context(local_change([], key))
        _locks(locks, [key])
        _check_project(key)
        # First detach all trees as one reversible operation. An in-use directory
        # must not destroy the originals before failing on the report tree.
        parent = paths.workspace_path(paths.WORKSPACE_ROOT / ".lab")
        stage = Path(tempfile.mkdtemp(prefix="deleting-", dir=parent))
        undo.callback(stage.rmdir)
        for src, name in zip(_locations(key), ("project", "outputs", "history")):
            _relocate(src, stage / name, undo)
        commit()
        undo.pop_all()
    try:
        shutil.rmtree(stage)
    except OSError as exc:
        raise OSError(f"项目已移出列表，部分文件未能删除。请关闭占用文件后核对 {stage}") from exc
