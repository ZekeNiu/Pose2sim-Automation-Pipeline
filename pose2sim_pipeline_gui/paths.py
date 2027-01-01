from __future__ import annotations

import os
import re
import stat
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = Path(os.environ.get("POSE2SIM_WORKSPACE") or CODE_ROOT).expanduser().resolve()
PROJECTS_DIR = WORKSPACE_ROOT / "projects"
OUTPUTS_DIR = WORKSPACE_ROOT / "outputs"
ASSETS_DIR = WORKSPACE_ROOT / "assets"
CHECKERBOARD_DIR = ASSETS_DIR / "checkerboards"
GENERATED_CHECKERBOARD_DIR = CHECKERBOARD_DIR / "generated"
DEFAULT_SPORTS3D_PYTHON = Path(r"D:\Application\Anaconda\envs\sports3d\python.exe")
SPORTS3D_PYTHON = Path(os.environ.get("POSE2SIM_GUI_PYTHON", str(DEFAULT_SPORTS3D_PYTHON)))

WINDOWS_INVALID_CHARS = r'<>:"/\|?*'


def ensure_workspace() -> None:
    for directory in (PROJECTS_DIR, OUTPUTS_DIR, GENERATED_CHECKERBOARD_DIR):
        workspace_path(directory).mkdir(parents=True, exist_ok=True)


def sanitize_project_name(name: str) -> str:
    cleaned = name.strip()
    cleaned = "".join("_" if ch in WINDOWS_INVALID_CHARS else ch for ch in cleaned)
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = cleaned.strip("._ ")
    if not cleaned:
        raise ValueError("项目名称不能为空。")
    if cleaned in {".", ".."}:
        raise ValueError("项目名称不能是特殊路径。")
    cleaned = cleaned[:80].rstrip(". ")
    if not cleaned or cleaned in {".", ".."} or Path(cleaned).is_reserved():
        raise ValueError("项目名不能是 Windows 保留名称。")
    return cleaned


def assert_under_workspace(path: Path) -> Path:
    resolved = path.resolve()
    root = WORKSPACE_ROOT.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"路径必须位于工作区内: {resolved}") from exc
    return resolved


def project_leaf(name: str) -> str:
    """Validate one visible name without losing spaces or merging distinct projects."""
    if (not name or name != name.strip() or name.startswith(".") or name.endswith(".")
            or any(ch in WINDOWS_INVALID_CHARS or ord(ch) < 32 for ch in name)
            or len(name) > 80):
        raise ValueError("名称需为 1 至 80 个字符，不能含路径分隔符、首尾空格或首尾句点。")
    if re.fullmatch(r"CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[0-9¹²³]",
                    name.partition(".")[0].rstrip(), re.IGNORECASE):
        raise ValueError("请避开 Windows 保留名称。")
    return name


def project_key(name: str) -> str:
    """One workspace-relative identity across projects, outputs and analysis history."""
    return "/".join(project_leaf(part) for part in name.replace("\\", "/").split("/"))


def reject_link(path: Path | str, info: os.stat_result | None = None) -> None:
    if info is None:
        try:
            info = Path(path).lstat()
        except FileNotFoundError:
            return
    if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError(f"目录中包含链接或重解析点，请移除链接后重试。{path}")


def workspace_path(path: Path) -> Path:
    """Reject aliases even when a junction points back inside the workspace."""
    if not path.is_relative_to(WORKSPACE_ROOT) or ".." in path.parts:
        raise ValueError(f"路径必须位于工作区内。{path}")
    cursor = WORKSPACE_ROOT
    for part in path.relative_to(cursor).parts:
        cursor /= part
        reject_link(cursor)
    if path.resolve() != path:
        raise ValueError(f"路径指向其他位置，请检查工作区。{path}")
    return path


def project_dir(project_name: str) -> Path:
    return workspace_path(PROJECTS_DIR / project_key(project_name))


def output_dir(project_name: str) -> Path:
    return workspace_path(OUTPUTS_DIR / project_key(project_name))
