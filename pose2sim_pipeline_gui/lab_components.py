"""Local diagnostics and bounded maintenance of optional MotionLab runtimes."""

from __future__ import annotations

import os
import shutil
import stat
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import acceleration as gpu
from . import forcepose_runtime as force
from . import kineo_runtime as kineo
from .paths import CODE_ROOT, SPORTS3D_PYTHON, WORKSPACE_ROOT

NAMES = {"force": "ForcePose", "kineo": "Kineo", "cuda": "CUDA"}


def external_force() -> bool:
    return bool(os.environ.get("POSE2SIM_FORCEPOSE_PYTHON")) or force.FORCEPOSE_PYTHON != force.VENV_PYTHON


def has_moge() -> bool:
    return (kineo.MOGE / "moge").is_dir() and kineo.MODEL.is_file()


def installed(key: str) -> bool:
    """Presence only. Verification is an explicit action as it can initialize a GPU."""
    if key == "cuda":
        return gpu.DLL_FILE.is_file() and gpu.OVERLAY.is_dir()
    if key == "kineo":
        return kineo.PYTHON.is_file() and (kineo.KINEO / "kineo").is_dir()
    if key == "force":
        return force.FORCEPOSE_PYTHON.is_file() and (force.REPO_DIR / "common/model_poseformer.py").is_file()
    raise ValueError("未知组件。")


def file_stamp(paths):
    """Invalidate session checks on normal replacement, modification and removal."""
    stamps = []
    for path in paths:
        try:
            st = path.stat()
            stamps.append((path, st.st_ino, st.st_size, st.st_mtime_ns))
        except OSError:
            stamps.append((path, None))
    return tuple(stamps)


def diagnostic_stamp(key):
    if key == "force":
        python = force.FORCEPOSE_PYTHON
        files = [force.WEIGHTS_PATH, force.REPO_DIR / "common/model_poseformer.py", force.WORKER]
    elif key == "kineo":
        python = kineo.PYTHON
        files = [kineo.MODEL, kineo.KINEO / "kineo", kineo.MOGE / "moge"]
        for folder in files[1:]:
            files.extend(sorted(folder.rglob("*.py")))
    elif key == "cuda":
        from .live_models import model_files

        python = SPORTS3D_PYTHON
        files = [gpu.DLL_FILE, gpu.OVERLAY, *model_files()]
        files.extend((gpu.OVERLAY / "onnxruntime/capi").glob("*.dll"))
        try:
            folder = Path(gpu.DLL_FILE.read_text(encoding="utf-8-sig").strip())
            if folder.is_absolute():
                files.extend(folder / name for name in gpu.DLL_NAMES)
        except (OSError, UnicodeError):
            pass
    else:
        raise ValueError("未知组件。")
    root = python.parent.parent if python.parent.name.lower() == "scripts" else python.parent
    return file_stamp([python, root / "Lib/site-packages", *files])


def run_kineo(log, stop, *, install=False, moge=False):
    from .kineo_bridge import _run

    command = [
        str(SPORTS3D_PYTHON),
        "-B",
        "-m",
        "pose2sim_pipeline_gui.kineo_runtime",
        "install" if install else "check",
    ]
    if install:
        validate_install("kineo")
    if moge:
        command.append("--moge")
    _run(command, CODE_ROOT, log, stop)


def run_cuda():
    from .live_models import ensure_live_models

    if not installed("cuda"):
        raise FileNotFoundError("请先配置 CUDA。")
    dlls = Path(gpu.DLL_FILE.read_text(encoding="utf-8-sig").strip())
    if not dlls.is_absolute() or any(not (dlls / name).is_file() for name in gpu.DLL_NAMES):
        raise FileNotFoundError("CUDA 运行库缺失，请重新指定库目录。")
    gpu._probe_cuda(SPORTS3D_PYTHON, gpu.OVERLAY, dlls, ensure_live_models(download=False)["pose"])


@dataclass(frozen=True)
class Diagnostic:
    key: str
    ok: bool
    message: str
    detail: str = ""
    force_status: force.ForcePoseEnvironment | None = None


def diagnose(key, log, stop):
    """Call the same import, integrity and model loading checks used for analysis."""
    log(f"正在检查 {NAMES[key]}…")
    try:
        if key == "force":
            status = force.check_forcepose_environment()
            details = "\n".join(f"{name}　{value}" for name, value in status.details.items())
            return Diagnostic(key, status.ready, status.message, details, status)
        if key == "kineo":
            moge = has_moge()
            run_kineo(log, stop, moge=moge)
            return Diagnostic(
                key, True, "解算组件与 MoGe 已核验" if moge else "解算组件已核验 · 使用已有内参"
            )
        if key == "cuda":
            run_cuda()
            return Diagnostic(key, True, "RTMPose 显卡试算通过")
    except Exception as exc:
        if stop.is_set():
            raise
        return Diagnostic(key, False, f"{NAMES[key]} 检查未通过，请查看组件详情", str(exc))
    raise ValueError("未知组件。")


def _link(path: Path) -> bool:
    info = path.lstat()
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _fixed_location(root: Path, path: Path):
    """No user-supplied paths, symlinks, NTFS junctions or redirected ancestors."""
    if (
        not root.is_absolute()
        or not path.is_relative_to(root)
        or root.resolve() != root
        or ".." in path.parts
    ):
        raise ValueError(f"环境路径异常，已停止操作。{path}")
    current = root
    for part in path.relative_to(root).parts:
        current = current / part
        if os.path.lexists(current) and _link(current):
            raise ValueError(f"环境包含链接或重定向，已停止操作。{current}")


def validate_install(key: str):
    """Only the dedicated workspace interpreter is eligible for package changes."""
    if key == "cuda":
        if gpu.OVERLAY != gpu.HOME / "cuda12/python" or gpu.DLL_FILE != gpu.HOME / "cuda12/dlls.txt":
            raise ValueError("CUDA 扩展位置异常。")
        for path in (gpu.OVERLAY, gpu.DLL_FILE):
            _fixed_location(gpu.HOME, path)
        return
    if key == "kineo":
        for path in (kineo.PYTHON, kineo.KINEO / "kineo", kineo.MOGE / "moge", kineo.MODEL):
            _fixed_location(WORKSPACE_ROOT, path)
        env = kineo.VENV
    elif key == "force":
        for path in (force.REPO_DIR / "common/model_poseformer.py", force.WEIGHTS_PATH):
            _fixed_location(WORKSPACE_ROOT, path)
        if external_force():
            return
        _fixed_location(WORKSPACE_ROOT, force.VENV_PYTHON)
        env = force.VENV
    else:
        raise ValueError("未知组件。")
    if env.exists() and any(env.iterdir()):
        cfg = env / "pyvenv.cfg"
        if not cfg.is_file() or _link(cfg):
            raise ValueError(f"目标目录含有其他内容，请先核对并备份。{env}")
        _fixed_location(env, env / "Lib/site-packages")


@dataclass(frozen=True)
class Removal:
    key: str
    path: Path
    identity: tuple[int, int, int]


def removal_target(key: str) -> Removal:
    """Return a fixed runtime only. Never accept an arbitrary path from a dialog."""
    if key == "force" and external_force():
        raise ValueError("此解释器由外部环境管理，MotionLab 无法移除。")
    if key == "cuda":
        path = gpu.HOME / "cuda12"
        validate_install(key)
        if str(gpu.OVERLAY) in sys.path:
            raise ValueError("扩展正在使用。请先选择仅用 CPU，重启后再移除。")
        if not path.is_dir():
            raise ValueError("没有已安装的独立扩展。")
        entries = {"python", "dlls.txt"}
        if not (path / "python/onnxruntime/capi/onnxruntime_providers_cuda.dll").is_file():
            raise ValueError("无法核实 CUDA 扩展目录，请在组件详情查看位置。")
        if any(
            p.name not in {"bin", "onnxruntime"}
            and not (p.name.startswith("onnxruntime_gpu-") and p.name.endswith(".dist-info"))
            for p in (path / "python").iterdir()
        ):
            raise ValueError("扩展目录有额外内容，已保留原目录。")
    elif key in ("kineo", "force"):
        path = WORKSPACE_ROOT / "tools" / ("kineo-env" if key == "kineo" else "forcepose-env")
        _fixed_location(WORKSPACE_ROOT, path)
        if not path.is_dir():
            raise ValueError("没有已安装的独立环境。")
        python = path / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if python != (kineo.PYTHON if key == "kineo" else force.VENV_PYTHON):
            raise ValueError("当前组件路径与预期不符，已停止操作。")
        if not all(p.is_file() and not _link(p) for p in (path / "pyvenv.cfg", python)):
            raise ValueError("无法核实独立虚拟环境，已保留原目录。")
        # Do not infer ownership merely from a venv-like name.
        markers = ("kornia", "roma") if key == "kineo" else ("timm", "einops")
        if not all((path / "Lib/site-packages" / name / "__init__.py").is_file() for name in markers):
            raise ValueError("无法核实此目录的组件归属，已保留原目录。")
        entries = {
            ".gitignore",
            ".lock",
            "CACHEDIR.TAG",
            "pyvenv.cfg",
            "Lib",
            "Scripts",
            "Include",
            "share",
            "lib",
            "bin",
            "include",
        }
    else:
        raise ValueError("仅允许移除独立环境。")
    if any(item.name not in entries for item in path.iterdir()):
        raise ValueError("环境目录中有其他文件，请先备份并核对。")
    protected = [
        WORKSPACE_ROOT,
        CODE_ROOT,
        Path(sys.executable),
        SPORTS3D_PYTHON,
        force.WEIGHTS_PATH,
        kineo.MODEL,
    ]
    if key != "force":
        protected.append(force.FORCEPOSE_PYTHON)
    if key != "kineo":
        protected.append(kineo.PYTHON)
    if gpu.DLL_FILE.is_file():
        protected.append(Path(gpu.DLL_FILE.read_text(encoding="utf-8-sig").strip()))
    if any(p.resolve().is_relative_to(path) for p in protected):
        raise ValueError("当前程序或其他组件仍在引用该目录，已停止移除。")
    meta = path.stat()
    return Removal(key, path, (meta.st_dev, meta.st_ino, meta.st_ctime_ns))


def _validate_tree(path):
    # Workspaces may have additional links even inside otherwise ordinary venvs.
    for entry in path.iterdir():
        if _link(entry):
            raise ValueError(f"环境内有链接，已保留目录。{entry}")
        if entry.is_dir():
            _validate_tree(entry)
        elif (
            entry.suffix.lower()
            in {
                ".bin",
                ".pt",
                ".ckpt",
                ".safetensors",
                ".mot",
                ".trc",
                ".osim",
                ".mp4",
                ".mov",
                ".mkv",
            }
            or (entry.suffix.lower() == ".pth" and entry.stat().st_size > 131072)
            or (
                entry.suffix.lower() == ".onnx"
                and not (
                    entry.parent == gpu.OVERLAY / "onnxruntime/datasets"
                    and entry.name in {"logreg_iris.onnx", "mul_1.onnx", "sigmoid.onnx"}
                )
            )
        ):
            raise ValueError(f"环境内有模型或项目文件，请先备份。{entry}")


def remove_runtime(plan: Removal):
    """Recheck after user confirmation and immediately before detaching the runtime."""
    if removal_target(plan.key) != plan:
        raise ValueError("环境在确认后已变化，请重新核对。")
    _validate_tree(plan.path)
    if removal_target(plan.key) != plan:
        raise ValueError("环境在检查时已变化，请重新核对。")
    detached = plan.path.with_name(f".{plan.path.name}-remove-{uuid.uuid4().hex}")
    plan.path.rename(detached)
    try:
        if _link(detached) or detached.stat().st_ino != plan.identity[1]:
            raise ValueError(f"目录发生变化，已停止清理。{detached}")
        shutil.rmtree(detached)
    except OSError as exc:
        raise OSError(f"环境已从 MotionLab 移除，部分文件仍被占用。关闭相关进程后请检查 {detached}") from exc
