"""Optional per-user ONNX Runtime overlay. Never replace the working CPU environment."""

from __future__ import annotations

import os
import sys
from pathlib import Path

HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MotionLab"
OVERLAY = HOME / "cuda12" / "python"
DLL_FILE = HOME / "cuda12" / "dlls.txt"


def enable_cuda() -> str:
    if os.environ.get("MOTIONLAB_CPU") == "1" or (HOME / "cpu-only").exists():
        return "已选 CPU"
    if not DLL_FILE.is_file() or not (OVERLAY / "onnxruntime/capi/onnxruntime_providers_cuda.dll").is_file():
        return "默认运行时 · 未配置 CUDA 扩展"
    try:
        dlls = Path(DLL_FILE.read_text(encoding="utf-8-sig").strip())
        if not all((dlls / f).is_file() for f in ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll")):
            return "CUDA 运行库缺失 · 使用默认运行时"
        if str(OVERLAY) not in sys.path:
            sys.path.insert(0, str(OVERLAY))
        import onnxruntime as ort

        ort.preload_dlls(directory=str(dlls))
        if "CUDAExecutionProvider" in ort.get_available_providers():
            # Pose2Sim may spawn its own Python workers on Windows.
            paths = os.environ.get("PATH", "").split(os.pathsep)
            if str(dlls) not in paths:
                os.environ["PATH"] = os.pathsep.join([str(dlls), *paths])
            return f"ONNX {ort.__version__} · CUDA 已加载"
        return "未发现 CUDA 后端"
    except (OSError, ValueError, RuntimeError, ImportError, AttributeError) as exc:
        if str(OVERLAY) in sys.path:
            sys.path.remove(str(OVERLAY))
        return f"CUDA 加载失败 · {exc}"


DLL_NAMES = ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll", "cublasLt64_12.dll")
GPU_WHEEL_HASH = "054282614c2fc9a4a27d74242afbae706a410f1f63cc35bc72f99709029a5ba4"


def _probe_cuda(python, overlay, dlls, model):
    """Run in a child so a failed DLL load cannot pollute the GUI's CPU runtime."""
    import subprocess

    script = """
import sys
import numpy as np
sys.path.insert(0,sys.argv[1])
import onnxruntime as ort
ort.preload_dlls(directory=sys.argv[2])
session = ort.InferenceSession(sys.argv[3],providers=[("CUDAExecutionProvider",{"cudnn_conv_algo_search":"HEURISTIC"})])
if session.get_providers()[0] != "CUDAExecutionProvider":
    raise RuntimeError("CUDAExecutionProvider unavailable")
x=session.get_inputs()[0]
batch=np.zeros([i if isinstance(i,int) and i>0 else 1 for i in x.shape],np.float32)
outputs=session.run(None,{x.name:batch})
if not outputs or not all(np.isfinite(v).all() for v in outputs):
    raise RuntimeError("Invalid RTMPose predictions")
print("RTMPose CUDA OK")
"""
    result = subprocess.run(
        [str(python), "-B", "-c", script, str(overlay), str(dlls), str(model)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=100,
    )
    if result.returncode or "RTMPose CUDA OK" not in result.stdout:
        raise RuntimeError("CUDA 试算失败，保留原配置。\n" + (result.stderr or result.stdout)[-800:])


def setup_cuda(dlls: Path, log):
    import subprocess
    import tempfile
    from .paths import SPORTS3D_PYTHON
    from .live_models import ensure_live_models

    dlls = dlls.resolve()
    missing = [name for name in DLL_NAMES if not (dlls / name).is_file()]
    if missing:
        raise ValueError("请选择包含 CUDA 12 和 cuDNN 9 的库目录。缺少 " + ", ".join(missing))
    if sys.platform != "win32" or sys.version_info[:2] != (3, 11):
        raise ValueError("请在 Windows x64 安装版中配置此扩展。")
    model = ensure_live_models()["pose"]
    OVERLAY.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OVERLAY.parent) as tmp:
        staged = Path(tmp) / "python"
        if not OVERLAY.exists():
            log("正在下载并校验独立的 ONNX Runtime GPU 组件…")
            requirements = Path(tmp) / "requirements.txt"
            requirements.write_text("onnxruntime-gpu==1.23.2 --hash=sha256:" + GPU_WHEEL_HASH, encoding="ascii")
            result = subprocess.run(
                [
                    str(SPORTS3D_PYTHON),
                    "-m",
                    "pip",
                    "install",
                    "--no-deps",
                    "--index-url",
                    "https://pypi.org/simple",
                    "--only-binary=:all:",
                    "--require-hashes",
                    "--target",
                    str(staged),
                    "-r",
                    str(requirements),
                ],
                capture_output=True,
                timeout=1200,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                raise ValueError("无法安装 GPU 扩展。\n" + result.stderr[-700:])
        log("正在使用 RTMPose 验证 NVIDIA 推理…")
        _probe_cuda(SPORTS3D_PYTHON, OVERLAY if OVERLAY.exists() else staged, dlls, model)
        if not OVERLAY.exists():
            staged.rename(OVERLAY)
        new_path = Path(tmp) / "dlls.txt"
        new_path.write_text(str(dlls), encoding="utf-8")
        new_path.replace(DLL_FILE)
