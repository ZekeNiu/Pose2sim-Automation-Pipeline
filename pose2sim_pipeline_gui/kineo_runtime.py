"""Install and verify the optional, isolated Kineo geometry environment."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import urllib.request

from .paths import SPORTS3D_PYTHON, WORKSPACE_ROOT

TOOLS = WORKSPACE_ROOT / "tools"
KINEO = TOOLS / "kineo"
MOGE = TOOLS / "kineo-moge"
MODEL = TOOLS / "kineo-models" / "moge.pt"
VENV = TOOLS / "kineo-env"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REVISION = "6608d48930c6b003d6a372aeb1706e2a819e3773"
MOGE_REVISION = "07444410f1e33f402353b99d6ccd26bd31e469e8"
KINEO_HASH = "4b4e812f7410c89d9b631aee7bdbb87d2fa6411d5a0c2da1e6b42dcb8442e827"
MOGE_HASH = "ff3f9d88c432421efdc76a6fc0247182332295a3d3cf8b47de1ee116601e02b4"
MODEL_URL = "https://huggingface.co/microsoft/moge-2-vitl/resolve/5d29d9b5bfe84bf9bb6426e0222894818865d5a8/model.pt"
MODEL_HASH = "3eefd4abb2102f38f12b2d1992e5ff15e4923e5431c67dd494afe157e0111cd5"
MODEL_SIZE = 1305030700


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_source(directory: Path, expected: str) -> None:
    h = hashlib.sha256()
    for file in sorted(directory.rglob("*.py"), key=lambda f: f.relative_to(directory).as_posix()):
        name = file.relative_to(directory).as_posix()
        contents = file.read_bytes().replace(b"\r\n", b"\n")
        h.update(name.encode() + b"\0" + hashlib.sha256(contents).digest())
    if h.hexdigest() != expected:
        raise ValueError(f"缺少源码或与已核验版本不符，请检查 {directory}。")


def verify_runtime(moge: bool) -> None:
    if not PYTHON.is_file():
        raise FileNotFoundError("请先按 docs/Kineo说明.md 安装独立解算环境。")
    verify_source(KINEO / "kineo", KINEO_HASH)
    if moge:
        verify_source(MOGE / "moge", MOGE_HASH)
        if not MODEL.is_file() or MODEL.stat().st_size != MODEL_SIZE or digest(MODEL) != MODEL_HASH:
            raise ValueError("MoGe 权重缺失或校验失败。可选择使用已有内参，或按说明安装 MoGe。")


def _source(folder: Path, repo: str, commit: str, package: str, expected: str) -> None:
    if not folder.exists():
        folder.mkdir(parents=True)
    if not (folder / package).exists():
        if any(p.name != ".git" for p in folder.iterdir()):
            raise ValueError(f"目录中已有其他文件，无法安装到 {folder}")
        subprocess.run(["git", "init", str(folder)], check=True)
        git = ["git", "-C", str(folder)]
        if folder == KINEO:
            subprocess.run([*git, "sparse-checkout", "set", "kineo", "configs"], check=True)
        subprocess.run([*git, "fetch", "--depth", "1", f"https://github.com/{repo}.git", commit], check=True)
        subprocess.run([*git, "checkout", "--detach", commit], check=True)
    verify_source(folder / package, expected)


def install(moge: bool) -> None:
    if not shutil.which("git"):
        raise FileNotFoundError("未找到 Git。请安装 Git for Windows，加入 PATH 后重启桌面程序。")
    print("[Kineo] 正在准备独立解算环境，仅限非商业科研与评估。", flush=True)
    uv = shutil.which("uv")
    env = {**os.environ, "UV_CACHE_DIR": str(TOOLS / "kineo-uv-cache"), "UV_HTTP_TIMEOUT": "300",
           "PIP_CACHE_DIR": str(TOOLS / "kineo-pip-cache"), "PIP_TIMEOUT": "300", "GIT_TERMINAL_PROMPT": "0"}
    _source(KINEO, "liris-xr/kineo", REVISION, "kineo", KINEO_HASH)
    if not PYTHON.is_file():
        # The packaged CPython includes pip but omits ensurepip's bundled wheels.
        create = ([uv, "venv", str(VENV), "--python", str(SPORTS3D_PYTHON)] if uv else
                  [str(SPORTS3D_PYTHON), "-m", "venv", "--without-pip", str(VENV)])
        subprocess.run(create, check=True, env=env)
    if not (VENV / "pyvenv.cfg").is_file() or (os.name == "nt" and PYTHON.resolve() == SPORTS3D_PYTHON.resolve()):
        raise ValueError("独立环境路径异常，已停止安装。")
    packages = [
        "torch==2.10.0", "torchvision==0.25.0", "numpy==1.26.4", "scipy==1.15.3",
        "opencv-contrib-python==4.11.0.86", "kornia==0.8.1", "roma==1.8.1", "hydra-core==1.3.8",
        "tqdm", "orjson", "soundfile",
    ]
    if moge:
        _source(MOGE, "microsoft/MoGe", MOGE_REVISION, "moge", MOGE_HASH)
        packages += ["huggingface-hub==0.36.0",
                     "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183"]
    print("[Kineo] 正在安装 CPU 解算依赖。", flush=True)
    if uv:
        subprocess.run([uv, "pip", "install", "--python", str(PYTHON), "--torch-backend=cpu", *packages],
                       env=env, check=True)
    else:
        pip = [str(SPORTS3D_PYTHON), "-m", "pip", "--python", str(PYTHON), "install"]
        subprocess.run([*pip, "--no-deps", "--index-url", "https://download.pytorch.org/whl/cpu",
                        "torch==2.10.0+cpu", "torchvision==0.25.0+cpu"], env=env, check=True)
        subprocess.run([*pip, *packages], env=env, check=True)
    if moge and not MODEL.exists():
        print("[Kineo] 下载 Microsoft MoGe-2 ViT-L 权重，约 1.31 GB，许可 CC BY-NC-SA 4.0。", flush=True)
        MODEL.parent.mkdir(exist_ok=True)
        temporary = MODEL.with_suffix(".partial")
        with urllib.request.urlopen(MODEL_URL, timeout=120) as response, temporary.open("wb") as target:
            shutil.copyfileobj(response, target, length=1024 * 1024)
        if digest(temporary) != MODEL_HASH:
            raise ValueError("MoGe 权重 SHA-256 不符，未启用。")
        temporary.replace(MODEL)
    verify_runtime(moge)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kineo 独立解算环境")
    parser.add_argument("action", choices=("install", "check"))
    parser.add_argument("--moge", action="store_true", help="包括免棋盘内参估计")
    args = parser.parse_args()
    if args.action == "install":
        install(args.moge)
    verify_runtime(args.moge)
    check = ("import sys; sys.path[:0]=sys.argv[1:]; "
             "import kineo.pipeline.stages.bundle_adjustment, kineo.pipeline.stages.sfm_camera_extrinsics_initialization")
    if args.moge:
        check += "; import kineo.pipeline.stages.moge_intrinsics_estimation"
    subprocess.run([str(PYTHON), "-I", "-B", "-c", check, str(KINEO), str(MOGE)], check=True)
    print("Kineo 解算组件检查通过。")


if __name__ == "__main__":
    main()
