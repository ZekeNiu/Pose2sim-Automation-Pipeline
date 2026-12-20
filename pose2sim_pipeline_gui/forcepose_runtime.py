from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import tarfile
import tempfile
import threading
import urllib.request

from .paths import CODE_ROOT, DEFAULT_SPORTS3D_PYTHON, SPORTS3D_PYTHON, WORKSPACE_ROOT
from .forcepose_data import file_hash
from .forcepose_artifacts import (
    ARCHIVE_COMMIT, ARCHIVE_SHA256, ARCHIVE_SIZE, ARCHIVE_URL, MODEL_NAME,
    MODEL_SHA256, MODEL_SIZE, SOURCE_SHA256, UPSTREAM_COMMIT, verify_file,
)


UPSTREAM_URL = "https://github.com/MichiganCOG/ForcePose.git"
WEIGHTS_URL = "https://prism.eecs.umich.edu/natlouis/forcepose/coco_2d.tar.gz"
REPO_DIR = WORKSPACE_ROOT / "tools" / "forcepose"
WEIGHTS_PATH = REPO_DIR / "checkpoint" / "coco_2d" / MODEL_NAME
WORKER = Path(__file__).with_name("forcepose_worker.py")
VENV = WORKSPACE_ROOT / "tools" / "forcepose-env"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CONDA = SPORTS3D_PYTHON.parent.parent.parent / "Scripts" / "conda.exe"


def _default_python():
    sibling = SPORTS3D_PYTHON.parent.parent / "sports3d_forcepose" / "python.exe"
    existing = DEFAULT_SPORTS3D_PYTHON.parent.parent / "sports3d_forcepose" / "python.exe"
    for candidate in (VENV_PYTHON, sibling, existing):
        if candidate.is_file():
            return candidate
    return sibling if CONDA.is_file() else VENV_PYTHON


DEFAULT_PYTHON = _default_python()
FORCEPOSE_PYTHON = Path(os.environ.get("POSE2SIM_FORCEPOSE_PYTHON") or DEFAULT_PYTHON)


class ForcePoseCancelled(Exception):
    pass


class ForcePoseProcess:
    def __init__(self):
        self.cancelled = threading.Event()
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None

    def check_cancelled(self):
        if self.cancelled.is_set():
            raise ForcePoseCancelled("已取消受力估算。")

    def cancel(self):
        self.cancelled.set()
        with self._lock:
            process = self._process
            if process is not None and process.poll() is None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW, timeout=15)
                else:
                    process.terminate()

    def run(self, command: list[str], on_log=None, cwd: Path = WORKSPACE_ROOT) -> list[str]:
        self.check_cancelled()
        env = os.environ.copy()
        env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1",
                   PYTHONNOUSERSITE="1", PIP_TIMEOUT="180")
        # Avoid inheriting another conda environment's DLL search paths.
        executable_dir = Path(command[0]).parent
        env["PATH"] = os.pathsep.join([str(executable_dir), str(executable_dir / "Library" / "bin"), env.get("PATH", "")])
        with self._lock:
            self.check_cancelled()
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding="utf-8", errors="replace",
                                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._process = process
        tail = deque(maxlen=40)
        try:
            assert process.stdout is not None
            for line in process.stdout:
                line = line.rstrip()
                tail.append(line)
                if on_log:
                    on_log(line)
            code = process.wait()
            self.check_cancelled()
            if code:
                reason = next((line for line in reversed(tail) if line.strip()), f"退出码 {code}")
                raise RuntimeError(f"处理未完成：{reason}")
            return list(tail)
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)
            if process.stdout:
                process.stdout.close()
            with self._lock:
                self._process = None


@dataclass(frozen=True)
class ForcePoseEnvironment:
    ready: bool
    message: str
    details: dict


def check_forcepose_environment() -> ForcePoseEnvironment:
    return _probe_environment(WEIGHTS_PATH)


def _probe_environment(weights: Path) -> ForcePoseEnvironment:
    if not FORCEPOSE_PYTHON.is_file():
        return ForcePoseEnvironment(False, "尚未安装 ForcePose 组件", {})
    if not (REPO_DIR / "common" / "model_poseformer.py").is_file():
        return ForcePoseEnvironment(False, "ForcePose 程序未准备好", {})
    try:
        result = subprocess.run([str(FORCEPOSE_PYTHON), str(WORKER), "--check", "--repo", str(REPO_DIR),
                                 "--weights", str(weights)], cwd=WORKSPACE_ROOT, capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=45,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if result.returncode:
            return ForcePoseEnvironment(False, "ForcePose 组件不完整，请安装或修复", {"error": result.stderr[-1000:]})
        details = json.loads(result.stdout.strip().splitlines()[-1])
        if not details["weights"]:
            return ForcePoseEnvironment(False, "推理组件已安装，尚缺官方模型", details)
        return ForcePoseEnvironment(True, "ForcePose 已就绪 · " + ("显卡加速" if details["cuda"] else "CPU"), details)
    except (OSError, ValueError, KeyError, IndexError, TypeError, subprocess.TimeoutExpired) as exc:
        return ForcePoseEnvironment(False, "ForcePose 环境检查未通过，请安装或修复", {"error": str(exc)})


def import_model_package(package: Path, destination: Path = WEIGHTS_PATH) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part")
    try:
        if package.name == MODEL_NAME:
            if package.resolve() != destination.resolve():
                shutil.copyfile(package, temporary)
            else:
                return {"sha256": file_hash(destination), "source": str(package)}
        else:
            # The historical official .tar.gz is actually uncompressed TAR.
            with tarfile.open(package, "r:*") as archive:
                matches = [member for member in archive.getmembers()
                           if Path(member.name).name == MODEL_NAME and member.isfile()]
                if len(matches) != 1 or not 0 < matches[0].size < 512 * 1024 * 1024:
                    raise ValueError("所选模型包中没有唯一、完整的官方二维力估算模型。")
                source = archive.extractfile(matches[0])
                if source is None:
                    raise ValueError("模型包无法读取，请重新下载。")
                with source, temporary.open("wb") as target:
                    shutil.copyfileobj(source, target)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {"sha256": file_hash(destination), "source": str(package)}


def _download_package(process, on_log, archive: Path) -> str:
    failures = []
    for url in (WEIGHTS_URL, ARCHIVE_URL):
        process.check_cancelled()
        try:
            host = "密歇根大学" if url == WEIGHTS_URL else "作者提供的 Google Drive 备用链接"
            on_log(f"正在从{host}下载 ForcePose 官方权重，约 220 MiB。")
            with urllib.request.urlopen(url, context=ssl.create_default_context(), timeout=45) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("下载地址必须使用 HTTPS。")
                size = 0
                with archive.open("wb") as target:
                    while chunk := response.read(1024 * 1024):
                        process.check_cancelled()
                        size += len(chunk)
                        if size > ARCHIVE_SIZE:
                            raise ValueError("权重包超过官方文件大小。")
                        target.write(chunk)
                        if size % (10 * 1024 * 1024) == 0:
                            on_log(f"已下载 {size // 1024 // 1024} MiB。")
            verify_file(archive, ARCHIVE_SIZE, ARCHIVE_SHA256)
            return url
        except ForcePoseCancelled:
            raise
        except (OSError, RuntimeError, ValueError) as exc:
            failures.append(f"{host}下载或校验失败。{exc}")
            on_log(failures[-1])
    raise RuntimeError("未取得可核验的官方权重，可改为导入本地官方包。\n" + "\n".join(failures))


def _prepare_candidate(package: Path, candidate: Path, source: str) -> dict:
    record = {"source": source}
    if package.name == MODEL_NAME:
        verify_file(package, MODEL_SIZE, MODEL_SHA256)
    else:
        verify_file(package, ARCHIVE_SIZE, ARCHIVE_SHA256)
        record.update(archive_sha256=ARCHIVE_SHA256, archive_size=ARCHIVE_SIZE,
                      archive_readme_commit=ARCHIVE_COMMIT)
    import_model_package(package, candidate)
    verify_file(candidate, MODEL_SIZE, MODEL_SHA256)
    return dict(record, sha256=MODEL_SHA256, model_size=MODEL_SIZE)


def install_forcepose(process: ForcePoseProcess, on_log, local_package: Path | None = None,
                      *, allow_install_components: bool = True) -> None:
    process.check_cancelled()
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="verify_", dir=WEIGHTS_PATH.parent) as tmp:
        # A shared interpreter can read our verified code and weights. Its
        # packages are maintained by the owner, never by this installation.
        if not allow_install_components:
            if not FORCEPOSE_PYTHON.is_file():
                raise FileNotFoundError(f"外部 ForcePose 环境不存在，请核对 {FORCEPOSE_PYTHON}")
            _source_files(process, on_log)
            if "weights" not in _probe_environment(Path(tmp) / "no_weights.bin").details:
                raise RuntimeError(f"外部环境未通过检查，请在外部环境中修复依赖。{FORCEPOSE_PYTHON}")
        candidate = Path(tmp) / MODEL_NAME
        if local_package:
            on_log("正在核对本地权重的文件大小和 SHA-256。")
            record = _prepare_candidate(local_package, candidate, str(local_package))
        elif not WEIGHTS_PATH.exists():
            archive = Path(tmp) / "coco_2d.tar.gz"
            source = _download_package(process, on_log, archive)
            record = _prepare_candidate(archive, candidate, source)
        else:
            verify_file(WEIGHTS_PATH, MODEL_SIZE, MODEL_SHA256)
            record = None
        process.check_cancelled()
        # Check dependencies independently of old model files so a broken
        # checkpoint can be replaced without a network install.
        if allow_install_components and "weights" not in _probe_environment(Path(tmp) / "no_weights.bin").details:
            _install_components(process, on_log)
        else:
            on_log("复用独立推理环境，正在核对模型参数。")
        process.run([str(FORCEPOSE_PYTHON), str(WORKER), "--check", "--repo", str(REPO_DIR),
                     "--weights", str(candidate if record else WEIGHTS_PATH)], on_log)
        process.check_cancelled()
        if record:
            record["upstream_commit"] = UPSTREAM_COMMIT
            info = Path(tmp) / "source.json"
            info.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            candidate.replace(WEIGHTS_PATH)
            info.replace(WEIGHTS_PATH.parent / "source.json")
    on_log("ForcePose 权重和模型参数校验通过。")


def _source_files(process, on_log):
    # The standalone inference worker needs only this class. Fetch exactly the
    # pinned source and its license. Never run git checkout in the user's tree.
    if not shutil.which("git"):
        on_log("未检测到 Git，将通过 HTTPS 获取固定版本的推理文件与许可。")
    for name, expected in (
        ("LICENSE", "20b24a6a33b9a8168c3904688c1756a2745ce8b6b1ab2ef20a99942f365e8ecb"),
        ("common/model_poseformer.py", SOURCE_SHA256),
    ):
        process.check_cancelled()
        path = REPO_DIR / name
        if path.exists():
            raw = path.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/MichiganCOG/ForcePose/{UPSTREAM_COMMIT}/{name}"
            try:
                with urllib.request.urlopen(url, timeout=45) as response:
                    if not response.geturl().startswith("https://"):
                        raise ValueError("下载地址必须使用 HTTPS。")
                    raw = response.read(64 * 1024)
            except OSError as exc:
                raise RuntimeError(f"无法取得 ForcePose 官方文件 {name}。请检查 GitHub 连接。{exc}") from exc
        if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise RuntimeError(f"ForcePose 程序或许可证校验失败，已保留原文件。请核对 {path}")
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                output.write(raw)


def _install_components(process: ForcePoseProcess, on_log) -> None:
    lock = CODE_ROOT / "requirements-forcepose-lock.txt"
    if not lock.is_file():
        raise FileNotFoundError(f"安装文件缺少 ForcePose 依赖清单，请修复应用。{lock}")
    if FORCEPOSE_PYTHON.resolve() == SPORTS3D_PYTHON.resolve() and os.name == "nt":
        raise RuntimeError("受力估算需要独立 Python 环境，不能使用主运行环境。")
    _source_files(process, on_log)
    if FORCEPOSE_PYTHON == VENV_PYTHON:
        if not FORCEPOSE_PYTHON.is_file():
            on_log("未找到可复用的 Conda 环境，将在当前工作区创建独立虚拟环境。")
            # Packaged CPython contains pip, but not ensurepip's bundled wheels.
            process.run([str(SPORTS3D_PYTHON), "-m", "venv", "--without-pip", str(VENV)], on_log)
        if not (VENV / "pyvenv.cfg").is_file() or not FORCEPOSE_PYTHON.is_file():
            raise RuntimeError("未能创建独立 ForcePose 环境，请核对工作区和应用运行组件。")
        pip = [str(SPORTS3D_PYTHON), "-m", "pip", "--python", str(FORCEPOSE_PYTHON)]
    else:
        if not FORCEPOSE_PYTHON.is_file():
            if not CONDA.is_file() or os.environ.get("POSE2SIM_FORCEPOSE_PYTHON"):
                raise FileNotFoundError(f"未找到指定的独立环境，请核对 POSE2SIM_FORCEPOSE_PYTHON。{FORCEPOSE_PYTHON}")
            process.run([str(CONDA), "create", "--prefix", str(FORCEPOSE_PYTHON.parent),
                         "python=3.11", "pip", "-y"], on_log)
        pip = [str(FORCEPOSE_PYTHON), "-m", "pip"]
    on_log("正在安装 ForcePose 独立推理依赖，首次安装可能需要下载数 GB。")
    process.run([*pip, "install", "--no-deps", "torch==2.8.0+cu128", "torchvision==0.23.0+cu128",
                 "--index-url", "https://download.pytorch.org/whl/cu128", "--progress-bar", "off"], on_log)
    process.run([*pip, "install", "-r", str(lock), "--upgrade-strategy", "only-if-needed",
                 "--progress-bar", "off"], on_log)
    process.run([*pip, "check"], on_log)
