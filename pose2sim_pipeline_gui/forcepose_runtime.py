from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import tarfile
import threading
import urllib.request

from .paths import SPORTS3D_PYTHON, WORKSPACE_ROOT
from .forcepose_data import file_hash


UPSTREAM_COMMIT = "1bfa0c477b00e7e940ab6419fcea121840a342a7"
UPSTREAM_URL = "https://github.com/MichiganCOG/ForcePose.git"
WEIGHTS_URL = "https://prism.eecs.umich.edu/natlouis/forcepose/coco_2d.tar.gz"
MODEL_NAME = "2d_81frames_t2.bin"
REPO_DIR = WORKSPACE_ROOT / "tools" / "forcepose"
WEIGHTS_PATH = REPO_DIR / "checkpoint" / "coco_2d" / MODEL_NAME
DEFAULT_PYTHON = SPORTS3D_PYTHON.parent.parent / "sports3d_forcepose" / "python.exe"
FORCEPOSE_PYTHON = Path(os.environ.get("POSE2SIM_FORCEPOSE_PYTHON", str(DEFAULT_PYTHON)))
WORKER = Path(__file__).with_name("forcepose_worker.py")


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
        env.update(PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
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
    if not FORCEPOSE_PYTHON.is_file():
        return ForcePoseEnvironment(False, "尚未安装 ForcePose 组件", {})
    if not (REPO_DIR / "common" / "model_poseformer.py").is_file():
        return ForcePoseEnvironment(False, "ForcePose 程序未准备好", {})
    try:
        result = subprocess.run([str(FORCEPOSE_PYTHON), str(WORKER), "--check", "--repo", str(REPO_DIR),
                                 "--weights", str(WEIGHTS_PATH)], cwd=WORKSPACE_ROOT, capture_output=True,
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
            with tarfile.open(package, "r:gz") as archive:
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


def install_forcepose(process: ForcePoseProcess, on_log, local_package: Path | None = None) -> None:
    candidate = WEIGHTS_PATH.with_suffix(".candidate.bin")
    pending_model = False
    if local_package:
        record = import_model_package(local_package, candidate)
        pending_model = True
        on_log("已接收本地官方模型包，接下来检查组件。")
    elif not WEIGHTS_PATH.is_file():
        cache = WORKSPACE_ROOT / "tools" / "forcepose_downloads"
        cache.mkdir(parents=True, exist_ok=True)
        archive = cache / "coco_2d.tar.gz"
        on_log("正在从官方站点下载模型。")
        try:
            with urllib.request.urlopen(WEIGHTS_URL, context=ssl.create_default_context(), timeout=20) as response, archive.open("wb") as target:
                size = 0
                while chunk := response.read(1024 * 1024):
                    process.check_cancelled()
                    size += len(chunk)
                    if size > 1024 * 1024 * 1024:
                        raise ValueError("模型下载大小异常，已停止下载。")
                    target.write(chunk)
            record = import_model_package(archive, candidate)
            pending_model = True
            record["source"] = WEIGHTS_URL
        except ForcePoseCancelled:
            raise
        except Exception as exc:
            raise RuntimeError("官方模型暂时无法下载。请稍后重试，或使用已下载的官方模型包。" + f"\n详细原因：{exc}") from exc
    else:
        record = {"source": "existing", "sha256": file_hash(WEIGHTS_PATH)}
    try:
        if pending_model and "weights" in check_forcepose_environment().details:
            on_log("使用已安装的组件，在本机校验模型。")
        else:
            _install_components(process, on_log)
        process.run([str(FORCEPOSE_PYTHON), str(WORKER), "--check", "--repo", str(REPO_DIR),
                     "--weights", str(candidate if pending_model else WEIGHTS_PATH)], on_log)
        process.check_cancelled()
        if pending_model:
            candidate.replace(WEIGHTS_PATH)
    finally:
        if pending_model:
            candidate.unlink(missing_ok=True)
    record["upstream_commit"] = UPSTREAM_COMMIT
    (WEIGHTS_PATH.parent / "source.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    status = check_forcepose_environment()
    if not status.ready:
        raise RuntimeError(status.message)
    on_log(status.message)


def _install_components(process: ForcePoseProcess, on_log) -> None:
    if not FORCEPOSE_PYTHON.exists():
        conda = SPORTS3D_PYTHON.parent.parent.parent / "Scripts" / "conda.exe"
        if not conda.is_file():
            raise RuntimeError("没有找到 Anaconda，请检查主环境路径。")
        process.run([str(conda), "create", "--prefix", str(FORCEPOSE_PYTHON.parent), "python=3.11", "pip", "-y"], on_log)
    if not (REPO_DIR / ".git").exists():
        # The checkpoint can already be here; git init does not overwrite it.
        REPO_DIR.mkdir(parents=True, exist_ok=True)
        process.run(["git", "init", str(REPO_DIR)], on_log)
        process.run(["git", "-C", str(REPO_DIR), "remote", "add", "origin", UPSTREAM_URL], on_log)
    process.run(["git", "-C", str(REPO_DIR), "fetch", "origin", UPSTREAM_COMMIT], on_log)
    process.run(["git", "-C", str(REPO_DIR), "checkout", "--detach", UPSTREAM_COMMIT], on_log)
    process.run([str(FORCEPOSE_PYTHON), "-m", "pip", "install", "torch==2.8.0", "torchvision==0.23.0",
                 "--index-url", "https://download.pytorch.org/whl/cu128", "--progress-bar", "off"], on_log)
    process.run([str(FORCEPOSE_PYTHON), "-m", "pip", "install", "-r", str(WORKSPACE_ROOT / "requirements-forcepose-lock.txt"),
                 "--upgrade-strategy", "only-if-needed", "--progress-bar", "off"], on_log)
    process.run([str(FORCEPOSE_PYTHON), "-m", "pip", "check"], on_log)
