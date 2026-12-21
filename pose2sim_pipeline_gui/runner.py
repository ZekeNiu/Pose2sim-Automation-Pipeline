from __future__ import annotations

import os
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .paths import SPORTS3D_PYTHON, CODE_ROOT


LogCallback = Callable[[str], None]


@dataclass(frozen=True)
class RunResult:
    return_code: int
    tail_lines: list[str]
    error_summary: str | None = None

    @property
    def ok(self) -> bool:
        return self.return_code == 0


def summarize_error(lines: list[str], return_code: int) -> str | None:
    if return_code == 0:
        return None
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        lowered = stripped.lower()
        if any(token in lowered for token in ["error", "exception", "traceback", "failed"]):
            return stripped
        if any(token in stripped for token in ["错误", "失败", "找不到", "未找到", "异常"]):
            return stripped
    return f"子进程退出码 {return_code}，请查看运行日志末尾。"


class PipelineRunner:
    def __init__(self, python_path: Path = SPORTS3D_PYTHON):
        self.python_path = python_path
        self.workspace_root: Path | None = None
        self._process = None
        self.cancelled = False

    def cancel(self):
        self.cancelled = True
        process = self._process
        if process and process.poll() is None:
            def terminate():
                if os.name == "nt" and process.poll() is None:
                    subprocess.run([str(Path(os.environ["SystemRoot"])/"System32/taskkill.exe"),
                                    "/PID",str(process.pid),"/T","/F"],capture_output=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                if process.poll() is None:
                    process.terminate()
            threading.Thread(target=terminate,daemon=True).start()

    def _run(self, args: list[str], on_log: LogCallback | None = None) -> RunResult:
        if self.cancelled:
            return RunResult(-1, [], "任务已取消。")
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        if self.workspace_root is not None:
            # The CLI resolves its output path from the workspace and project
            # name, independently of --project-dir. Isolate both in this child.
            env["POSE2SIM_WORKSPACE"] = str(self.workspace_root)
        process = subprocess.Popen(
            [str(self.python_path), "-m", "pose2sim_pipeline_gui.pipeline_cli", *args],
            cwd=str(CODE_ROOT),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert process.stdout is not None
        self._process = process
        if self.cancelled:
            self.cancel()
        tail: deque[str] = deque(maxlen=80)
        for line in process.stdout:
            clean_line = line.rstrip()
            tail.append(clean_line)
            if on_log:
                on_log(clean_line)
        return_code = process.wait()
        self._process = None
        if self.cancelled:
            return RunResult(-1, list(tail), "任务已取消。")
        tail_lines = list(tail)
        return RunResult(
            return_code=return_code,
            tail_lines=tail_lines,
            error_summary=summarize_error(tail_lines, return_code),
        )

    def run_all(self, project_dir: Path, skip_synchronization: bool, on_log: LogCallback | None = None) -> RunResult:
        args = ["run", "--project-dir", str(project_dir)]
        if skip_synchronization:
            args.append("--skip-synchronization")
        return self._run(args, on_log)

    def run_steps(
        self,
        project_dir: Path,
        steps: list[str],
        skip_synchronization: bool,
        on_log: LogCallback | None = None,
    ) -> RunResult:
        args = ["run", "--project-dir", str(project_dir), "--steps", *steps]
        if skip_synchronization:
            args.append("--skip-synchronization")
        return self._run(args, on_log)

    def generate_reports(self, project_dir: Path, on_log: LogCallback | None = None) -> RunResult:
        return self._run(["reports", "--project-dir", str(project_dir)], on_log)
