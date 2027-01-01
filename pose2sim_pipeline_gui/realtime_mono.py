"""Optional, local MediaPipe Full worker. Explicit install only, using the host's Python 3.11."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
from queue import Queue, Empty
import struct
import subprocess
import sys
from threading import Thread
from tempfile import TemporaryDirectory

_HOME = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MotionLab" / "mono-v1"
_MODEL = "pose_landmarker_full.task"
_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/" + _MODEL
_SHA = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"
_RUNTIME_SHA = "ef08f85bcc88b2571c4f00b6d73e7fbba85d0d548dc3117e79f72f16d2767800"
# Windows x64 wheels. Use host NumPy, OpenCV, certifi, flatbuffers and matplotlib.
_WHEELS = {
    "mediapipe==0.10.35": "b08f001cf3c3cd0d88d9ed68f3368dc8a4913f568281a93117f083115aa672ba",
    "absl-py==2.3.1": "eeecf07f0c2a93ace0772c92e596ace6d3d3996c042b2128459aaae2a76de11d",
    "sounddevice==0.5.5": "cfc6b2c49fb7f555591c78cb8ecf48d6a637fd5b6e1db5fec6ed9365d64b3519",
    "cffi==2.0.0": "66f011380d0e49ed280c789fbd08ff0d40968ee7b665575489afa95c98196ab5",
    "pycparser==2.23": "e5c6e8d3fbad53479cab09ac03729e0a9faf2bee3db8208a550daf5af81a5934",
}
MODEL_ID = "MediaPipe 0.10.35 · Pose Landmarker Full float16/1"
# Explicit mapping. Do not synthesize head vertex or hallux from nose/foot index.
NAMES = {
    0: "Nose",
    2: "LEye",
    5: "REye",
    7: "LEar",
    8: "REar",
    11: "LShoulder",
    12: "RShoulder",
    13: "LElbow",
    14: "RElbow",
    15: "LWrist",
    16: "RWrist",
    17: "LPinky",
    18: "RPinky",
    19: "LIndex",
    20: "RIndex",
    23: "LHip",
    24: "RHip",
    25: "LKnee",
    26: "RKnee",
    27: "LAnkle",
    28: "RAnkle",
    29: "LHeel",
    30: "RHeel",
    31: "LFootIndex",
    32: "RFootIndex",
}


def mono_available():
    return (
        (_HOME / "mediapipe" / "__init__.py").is_file()
        and (_HOME / _MODEL).is_file()
        and (_HOME / "verified").is_file()
    )


def _verify_runtime(root):
    """Check installed code before adding it to the isolated worker's module path."""
    import stat

    digest = sha256()
    if root.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError("单目组件目录不能是链接。")
    for file in sorted(root.rglob("*"), key=lambda f: f.relative_to(root).as_posix()):
        if file.lstat().st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("单目组件目录包含链接。")
        if file.suffix.lower() in (".py", ".pyc", ".pyd", ".dll", ".pth", ".zip") and file.is_file():
            digest.update(file.relative_to(root).as_posix().encode() + b"\0")
            digest.update(sha256(file.read_bytes()).digest())
    if digest.hexdigest() != _RUNTIME_SHA:
        raise ValueError("单目组件文件与安装版本不符。")
    if sha256((root / _MODEL).read_bytes()).hexdigest() != _SHA:
        raise ValueError("单目模型校验失败。")


def install(source=None):
    """Install into a new, verified per-user directory. Never edit the host environment."""
    from urllib.request import urlopen

    if sys.version_info[:2] != (3, 11) or sys.platform != "win32" or sys.maxsize <= 2**32:
        raise RuntimeError("请使用 MotionLab 开发环境的 Windows x64 Python 3.11。")
    if _HOME.exists():
        if mono_available():
            with MonoWorker():
                return
        raise FileExistsError(f"保留现有目录，请检查单目组件是否完整。{_HOME}")
    _HOME.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=_HOME.parent) as temp:
        root = Path(temp) / "component"
        lock = Path(temp) / "requirements.txt"
        lock.write_text(
            "".join(f"{name} --hash=sha256:{digest}\n" for name, digest in _WHEELS.items()), encoding="ascii"
        )
        packages = (
            ["--no-index", "--find-links", str(source)] if source else ["--index-url", "https://pypi.org/simple"]
        )
        subprocess.run(
            [
                sys.executable,
                "-IB",
                "-m",
                "pip",
                "--isolated",
                "--disable-pip-version-check",
                "install",
                "--require-hashes",
                "--only-binary=:all:",
                "--no-compile",
                "--no-deps",
                "--target",
                str(root),
                *packages,
                "-r",
                str(lock),
            ],
            check=True,
            timeout=360,
        )
        if source:
            model = (Path(source) / _MODEL).read_bytes()
        else:
            with urlopen(_URL, timeout=45) as stream:
                model = stream.read(9398199)
        if sha256(model).hexdigest() != _SHA:
            raise ValueError("单目模型未通过 SHA-256 核对。")
        (root / _MODEL).write_bytes(model)
        with MonoWorker(root):
            pass
        (root / "verified").write_text(MODEL_ID, encoding="utf-8")
        root.rename(_HOME)


def _serve(root):
    """Image mode has no tracker state that can leak across a switch of camera or person."""
    _verify_runtime(root)
    sys.path.insert(0, str(root))
    import mediapipe as mp
    import numpy as np

    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=(root / _MODEL).read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_poses=2,
    )
    source = sys.stdin.buffer
    with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
        print('{"ready":true}', flush=True)
        while header := source.read(8):
            h, w = struct.unpack("<II", header)
            if not 0 < min(h, w) <= max(h, w) <= 960:
                raise ValueError("图像尺寸无效")
            pixels = np.frombuffer(source.read(h * w * 3), dtype=np.uint8).reshape(h, w, 3)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=pixels))
            landmarks = result.pose_landmarks
            record = {"count": len(landmarks)}
            if len(landmarks) == 1:
                record["points"] = {}
                for i, name in NAMES.items():
                    pt, p = landmarks[0][i], result.pose_world_landmarks[0][i]
                    record["points"][name] = [
                        p.x,
                        -p.y,
                        -p.z,
                        pt.x,
                        pt.y,
                        min(pt.visibility or 0.0, pt.presence or 0.0),
                    ]
            print(json.dumps(record, allow_nan=False), flush=True)


class MonoWorker:
    """One synchronous request at a time. A failed native worker cannot block teardown."""

    def __init__(self, root=None):
        if root is None and not mono_available():
            raise FileNotFoundError("未安装单目估计组件，可先使用二维或多机重建。")
        self.process = subprocess.Popen(
            [sys.executable, "-IBu", str(Path(__file__).resolve()), "--worker", str(root or _HOME)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.requests, self.results = Queue(maxsize=1), Queue(maxsize=1)
        self.io = Thread(target=self._run, daemon=True)
        self.io.start()
        if not self._read(30).get("ready"):
            self.close()
            raise RuntimeError("单目组件未就绪。")

    def _run(self):
        try:
            while True:
                answer = json.loads(self.process.stdout.readline())
                self.results.put(answer)
                request = self.requests.get()
                if request is None:
                    return
                self.process.stdin.write(request)
                self.process.stdin.flush()
        except (OSError, ValueError):
            self.results.put({})

    def _read(self, timeout):
        try:
            data = self.results.get(timeout=timeout)
        except Empty:
            data = {}
        if not data or "error" in data:
            self.close()
            raise RuntimeError(data.get("error") or "单目分析无响应，请检查组件后重新开启。")
        return data

    def infer(self, bgr):
        import cv2

        if self.process.poll() is not None:
            raise RuntimeError("单目分析已退出，请重新开启。")
        h, w = bgr.shape[:2]
        if max(h, w) > 640:
            ratio = 640 / max(h, w)
            bgr = cv2.resize(bgr, (max(1, round(w * ratio)), max(1, round(h * ratio))))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self.requests.put(struct.pack("<II", *rgb.shape[:2]) + rgb.tobytes())
        return self._read(3)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=3)
        if self.io.is_alive() and self.requests.empty():
            self.requests.put(None)
        self.io.join(timeout=1.0)
        self.process.stdin.close()
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--install", action="store_true")
    group.add_argument("--worker", type=Path)
    parser.add_argument("--offline", type=Path)
    args = parser.parse_args()
    if args.install:
        install(args.offline)
        print(f"单目组件已通过初始化验证。{_HOME}")
    else:
        try:
            _serve(args.worker)
        except Exception as exc:
            print(json.dumps({"error": str(exc)}), flush=True)
