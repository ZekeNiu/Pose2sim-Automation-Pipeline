"""Local RTMLib balanced-model checks and optional, explicit installation."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile


# Official OpenMMLab model packages used by RTMLib BodyWithFeet.mode=balanced.
_BASE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/"
_MODELS = {
    "det": (
        "yolox_m_8xb8-300e_humanart-c2c7a14a",
        101400344, "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
    ),
    "pose": (
        "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605",
        55685444, "26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf",
    ),
}
_LARGE_POSE = (
    "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606",
    199918283, "21bdaefd1a9b7934160987e754d8eca191bc44cccbfa3ba2ef71142c6dd05a9a",
)


def _model_folder():
    root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.environ.get("TORCH_HOME", root / "rtmlib")).expanduser() / "hub" / "checkpoints"


def model_files():
    return tuple(_model_folder() / (name + ".onnx") for name, _, _ in _MODELS.values())


def _matches(path, size, expected):
    if path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def _check_cancelled(stop_event):
    if stop_event is not None and stop_event.is_set():
        raise InterruptedError("模型下载已取消。")


def _copy_limited(source, target, limit, stop_event, on_log=None):
    total = 0
    next_update = 10 * 1024 * 1024
    with target.open("xb") as stream:
        while True:
            _check_cancelled(stop_event)
            block = source.read(1024 * 1024)
            if not block:
                break
            total += len(block)
            if total > limit:
                raise ValueError("模型包大小超出预期。")
            stream.write(block)
            if on_log and total >= next_update:
                on_log(f"当前模型包已下载 {total // 1024 // 1024} MiB。")
                next_update += 10 * 1024 * 1024


def _download(target, expected_size, expected_hash, stop_event, on_log):
    _check_cancelled(stop_event)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        bundle, candidate = Path(tmp) / "download.zip", Path(tmp) / "model.onnx"
        with urlopen(_BASE + target.stem + ".zip", timeout=30) as response:
            if not response.url.startswith("https://"):
                raise ValueError("下载地址必须使用 HTTPS。")
            _copy_limited(response, bundle, expected_size + 16 * 1024 * 1024, stop_event, on_log)
        with ZipFile(bundle) as archive:
            members = [m for m in archive.infolist() if Path(m.filename).name == "end2end.onnx"]
            if len(members) != 1 or members[0].file_size != expected_size:
                raise ValueError("模型包的文件布局或大小不正确。")
            with archive.open(members[0]) as source:
                _copy_limited(source, candidate, expected_size, stop_event)
        if not _matches(candidate, expected_size, expected_hash):
            raise ValueError("下载模型的 SHA-256 校验失败。")
        _check_cancelled(stop_event)
        # An exclusive link also prevents a concurrent installation from being overwritten.
        try:
            os.link(candidate, target)
        except FileExistsError:
            if not _matches(target, expected_size, expected_hash):
                raise


def ensure_live_models(download=False, on_log=None, stop_event=None, *, large=False) -> dict[str, Path]:
    """Verify both files. Network access requires an explicit download=True."""
    folder = _model_folder()
    paths = {}
    models = dict(_MODELS, pose=_LARGE_POSE) if large else _MODELS
    for key, (name, size, digest) in models.items():
        _check_cancelled(stop_event)
        path = folder / (name + ".onnx")
        if not path.exists():
            if not download:
                if large and key == "pose":
                    raise FileNotFoundError("缺少高精度模型 RTMPose-x。可先选择均衡模式。")
                raise FileNotFoundError(f"缺少实时分析模型，请在环境页下载模型。文件位置为 {path}")
            if on_log:
                on_log(f"正在从 OpenMMLab 下载 {name}…")
            _download(path, size, digest, stop_event, on_log)
        if not _matches(path, size, digest):
            raise ValueError(f"现有模型未通过 SHA-256 校验，已保留原文件。请核对 {path}")
        paths[key] = path
        if on_log:
            on_log(f"{path.name} 校验通过。")
    return paths
