"""Installation checks use tiny fixtures and never download the optional model."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import tarfile

import pytest

from pose2sim_pipeline_gui import forcepose_runtime as runtime


@pytest.fixture
def official(tmp_path, monkeypatch):
    """The upstream .tar.gz download is an uncompressed tar."""
    checkpoint = b"fixture for the pinned official t2 checkpoint"
    archive = tmp_path / "coco_2d.tar.gz"
    with tarfile.open(archive, "w:") as package:
        for name, value in ((runtime.MODEL_NAME, checkpoint), ("2d_81frames.bin", b"other")):
            info = tarfile.TarInfo(f"coco_2d/{name}")
            info.size = len(value)
            package.addfile(info, io.BytesIO(value))
    monkeypatch.setattr(runtime, "MODEL_SIZE", len(checkpoint))
    monkeypatch.setattr(runtime, "MODEL_SHA256", hashlib.sha256(checkpoint).hexdigest())
    monkeypatch.setattr(runtime, "ARCHIVE_SIZE", archive.stat().st_size)
    monkeypatch.setattr(runtime, "ARCHIVE_SHA256", hashlib.sha256(archive.read_bytes()).hexdigest())
    monkeypatch.setattr(runtime, "WEIGHTS_PATH", tmp_path / "checkpoint" / runtime.MODEL_NAME)
    return archive, checkpoint


def test_historical_archive_and_standalone_model_match(official, tmp_path):
    archive, checkpoint = official
    path = tmp_path / runtime.MODEL_NAME
    first = runtime._prepare_candidate(archive, path, "fixture")
    assert path.read_bytes() == checkpoint
    second = runtime._prepare_candidate(path, tmp_path / "copy", "fixture")
    assert first["sha256"] == second["sha256"] == runtime.MODEL_SHA256
    assert first["archive_sha256"] == runtime.ARCHIVE_SHA256
    path.write_bytes(b"a" * len(checkpoint))
    with pytest.raises(RuntimeError, match="SHA-256"):
        runtime.install_forcepose(runtime.ForcePoseProcess(), print, path)
    assert not runtime.WEIGHTS_PATH.exists()


def test_fallback_preserves_tls_and_verifies_content(official, tmp_path, monkeypatch):
    archive, _ = official
    seen = []

    def open_url(url, context, timeout):
        seen.append(url)
        assert context.check_hostname and context.verify_mode == runtime.ssl.CERT_REQUIRED
        if url == runtime.WEIGHTS_URL:
            raise runtime.ssl.SSLCertVerificationError()
        response = io.BytesIO(archive.read_bytes())
        response.geturl = lambda: url
        return response

    monkeypatch.setattr(runtime.urllib.request, "urlopen", open_url)
    target = tmp_path / "download"
    assert runtime._download_package(runtime.ForcePoseProcess(), print, target) == runtime.ARCHIVE_URL
    assert seen == [runtime.WEIGHTS_URL, runtime.ARCHIVE_URL]
    assert target.read_bytes() == archive.read_bytes()
    archive.write_bytes(b"x" * archive.stat().st_size)
    with pytest.raises(RuntimeError, match="SHA-256"):
        runtime.install_forcepose(runtime.ForcePoseProcess(), print)
    assert not runtime.WEIGHTS_PATH.exists()
    assert not list(runtime.WEIGHTS_PATH.parent.iterdir())


def test_valid_candidate_failed_strict_load_keeps_previous_checkpoint(official, monkeypatch):
    archive, _ = official
    destination = runtime.WEIGHTS_PATH
    destination.parent.mkdir()
    destination.write_bytes(b"old checkpoint")
    status = runtime.ForcePoseEnvironment(False, "prepared", {"weights": False})
    monkeypatch.setattr(runtime, "_probe_environment", lambda _: status)

    class FailedLoad(runtime.ForcePoseProcess):
        def run(self, command, on_log):
            assert "--check" in command
            assert Path(command[-1]).read_bytes() == official[1]
            raise RuntimeError("strict load mismatch")

    with pytest.raises(RuntimeError, match="strict load mismatch"):
        runtime.install_forcepose(FailedLoad(), print, archive)
    assert destination.read_bytes() == b"old checkpoint"
    assert list(destination.parent.iterdir()) == [destination]


def test_packaged_runtime_uses_code_lock_and_isolated_venv(tmp_path, monkeypatch):
    code = tmp_path / "安装位置"
    root = tmp_path / "独立工作区"
    lock = code / "requirements-forcepose-lock.txt"
    code.mkdir()
    lock.write_text("# fixture")
    venv = root / "tools" / "forcepose-env"
    entry = venv / "Scripts" / "python.exe"
    for name, value in {
        "CODE_ROOT": code, "WORKSPACE_ROOT": root, "VENV": venv, "VENV_PYTHON": entry,
        "FORCEPOSE_PYTHON": entry, "SPORTS3D_PYTHON": code / "runtime" / "python.exe",
        "CONDA": code / "missing.exe", "DEFAULT_SPORTS3D_PYTHON": tmp_path / "absent" / "python.exe",
    }.items():
        monkeypatch.setattr(runtime, name, value)
    assert runtime._default_python() == entry
    monkeypatch.setattr(runtime, "_source_files", lambda *args: None)
    calls = []

    class Installer:
        def run(self, cmd, on_log):
            calls.append(cmd)
            if "venv" in cmd:
                entry.parent.mkdir(parents=True)
                (venv / "pyvenv.cfg").touch()
                entry.touch()

    runtime._install_components(Installer(), print)
    assert "--without-pip" in calls[0]
    assert all(c[3:5] == ["--python", str(entry)] for c in calls[1:])
    assert any(str(lock) in c for c in calls)


def test_installed_application_finds_preexisting_forcepose_conda(tmp_path, monkeypatch):
    conda_base = tmp_path / "Anaconda/envs/sports3d/python.exe"
    fp = conda_base.parent.parent / "sports3d_forcepose/python.exe"
    fp.parent.mkdir(parents=True)
    fp.touch()
    monkeypatch.setattr(runtime, "SPORTS3D_PYTHON", tmp_path / "app/runtime/python.exe")
    monkeypatch.setattr(runtime, "DEFAULT_SPORTS3D_PYTHON", conda_base)
    monkeypatch.setattr(runtime, "VENV_PYTHON", tmp_path / "workspace/tools/forcepose-env/Scripts/python.exe")
    assert runtime._default_python() == fp
