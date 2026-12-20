"""Optional component maintenance never touches a real interpreter, GPU or network."""

import os
from pathlib import Path
from types import SimpleNamespace
import sys
import threading

import pytest

from pose2sim_pipeline_gui import lab_components as c


def file(path: Path, contents=""):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(contents)
    return path


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.delenv("POSE2SIM_FORCEPOSE_PYTHON", raising=False)
    root = tmp_path / "data"
    monkeypatch.setattr(c, "WORKSPACE_ROOT", root)
    for key, m in [("kineo", c.kineo), ("forcepose", c.force)]:
        env = root / "tools" / f"{key}-env"
        python = file(env / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
        file(env / "pyvenv.cfg", "home = python311")
        file(env / "Lib/site-packages/lib/test.py", "import sys")
        for marker in ("kornia", "roma") if key == "kineo" else ("timm", "einops"):
            file(env / "Lib/site-packages" / marker / "__init__.py")
        monkeypatch.setattr(m, "VENV", env)
        if key == "kineo":
            monkeypatch.setattr(m, "PYTHON", python)
        else:
            for attr in ("FORCEPOSE_PYTHON", "VENV_PYTHON"):
                monkeypatch.setattr(m, attr, python)
    monkeypatch.setattr(c.force, "REPO_DIR", root / "tools/forcepose")
    monkeypatch.setattr(c.force, "WEIGHTS_PATH", file(c.force.REPO_DIR / "checkpoint/verified.bin", "model"))
    monkeypatch.setattr(c.kineo, "KINEO", root / "tools/kineo")
    monkeypatch.setattr(c.kineo, "MOGE", root / "tools/kineo-moge")
    monkeypatch.setattr(c.kineo, "MODEL", file(root / "tools/kineo-models/moge.pt", "moge"))
    file(c.kineo.KINEO / "kineo/module.py")
    file(c.force.REPO_DIR / "common/model_poseformer.py")
    file(root / "projects/user/video.mov", "original")
    monkeypatch.setattr(c.gpu, "HOME", tmp_path / "localappdata/MotionLab")
    monkeypatch.setattr(c.gpu, "OVERLAY", c.gpu.HOME / "cuda12/python")
    library = file(tmp_path / "external/cuda/cublas.dll")
    monkeypatch.setattr(c.gpu, "DLL_FILE", file(c.gpu.HOME / "cuda12/dlls.txt", str(library.parent)))
    file(c.gpu.OVERLAY / "onnxruntime/capi/onnxruntime_providers_cuda.dll")
    return root


@pytest.mark.parametrize("key", ["kineo", "force", "cuda"])
def test_remove_venv_or_overlay_preserves_data_and_weights(isolated, key):
    assert c.installed(key)
    plan = c.removal_target(key)
    c.remove_runtime(plan)
    assert not c.installed(key) and not plan.path.exists()
    assert (isolated / "projects/user/video.mov").read_text() == "original"
    assert (isolated.parent / "external/cuda/cublas.dll").is_file()
    assert c.kineo.MODEL.read_text() == "moge"
    assert c.force.WEIGHTS_PATH.read_text() == "model"
    assert (c.force.REPO_DIR / "common/model_poseformer.py").is_file()
    assert (c.kineo.KINEO / "kineo/module.py").is_file()
    assert all(c.installed(other) for other in c.NAMES if other != key)


def test_external_runtime_rejects_delete_and_package_mutation(isolated, monkeypatch):
    python = file(isolated.parent / "custom/python.exe")
    monkeypatch.setattr(c.force, "FORCEPOSE_PYTHON", python)
    assert c.external_force()
    with pytest.raises(ValueError, match="外部"):
        c.removal_target("force")
    monkeypatch.setattr(c.force, "_source_files", lambda *_: None)
    monkeypatch.setattr(c.force, "_probe_environment", lambda *_: SimpleNamespace(details={}))
    monkeypatch.setattr(
        c.force, "_install_components", lambda *_: pytest.fail("attempted to alter external environment")
    )
    with pytest.raises(RuntimeError, match="请在外部环境中修复依赖"):
        c.force.install_forcepose(c.force.ForcePoseProcess(), print, allow_install_components=False)
    assert python.is_file() and c.force.WEIGHTS_PATH.read_text() == "model"


def test_active_cuda_overlay_and_referenced_dependencies_not_removed(isolated, monkeypatch):
    monkeypatch.setattr(sys, "path", [str(c.gpu.OVERLAY), *sys.path])
    with pytest.raises(ValueError, match="正在使用"):
        c.removal_target("cuda")
    c.gpu.DLL_FILE.write_text(str(c.kineo.VENV / "Lib"))
    with pytest.raises(ValueError, match="引用"):
        c.removal_target("kineo")


def test_linked_content_never_followed(isolated, monkeypatch):
    plan = c.removal_target("kineo")
    target = plan.path / "Lib/site-packages/lib"
    old = c._link
    monkeypatch.setattr(c, "_link", lambda p: p == target or old(p))
    with pytest.raises(ValueError, match="链接"):
        c.remove_runtime(plan)
    assert (target / "test.py").is_file()


@pytest.mark.parametrize("component", ["engine", "caliscope", "models", "unknown"])
def test_cannot_delete_shared_components(isolated, component):
    with pytest.raises(ValueError, match="独立环境"):
        c.removal_target(component)


def test_check_again_after_confirmation(isolated):
    target = c.removal_target("force")
    old = target.path.with_name("old")
    target.path.rename(old)
    file(c.force.FORCEPOSE_PYTHON)
    file(c.force.VENV / "pyvenv.cfg")
    for marker in ("timm", "einops"):
        file(c.force.VENV / "Lib/site-packages" / marker / "__init__.py")
    with pytest.raises(ValueError, match="已变化"):
        c.remove_runtime(target)
    assert c.force.VENV.is_dir() and old.is_dir()


def test_unknown_files_and_weights_block_removal(isolated):
    personal = file(c.gpu.HOME / "cuda12/notes.txt", "precious")
    with pytest.raises(ValueError, match="其他文件"):
        c.removal_target("cuda")
    assert personal.is_file()
    isolated_model = file(c.kineo.VENV / "Lib/site-packages/custom.pt", "weights")
    with pytest.raises(ValueError, match="模型"):
        c.remove_runtime(c.removal_target("kineo"))
    assert isolated_model.is_file()


def test_check_kineo_does_not_install(isolated, monkeypatch):
    from pose2sim_pipeline_gui import kineo_bridge

    commands = []
    monkeypatch.setattr(kineo_bridge, "_run", lambda cmd, *args: commands.append(cmd))
    stop = threading.Event()
    assert c.diagnose("kineo", print, stop).ok
    assert commands[-1][-1] == "check"
    file(c.kineo.MOGE / "moge/__init__.py")
    assert c.diagnose("kineo", print, stop).ok
    assert commands[-1][-2:] == ["check", "--moge"]
    c.run_kineo(print, stop, install=True, moge=True)
    assert commands[-1][-2:] == ["install", "--moge"]
