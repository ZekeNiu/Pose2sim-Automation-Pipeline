"""Exercise developer tools in a disposable source tree with no actual installers."""

import hashlib
import importlib.util
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import zipfile

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load(tmp_path, relative):
    target = tmp_path / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT / relative, target)
    spec = importlib.util.spec_from_file_location(target.stem, target)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def packaging_tree(tmp_path, monkeypatch):
    if sys.version_info < (3, 11):
        pytest.skip("The Windows build tools require tomllib and hashlib.file_digest")
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    runtime = _load(tmp_path, "packaging/runtime.py")
    monkeypatch.setitem(sys.modules, "runtime", runtime)
    return runtime


def test_build_uses_only_local_runtime_and_staging(tmp_path, packaging_tree, monkeypatch):
    runtime = packaging_tree
    build = _load(tmp_path, "packaging/build.py")
    cache = tmp_path / "MotionLab-Local/build"
    assert runtime.OUT == build.OUT == cache
    old = tmp_path / "outputs/_installer/runtime.zip"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"project data")
    monkeypatch.setattr(sys, "argv", ["build.py"])
    with pytest.raises(FileNotFoundError, match="MotionLab-Local"):
        build.main()
    cache.mkdir(parents=True)
    wheel = cache / runtime.P2S
    wheel.write_bytes(b"wheel")
    runtime.SOURCES[runtime.P2S] = ("unused", hashlib.sha256(b"wheel").hexdigest())
    assert runtime.source(runtime.P2S) == wheel
    with zipfile.ZipFile(cache / "runtime.zip", "w") as archive:
        archive.writestr("runtime/python.exe", b"test")

    def compile_setup(command, check):
        assert check and "/DOUTPUT=" + str(cache) in command and "/DVERSION=1.2.3" in command
        (cache / "MotionLab-Setup-x64.exe").write_bytes(b"sample")

    monkeypatch.setattr(build, "subprocess", SimpleNamespace(run=compile_setup))
    monkeypatch.setattr(build, "write_icon", lambda: None)
    monkeypatch.setattr(build, "compile_launcher", lambda *_: None)
    monkeypatch.setattr(build, "compile_geometry", lambda: None)
    monkeypatch.setattr(build, "compiler", lambda: "test")
    monkeypatch.setattr(build, "app_files", lambda *_: {})
    build.main()
    digest = (cache / "MotionLab-Setup-x64.exe.sha256").read_text(encoding="ascii")
    assert digest.split() == [hashlib.sha256(b"sample").hexdigest(), "MotionLab-Setup-x64.exe"]
    assert old.read_bytes() == b"project data"
    assert list(old.parent.iterdir()) == [old]


def test_portable_install_uses_version_and_preserves_previous_copy(tmp_path, packaging_tree, monkeypatch):
    setup = _load(tmp_path, "packaging/test_setup.py")
    build = tmp_path / "MotionLab-Local/build"
    build.mkdir(parents=True)
    assert setup.SETUP == build / "MotionLab-Setup-x64.exe"
    app = tmp_path / "MotionLab-Local/apps/MotionLab-1.2.3"
    monkeypatch.setattr(sys, "argv", ["test_setup.py", "--portable"])

    def stop_before_install(root, install):
        assert root.parent == build and install == app and install.parent.is_dir()
        raise InterruptedError("simulated stop")

    monkeypatch.setattr(setup, "isolated_env", stop_before_install)
    with pytest.raises(InterruptedError, match="simulated stop"):
        setup.main()
    app.mkdir()
    (app / ".portable").touch()
    with pytest.raises(FileExistsError):
        setup.main()
    assert (app / ".portable").is_file() and not list(build.iterdir())
    assert not (tmp_path / "outputs").exists()


def test_checklist_keeps_relative_links_and_ignores_old_output(tmp_path, monkeypatch):
    render = _load(tmp_path, "docs/checklist/render.py")
    shutil.copyfile(ROOT / "docs/阶段功能清单.md", render.SOURCE)
    for name in ("page.html.in", "page.js", "page.css"):
        shutil.copyfile(ROOT / "docs/checklist" / name, render.HERE / name)
    target = tmp_path / "MotionLab-Local/MotionLab-阶段功能清单.html"
    old = tmp_path / "outputs" / target.name
    old.parent.mkdir()
    old.write_bytes(b"previous")
    monkeypatch.setattr(sys, "argv", ["render.py", "--check"])
    with pytest.raises(SystemExit):
        render.main()
    assert not target.exists()
    monkeypatch.setattr(sys, "argv", ["render.py"])
    render.main()
    assert 'href="../docs/阶段功能清单.md"' in target.read_text(encoding="utf-8")
    assert (target.parent / "../docs/阶段功能清单.md").resolve() == render.SOURCE
    monkeypatch.setattr(sys, "argv", ["render.py", "--check"])
    render.main()
    assert old.read_bytes() == b"previous"
