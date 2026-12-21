"""Legacy Tk actions must leave desktop review inputs intact, including interrupted saves."""

from types import SimpleNamespace

import pytest

from pose2sim_pipeline_gui import paths, workspace


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(paths, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(paths, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(paths, "GENERATED_CHECKERBOARD_DIR", tmp_path / "boards")
    w = workspace.ProjectWorkspace("项目")
    w.create()
    (w.project_dir / "Config.toml").write_bytes(b"[project]")
    (w.output_dir / "report.html").write_bytes(b"report")
    return w


@pytest.fixture(params=[".", "场次/组别/试次"])
def reviewed(project, request):
    trial = project.project_dir / request.param
    (trial / "source").mkdir(exist_ok=True, parents=True)
    (trial / "Config.toml").write_bytes(b"[project]")
    for layer in ["pose", "pose-sync", "pose-associated"]:
        folder = trial / layer / "cam01_json"
        folder.mkdir(parents=True)
        (folder / "cam01_000000.json").write_bytes(b"edited")
    return trial


def contents(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("marker", ["pose_editor.json", "pose_editor.pending"])
def test_cleanup_refuses_before_any_removal(project, reviewed, marker, tmp_path):
    (reviewed / "source" / marker).write_bytes(b"interrupted or old format")
    before = contents(tmp_path)
    with pytest.raises(ValueError, match="校对"):
        project.clear_analysis_results()
    assert contents(tmp_path) == before


@pytest.mark.parametrize("operation", ["run_pipeline", "run_existing_config", "run_missing_steps"])
@pytest.mark.parametrize("marker", ["pose_editor.json", "pose_editor.pending"])
def test_legacy_run_refuses_before_configuration_or_detection(
    project, reviewed, marker, operation, tmp_path, monkeypatch
):
    pytest.importorskip("customtkinter")
    from pose2sim_pipeline_gui import app

    (reviewed / "source" / marker).write_bytes(b"{}")
    before = contents(tmp_path)
    errors = []
    monkeypatch.setattr(app.messagebox, "showerror", lambda title, message: errors.append(message))
    host = SimpleNamespace(
        analysis_running=False,
        forcepose_panel=SimpleNamespace(busy=False),
        _current_workspace=lambda: project,
        _prepare_intrinsics_frames_for_pose2sim=lambda *_: pytest.fail("unexpected preparation"),
        _launch_analysis_task=lambda *_: pytest.fail("unexpected run"),
    )
    getattr(app.Pose2SimChineseApp, operation)(host)
    assert len(errors) == 1 and "MotionLab" in errors[0] and reviewed.name in errors[0]
    assert contents(tmp_path) == before


def test_normal_legacy_project_is_still_clearable(project):
    (project.project_dir / "source/pose_editor_notes.txt").write_bytes(b"notes")
    pose = project.project_dir / "pose"
    pose.mkdir()
    (pose / "frame.json").write_bytes(b"detection")
    assert pose in project.clear_analysis_results()
    assert not pose.exists()
    assert (project.project_dir / "source/pose_editor_notes.txt").read_bytes() == b"notes"


def test_desktop_checks_deep_trials_before_run(project, tmp_path):
    pytest.importorskip("PySide6")
    from pose2sim_pipeline_gui.desktop import LabWindow
    record = project.project_dir / "day/session/trial/source/pose_editor.pending"
    record.parent.mkdir(parents=True)
    record.write_bytes(b"interrupted")
    before = contents(tmp_path)
    host = SimpleNamespace(need=lambda: project)
    with pytest.raises(ValueError, match="校对"):
        LabWindow.analyze(host, existing=True)
    assert contents(tmp_path) == before
