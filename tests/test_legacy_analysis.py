"""The optional Tk entry point must not clear active analysis files before a run."""

from types import SimpleNamespace

import pytest

pytest.importorskip("customtkinter")
pytest.importorskip("PySide6")

from pose2sim_pipeline_gui import app, paths, workspace
from pose2sim_pipeline_gui.runner import PipelineRunner, RunResult


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(paths, "PROJECTS_DIR", tmp_path / "projects")
    monkeypatch.setattr(paths, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(paths, "GENERATED_CHECKERBOARD_DIR", tmp_path / "boards")
    w = workspace.ProjectWorkspace("legacy")
    w.create()
    write(w.project_dir / "Config.toml", b"[project]\nframe_range = [ 0, 2,]\n")
    write(w.project_dir / "calibration/camera.toml", b"[metadata]")
    for cam in ("cam01", "cam02"):
        write(w.project_dir / f"videos/{cam}.mp4", b"video")
    write(w.project_dir / "kinematics/old.mot", b"old")
    write(w.output_dir / "reports/legacy_关节活动度.html", b"old report")
    return w


class Host(app.Pose2SimChineseApp):
    """Exercise the actual action handlers without a Tk display or a child process."""

    def __init__(self, w):
        self.workspace = w
        self.analysis_running = self._closing = self.closed = False
        self.analysis_button = SimpleNamespace(configure=lambda **kw: None)
        self.forcepose_panel = SimpleNamespace(busy=False)
        self.skip_sync_var = SimpleNamespace(get=lambda: False)
        self._settings = lambda: SimpleNamespace(
            calibration_mode="convert", manual_sync_selection=False, skip_synchronization=False
        )
        self._validate_before_run = lambda *a: True
        self._confirm_config_changes = lambda preview: True
        self._thread = lambda target, message: target()
        self.after = lambda delay, callback, *args: callback(*args)
        self.log = []
        self._log = self.log.append
        self._refresh_project_status = lambda: None
        self.results = []
        self._show_run_result = lambda *args: self.results.append(args)

    def destroy(self):
        self.closed = True


@pytest.mark.parametrize("action", ["run_pipeline", "run_existing_config", "run_missing_steps", "generate_reports"])
@pytest.mark.parametrize("close", [True, False])
def test_legacy_interruption_preserves_results(project, monkeypatch, action, close):
    host = Host(project)
    if action == "run_missing_steps":
        (project.project_dir / "kinematics/old.mot").unlink()
    config = project.project_dir / "Config.toml"
    preview = workspace.ConfigPreviewResult(
        config, True, config.read_text(), "[project]\nframe_range = [ 0, 3,]\n", True
    )
    monkeypatch.setattr(project, "preview_settings_to_config", lambda settings: preview)
    errors = []
    monkeypatch.setattr(app.messagebox, "showerror", lambda title, message: errors.append(message))

    def snapshot():
        return {p: p.read_bytes() for root in (project.project_dir, project.output_dir)
                for p in root.rglob("*") if p.is_file()}

    before = snapshot()
    calls = []

    class Interrupted(PipelineRunner):
        def interrupt(self, folder, kind):
            calls.append(kind)
            assert folder == self.workspace_root / "projects" / project.name
            assert folder != project.project_dir
            assert before == snapshot()
            if action == "run_pipeline":
                assert (folder / "Config.toml").read_text() == preview.merged_text
            write(folder / "kinematics/partial.mot", b"incomplete")
            write(self.workspace_root / "outputs/legacy/reports/legacy_关节活动度.html", b"partial")
            if close:
                host._request_close()
                assert self.cancelled and not host.closed
                return RunResult(-1, [])
            return RunResult(1, [], "interrupted")

        def run_all(self, folder, skip, log):
            return self.interrupt(folder, "all")

        def run_steps(self, folder, steps, skip, log):
            if action in ("run_pipeline", "run_existing_config"):
                assert "calibration" not in steps and "poseEstimation" in steps
            return self.interrupt(folder, "steps")

        def generate_reports(self, folder, log):
            return self.interrupt(folder, "reports")

    monkeypatch.setattr(app, "PipelineRunner", Interrupted)
    getattr(host, action)()
    # A saved calibration now schedules the same run without recalculating it.
    expected = "reports" if action == "generate_reports" else "steps"
    assert calls == [expected]
    assert before == snapshot()
    assert not host.results and not host.analysis_running
    assert host.closed == close
    assert errors == ([] if close else ["interrupted"])


def test_explicit_reports_dont_analyze_again_after_inputs_changed(project, monkeypatch):
    host = Host(project)
    write(project.project_dir / "videos/cam01.mp4", b"different video")
    report = project.output_dir / "reports/legacy_关节活动度.html"
    monkeypatch.setattr(app.messagebox, "showerror", lambda title, text: pytest.fail(text))

    class Reports(PipelineRunner):
        def run_all(self, *args):
            pytest.fail("unexpected reanalysis")

        def generate_reports(self, folder, log):
            assert (folder / "kinematics/old.mot").read_bytes() == b"old"
            out = self.workspace_root / "outputs/legacy/reports"
            write(out / report.name, b"new report")
            write(out / "legacy_关节活动度.xlsx", b"new data")
            assert report.read_bytes() == b"old report"
            return RunResult(0, [])

    monkeypatch.setattr(app, "PipelineRunner", Reports)
    host.generate_reports()
    assert len(host.results) == 1 and report.read_bytes() == b"new report"
    assert not (project.project_dir / "source/motionlab_inputs.json").exists()


def test_open_recovers_before_creating_empty_calibration_directory(project, monkeypatch):
    host = Host(None)
    host.project_name_entry = SimpleNamespace(get=lambda: "other")
    calls = []

    def recover(w):
        calls.append(w.name)
        assert not (w.project_dir / "calibration").exists()

    monkeypatch.setattr(app, "recover_analysis", recover)
    assert host._current_workspace().name == "other"
    assert calls == ["other"]
