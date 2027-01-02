from types import SimpleNamespace

import pytest

from pose2sim_pipeline_gui import analysis_run, analysis_time, subframe, subframe_trial as trial
from pose2sim_pipeline_gui.analysis_flow import selected_alignment
from pose2sim_pipeline_gui.lab_projects import signature
from pose2sim_pipeline_gui.runner import PipelineRunner, RunResult
from test_analysis_options import app, editor  # noqa: F401
from test_analysis_run import project, snapshot, write  # noqa: F401
from test_subframe import _make


def test_default_and_changing_methods_do_not_change_detector_settings(editor):  # noqa: F811
    from pose2sim_pipeline_gui.models import PipelineSettings
    editor.params.show()
    editor.load(PipelineSettings("sample"))
    host = SimpleNamespace(setup=editor)
    editor.set_analysis_context(["a", "b"], synchronized=True)
    saved = editor.read()
    assert editor.alignment.isVisible() and selected_alignment(host) == "original"
    editor.alignment.setCurrentIndex(1)
    assert selected_alignment(host) == "auto" and editor.read() == saved
    editor.restore_recommendations("alignment")
    assert selected_alignment(host) == "original"
    editor.alignment.setCurrentIndex(2)
    assert selected_alignment(host) == "linear"
    editor.multi.setChecked(True)
    assert selected_alignment(host) == "original" and not editor.alignment.isVisible()
    editor.multi.setChecked(False)
    editor.set_analysis_context(["a", "b"])
    assert not editor.alignment.isVisible()
    editor.set_analysis_context(["a", "b"], needs_timing=True)
    assert editor.alignment.isVisible() and selected_alignment(host) == "original"


def test_pair_skew_bound_does_not_double_as_uncertainty():
    tracks = [SimpleNamespace(clock=[dict(host_ns=t, uncertainty_ns=e)])
              for t, e in [(50000000, 500000), (53500000, 250000)]]
    record = dict(indices=[[0], [0]])
    analysis_time.check_clock_bounds(tracks, record)
    assert record["clock_uncertainty_ms"] == [.5, .25]
    assert record["worst_clock_bound_ms"] == 4.25


def prepare(project, tmp_path, monkeypatch):  # noqa: F811
    import shutil
    root = project.project_dir
    original = _make(tmp_path)
    for key in ("pose", "pose-associated", "source", "videos"):
        shutil.copytree(original / key, root / key, dirs_exist_ok=True)
    shutil.copy2(original / "Config.toml", root / "Config.toml")
    monkeypatch.setattr(trial, "_inputs", lambda w: (signature(root), root / "calibration/calib.toml"))
    return root


@pytest.mark.parametrize("fault", ["stop", "engine", "source", "publish", "ok"])
def test_align_transaction_and_preserve_original(project, tmp_path, monkeypatch, fault):  # noqa: F811
    root = prepare(project, tmp_path, monkeypatch)
    before = snapshot(project)
    runner = PipelineRunner()
    prior = runner.workspace_root = tmp_path / "other"

    def run(stage, steps, skip, log):
        assert skip and steps[0] == "triangulation"
        assert stage != root and stage.is_relative_to(runner.workspace_root)
        out = runner.workspace_root / "outputs" / stage.name
        assert subframe.read_summary(stage)["summary"]["estimated"] > 0
        write(stage / "kinematics/sample.mot", b"endheader\ntime knee_angle_l\n0 1\n")
        for suffix in (".html", ".xlsx"):
            write(out / "reports" / (stage.name + "_关节活动度" + suffix), b"valid")
        if fault == "stop":
            runner.cancel()
        if fault == "source":
            write(root / "pose-associated/cam01_json/cam01_000002.json", b"changed by user")
        return RunResult(1 if fault == "engine" else 0, [], None)

    runner.run_steps = run
    publish = trial._publish_project
    def move(src, dest):
        if fault == "publish" and dest.parent == root.parent:
            raise PermissionError("busy")
        publish(src, dest)
    monkeypatch.setattr(trial, "_publish_project", move)
    if fault == "ok":
        saved = trial.run_trial(project, runner, lambda line: None, "linear")
        assert saved.name != project.name
        assert trial.base_workspace(saved).name == project.name
        assert saved.output_dir.is_dir()
        assert not list(saved.project_dir.glob("pose-sync"))
        assert (saved.project_dir / "source/motionlab_inputs.json").is_file()
        assert (saved.project_dir / trial.RECORD).is_file()
        with pytest.raises(ValueError, match="原分析"):
            analysis_run._plan(saved, False, True, True, False, None, ())
    else:
        with pytest.raises((ValueError, OSError)):
            trial.run_trial(project, runner, lambda line: None, "linear")
        assert list(root.parent.iterdir()) == [root]
        assert list(project.output_dir.parent.iterdir()) == [project.output_dir]
    if fault != "source":
        assert snapshot(project) == before
    assert runner.workspace_root == prior
