"""Desktop pipeline runs must never expose partial work as a usable analysis."""

import json
from pathlib import Path
import shutil

import pytest

from pose2sim_pipeline_gui import paths, workspace, lab_projects
from pose2sim_pipeline_gui import analysis_run as job
from pose2sim_pipeline_gui.runner import PipelineRunner, RunResult

pytest.importorskip("PySide6")


def write(path, data=b"original"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


@pytest.fixture
def project(tmp_path, monkeypatch):
    for module in paths, workspace, lab_projects:
        for key, sub in [
            ("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
            ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards"),
        ]:
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / sub)
    w = workspace.ProjectWorkspace("试次一")
    w.create()
    p = w.project_dir
    write(p / "Config.toml", b"[project]\nframe_range=[0,2]\n")
    write(p / "calibration/calib.toml", b"[metadata]")
    write(p / "calibration/Image_points.json")
    write(p / "videos/cam01.mp4")
    write(p / "videos/cam02.mp4")
    write(p / "source/calibration_intrinsics/.imported")
    write(p / "pose/old.json")
    write(p / "kinematics/old.mot")
    write(p / "logs.txt")
    lab_projects.remember_inputs(w)
    write(w.output_dir / "reports/old.html")
    write(w.output_dir / "metrics/independent")
    return w


def snapshot(w):
    return {p: p.read_bytes() for root in [w.project_dir, w.output_dir] for p in root.rglob("*") if p.is_file()}


def complete(trial, folder):
    for cam in ("cam01", "cam02"):
        for i in range(2):
            write(trial / f"pose/{cam}_json/{cam}_{i:06d}.json", b'{"people":[]}')
    write(trial / "kinematics/new.mot", b"endheader\ntime angle\n0 1\n1 2\n")
    write(trial / "kinematics/new_ik_setup.xml", ("<path>" + str(trial) + "</path>").encode())
    write(trial / "logs.txt", b"fresh")
    write(folder / f"reports/{trial.name}_关节活动度.html", b"fresh")
    write(folder / f"reports/{trial.name}_关节活动度.xlsx", b"fresh")


class Worker(PipelineRunner):
    def __init__(self, w, action=None):
        super().__init__()
        self.original = w
        self.action = action

    def run_all(self, project, skip, log):
        assert project == self.workspace_root / "projects" / self.original.name
        assert self.workspace_root != paths.WORKSPACE_ROOT
        assert not (project / "kinematics").exists()
        assert (project / "source/calibration_intrinsics/.imported").is_file()
        assert (self.original.project_dir / "kinematics/old.mot").is_file()
        write(project / "calibration/Image_points.json", b"new")
        output = self.workspace_root / "outputs" / project.name
        complete(project, output)
        if self.action:
            self.action(project, output)
        return RunResult(0, [])


@pytest.mark.parametrize("case", ["failure", "cancel", "partial", "video", "input", "missing-pose", "nested"])
def test_failure_and_cancel_retain_all_files(project, case):
    before = snapshot(project)

    def simulate(stage, output):
        if case == "failure":
            raise RuntimeError("failed")
        if case == "cancel":
            runner.cancel()
        if case == "partial":
            next((output / "reports").glob("*.xlsx")).unlink()
        if case == "missing-pose":
            next((stage / "pose/cam01_json").glob("*.json")).unlink()
        if case in ("video", "input"):
            path = (stage if case == "video" else project.project_dir) / "videos/cam02.mp4"
            write(path, b"replaced")
            if case == "input":
                before[path] = b"replaced"
        if case == "nested":
            job.run_analysis(project, Worker(project), print, full=True)

    runner = Worker(project, simulate)
    if case == "cancel":
        assert job.run_analysis(project, runner, print, full=True) is False
    else:
        with pytest.raises((ValueError, RuntimeError)):
            job.run_analysis(project, runner, print, full=True)
    assert snapshot(project) == before
    assert not list((paths.WORKSPACE_ROOT / ".lab").rglob("pending.json"))


def test_success_keeps_history_and_verified_signature(project):
    p = project.project_dir
    assert job.run_analysis(project, Worker(project), print, full=True)
    assert not (p / "kinematics/old.mot").exists()
    assert str(p) in (p / "kinematics/new_ik_setup.xml").read_text(encoding="utf-8")
    assert not (p / "pose/old.json").exists()
    assert (p / "calibration/Image_points.json").read_bytes() == b"new"
    assert (project.output_dir / "metrics/independent").read_bytes() == b"original"
    hist = paths.WORKSPACE_ROOT / ".lab/history"
    for name in ["old.mot", "old.html", "Image_points.json"]:
        assert next(hist.rglob(name)).read_bytes() == b"original"
    saved = json.loads((p / "source/motionlab_inputs.json").read_text(encoding="utf-8"))
    assert saved == dict(lab_projects.signature(p), **{"@skip_sync": False})


def test_busy_destination_rolls_back_prior_moves(project, monkeypatch):
    before = snapshot(project)
    rename = Path.rename

    def fail_once(p, dest):
        if dest == project.output_dir / "reports" and ".lab" in p.parts and "history" not in p.parts:
            raise PermissionError("workbook open")
        return rename(p, dest)

    monkeypatch.setattr(Path, "rename", fail_once)
    with pytest.raises(PermissionError):
        job.run_analysis(project, Worker(project), print, full=True)
    assert snapshot(project) == before
    job.recover_analysis(project)
    assert snapshot(project) == before


def test_partial_publication_on_process_loss_recovers_at_open(project, monkeypatch):
    before = snapshot(project)
    rename = Path.rename

    def interrupt(p, dest):
        if dest == project.project_dir / "kinematics":
            raise SystemExit("simulated crash")
        return rename(p, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", interrupt)
        with pytest.raises(SystemExit):
            job.run_analysis(project, Worker(project), print, full=True)
    assert list((paths.WORKSPACE_ROOT / ".lab").rglob("pending.json"))
    # This report was visible during a process failure. Keep external edits.
    new_report = project.output_dir / f"reports/{project.name}_关节活动度.html"
    new_report.write_bytes(b"edited after crash")
    job.recover_analysis(project)
    job.recover_analysis(project)
    assert snapshot(project) == before
    history = paths.WORKSPACE_ROOT / ".lab/history"
    assert next(history.rglob(new_report.name)).read_bytes() == b"edited after crash"


def test_external_change_to_unstarted_destination_does_not_prevent_rollback(project, monkeypatch):
    before = snapshot(project)
    rename = Path.rename

    def edit(p, dest):
        result = rename(p, dest)
        if dest == project.output_dir / "reports":
            log = project.project_dir / "logs.txt"
            before[log] = b"changed outside MotionLab"
            log.write_bytes(before[log])
        return result

    monkeypatch.setattr(Path, "rename", edit)
    with pytest.raises(ValueError, match="切换期间"):
        job.run_analysis(project, Worker(project), print, full=True)
    assert snapshot(project) == before
    assert not list((paths.WORKSPACE_ROOT / ".lab").rglob("pending.json"))


def test_calibration_failure_isolated(project):
    before = snapshot(project)

    class Calibration(Worker):
        def run_steps(self, folder, steps, skip, log):
            assert steps == ["calibration"]
            write(folder / "calibration/Image_points.json", b"changed")
            return RunResult(1, [], "closed")

    with pytest.raises(ValueError, match="closed"):
        job.run_analysis(project, Calibration(project), print, calibration_only=True)
    assert snapshot(project) == before


@pytest.mark.parametrize("ok", [False, True])
def test_report_refresh_does_not_disturb_motion_or_manual_exports(project, ok):
    # A pure report update does not require the original per-frame 2D output.
    p = project.project_dir
    (p / "source/calibration_intrinsics/.imported").unlink()
    write(p / "kinematics/old.mot", b"endheader\ntime angle\n0 1\n1 2\n")
    export = write(project.output_dir / "reports/MotionLab/standalone.html")
    before = snapshot(project)

    class Reports(Worker):
        def generate_reports(self, folder, log):
            assert (folder / "kinematics/old.mot").is_file()
            dest = self.workspace_root / "outputs" / folder.name / "reports"
            write(dest / f"{folder.name}_关节活动度.html", b"new")
            write(dest / f"{folder.name}_关节活动度.xlsx", b"new")
            return RunResult(0 if ok else 1, [], "report failed")

    if ok:
        assert job.run_analysis(project, Reports(project), print)
        assert export.read_bytes() == b"original"
        assert (project.output_dir / f"reports/{p.name}_关节活动度.html").read_bytes() == b"new"
    else:
        with pytest.raises(ValueError, match="report failed"):
            job.run_analysis(project, Reports(project), print)
        assert snapshot(project) == before


@pytest.mark.parametrize("missing", [True, False])
def test_batch_requires_every_included_trial(project, missing):
    root = project.project_dir
    (root / "Config.toml").write_bytes(b'[project]\nframe_range=[0,2]\nexclude_from_batch=["skip"]')
    for name in ("A", "B", "skip"):
        p = root / name
        write(p / "Config.toml", b"[project]")
        shutil.copytree(root / "videos", p / "videos")
        write(p / "kinematics/old.mot")
        write(project.output_dir / name / "reports/previous.html")
    for name in ("videos", "pose", "kinematics"):
        shutil.rmtree(root / name)
    before = snapshot(project)

    class Batch(Worker):
        def run_all(self, folder, skip, log):
            dest = self.workspace_root / "outputs" / folder.name
            for name in (["A"] if missing else ["A", "B"]):
                complete(folder / name, dest / name)
            write(dest / "index.html")
            return RunResult(0, [])

    if missing:
        with pytest.raises(ValueError):
            job.run_analysis(project, Batch(project), print, full=True)
        assert snapshot(project) == before
    else:
        assert job.run_analysis(project, Batch(project), print, full=True)
        for name in ("A", "B"):
            assert (root / name / "kinematics/new.mot").is_file()
        assert (root / "skip/kinematics/old.mot").is_file()
        assert (project.output_dir / "skip/reports/previous.html").is_file()
        manifest = json.loads((root / "source/motionlab_inputs.json").read_text(encoding="utf-8"))
        assert not any(name.startswith("skip/") for name in manifest)
        assert manifest == dict(lab_projects.signature(root), **{"@skip_sync": False})


@pytest.mark.parametrize("cancel", [True, False])
def test_form_changes_apply_only_after_success(project, cancel):
    from pose2sim_pipeline_gui.config_adapter import config_text, load_config
    config = project.project_dir / "Config.toml"
    old = config.read_bytes()
    original = config_text(load_config(config))
    changed = original + "participant_mass = 82.0\n"
    preview = workspace.ConfigPreviewResult(config, True, original, changed, True)

    def check(stage, _):
        assert config.read_bytes() == old
        assert (stage / "Config.toml").read_text(encoding="utf-8") == changed
        if cancel:
            runner.cancel()

    runner = Worker(project, check)
    assert job.run_analysis(project, runner, print, preview=preview) is (not cancel)
    backups = list(project.project_dir.glob("Config.backup_*.toml"))
    if cancel:
        assert config.read_bytes() == old and not backups
    else:
        assert config.read_text(encoding="utf-8") == changed
        assert len(backups) == 1 and backups[0].read_bytes() == old


def test_reports_only_accepts_legacy_motion_without_config_and_no_signature_creation(project):
    p = project.project_dir
    (p / "Config.toml").unlink()
    (p / "source/motionlab_inputs.json").unlink()

    class Reports(Worker):
        def generate_reports(self, folder, log):
            dest = self.workspace_root / "outputs" / folder.name / "reports"
            write(dest / f"{folder.name}_关节活动度.html")
            write(dest / f"{folder.name}_关节活动度.xlsx")
            return RunResult(0, [])

    assert job.run_analysis(project, Reports(project), print, steps=["reports"])
    assert not (p / "source/motionlab_inputs.json").exists()


def test_reused_unidentified_detections_are_never_signed(project):
    p = project.project_dir
    (p / "source/motionlab_inputs.json").unlink()

    class Partial(Worker):
        def run_steps(self, folder, steps, skip, log):
            assert (folder / "pose/old.json").exists()
            assert "poseEstimation" not in steps
            assert "kinematics" in steps and "triangulation" in steps
            assert not (folder / "kinematics").exists()
            complete(folder, self.workspace_root / "outputs" / folder.name)
            return RunResult(0, [])

    assert job.run_analysis(project, Partial(project), print, steps=["synchronization", "reports"])
    assert not (p / "source/motionlab_inputs.json").exists()
    assert (p / "pose/old.json").exists()
    assert not list((p / "pose").rglob("cam*.json"))


def test_mtime_only_does_not_force_new_run_but_content_change_does(project):
    import os

    p = project.project_dir
    (p / "source/calibration_intrinsics/.imported").unlink()
    mot = p / "kinematics/old.mot"
    video = p / "videos/cam01.mp4"
    when = mot.stat().st_mtime_ns + 1_000_000_000
    os.utime(video, ns=(when, when))
    assert not lab_projects.inputs_changed(project)
    video.write_bytes(b"replaced")
    os.utime(video, ns=(when, when))
    assert lab_projects.inputs_changed(project)
    with pytest.raises(ValueError, match="旧二维"):
        job.run_analysis(project, Worker(project), print, steps=["kinematics", "reports"])


def test_external_calibration_edit_not_overwritten(project):
    label = project.project_dir / "calibration/Image_points.json"

    def edit(_stage, _output):
        label.write_bytes(b"external changes")

    with pytest.raises(ValueError, match="输入发生变化"):
        job.run_analysis(project, Worker(project, edit), print, full=True)
    assert label.read_bytes() == b"external changes"
    assert (project.project_dir / "kinematics/old.mot").is_file()


def test_refuse_out_of_project_journal(project):
    outside = write(paths.WORKSPACE_ROOT / "another.txt")
    stage = job._runs(project) / "20261220_131234_000001"
    write(stage / "pending.json", json.dumps([["../../another.txt", None, job._identity(outside)]]).encode())
    with pytest.raises(ValueError, match="超出"):
        job.recover_analysis(project)
    assert outside.read_bytes() == b"original"


def test_runner_keeps_parent_workspace_unchanged(monkeypatch):
    import os
    from types import SimpleNamespace

    seen = {}
    monkeypatch.setenv("POSE2SIM_WORKSPACE", "active")
    def observe(*args, **kwargs):
        seen.update(kwargs["env"])
        return SimpleNamespace(stdout=[], wait=lambda: 0)
    monkeypatch.setattr("pose2sim_pipeline_gui.runner.subprocess.Popen", observe)
    run = PipelineRunner()
    run.workspace_root = Path("temporary")
    assert run.generate_reports(Path("trial")).ok
    assert seen["POSE2SIM_WORKSPACE"] == "temporary"
    assert os.environ["POSE2SIM_WORKSPACE"] == "active"
