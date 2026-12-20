"""Use generated OpenPose records in a temporary workspace only."""

import json
from pathlib import Path

import numpy as np
import pytest

from pose2sim_pipeline_gui import lab_projects, paths, workspace
from pose2sim_pipeline_gui import pose_editor as ed
from pose2sim_pipeline_gui.runner import RunResult

pytest.importorskip("Pose2Sim.Utilities.pose_editor")


@pytest.fixture
def trial(tmp_path, monkeypatch):
    for module in (ed, lab_projects, paths, workspace):
        for key, sub in (
            ("WORKSPACE_ROOT", ""),
            ("PROJECTS_DIR", "projects"),
            ("OUTPUTS_DIR", "outputs"),
            ("GENERATED_CHECKERBOARD_DIR", "boards"),
        ):
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / sub)
    w = workspace.ProjectWorkspace("动作")
    w.create()
    w.write_config(ed.PipelineSettings(w.name))
    clip = w.project_dir / "videos/cam01.mp4"
    clip.write_bytes(b"test video bytes")
    monkeypatch.setattr(ed.Clip, "open", lambda path: ed.Clip(path, 5, 100, 100, 50.0, ed._stamp(path)))
    for i in range(5):
        person = {"pose_keypoints_2d": [float(i + 1), 35.0, 0.25 if i == 2 else 0.88] + [35.0, 70.0, 0.9] * 25}
        for layer, n in ((ed.RAW, i), (ed.SYNC, i - 1), (ed.ALIGNED, i - 1)):
            if n < 0:
                continue
            file = w.project_dir / layer / "cam01_json" / f"cam01_{n:06d}.json"
            file.parent.mkdir(exist_ok=True, parents=True)
            other = {"pose_keypoints_2d": [90.0, 50.0, 0.7] * 26}
            file.write_text(
                json.dumps({"meta": 42, "people": [person] if layer == ed.ALIGNED else [other, person]})
            )
    return w.project_dir


def test_aligned_exact_person_revision(trial):
    s = ed.Session(trial, trial)
    assert s.layer == ed.ALIGNED and s.clips[0].offset == 1
    before = {p: p.read_bytes() for p in trial.rglob("*.json")}
    s.change((0, 1, 0, 3), (12.0, 22.0, 1.0))
    revision = s.save("校对")
    assert ed.is_revision(revision.project_dir)
    for layer, n, slot in [(ed.ALIGNED, 1, 0), (ed.SYNC, 1, 1), (ed.RAW, 2, 1)]:
        rel = Path(layer) / "cam01_json" / f"cam01_{n:06d}.json"
        data = json.loads((revision.project_dir / rel).read_text())
        assert data["meta"] == 42 and data["people"][slot]["pose_keypoints_2d"][9:12] == [12.0, 22.0, 1.0]
        if slot == 1:
            assert data["people"][0] == json.loads(before[trial / rel])["people"][0]
    assert all(p.read_bytes() == value for p, value in before.items())
    with pytest.raises(FileExistsError):
        s.save("校对")
    assert ed.Session(revision.project_dir, revision.project_dir).layer == ed.ALIGNED


def test_all_frames_blank_and_undo(trial):
    s = ed.Session(trial, trial, mode="blank")
    assert not s.can_analyze and s.numbers == list(range(5))
    assert not s.inspect(0).problems
    key = (0, 4, 0, 3)
    s.change(key, (15.0, 22.0, 1.0))
    s.change(key, ed.EMPTY)
    s.undo()
    assert s.edits[key][0] == 15.0
    s.undo()
    assert not s.edits
    s.undo(True)
    w = s.save("手动")
    assert len(list((w.project_dir / "pose/cam01_json").glob("*.json"))) == 5
    assert np.allclose(ed.Session(w.project_dir, w.project_dir).points(0, 4, 0)[3], [15.0, 22.0, 1.0])


def test_low_confidence_jump_and_missing(trial):
    s = ed.Session(trial, trial)
    assert "低置信度" in s.inspect(0).problems[0, 1, 0, 0]
    s.change((0, 1, 0, 2), (9.0, 5.0, 1.0))
    s.change((0, 3, 0, 3), ed.EMPTY)
    flags = s.inspect(0).problems
    assert "跳变" in flags[0, 1, 0, 2]
    assert "缺失" in flags[0, 3, 0, 3]
    with pytest.raises(ValueError):
        s.change((0, 1, 0, 2), (100.0, 1.0, 1.0))


def test_changed_source_does_not_publish(trial):
    s = ed.Session(trial, trial)
    orig = trial / "pose/cam01_json/cam01_000001.json"
    orig.write_text("{}")
    with pytest.raises(ValueError, match="已改变"):
        s.save("冲突")
    assert not (trial.parent / "冲突").exists()
    assert orig.read_text() == "{}"


def test_conflicting_timeline_falls_back(trial):
    files = sorted((trial / "pose-associated/cam01_json").glob("*.json"))
    files[2].write_bytes(files[0].read_bytes())
    s = ed.Session(trial, trial)
    assert s.layer == ed.RAW and s.notice and not s.links


@pytest.mark.parametrize("mode,first", [("best", "triangulation"), ("raw", "synchronization")])
def test_rebuild_preserves_layer(trial, mode, first):
    s = ed.Session(trial, trial, mode=mode)
    rev = s.save("下游")

    class Runner:
        cancelled = False

        def run_steps(self, folder, steps, skip, log):
            assert "poseEstimation" not in steps
            assert steps[0] == first and steps[-1] == "reports"
            return RunResult(0, [])

    assert ed.rebuild(rev, Runner()) == rev
