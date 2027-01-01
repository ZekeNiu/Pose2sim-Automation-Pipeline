"""Nested project identity across report staging, point review and saved estimates."""

from copy import copy
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from pose2sim_pipeline_gui import (
    analysis_run, lab_force as force, lab_projects, paths, pose_editor_ui as ui,
    project_folders as tree, video_provenance as provenance, workspace,
)
from test_lab_force import _case


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    root = tmp_path / "original"
    for module in (paths, workspace, lab_projects):
        for name, suffix in (("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
                             ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards")):
            monkeypatch.setattr(module, name, root / suffix, raising=False)
    tree.create_folder("训练")
    tree.create_folder("训练/一组")


@pytest.mark.parametrize("child", [Path("."), Path("早场")])
def test_refresh_reports_preserves_replay_proof_in_worker_workspace(child):
    w = lab_projects.fresh("训练/一组/深蹲")
    w.create()
    video = w.project_dir / child / "videos/cam01.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"original")
    raw = video.parent.parent / "pose/cam01_json/00001.json"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"{}")
    stop = threading.Event()
    proof = dict(version=1, video=provenance._digest(video, stop),
                 detections=provenance._detections({1: raw}, stop))
    provenance._save(video, proof)
    staged = copy(w)
    root = paths.WORKSPACE_ROOT / ".lab/runs/worker"
    staged.project_dir = root / "projects" / w.name
    analysis_run._prepare(w, staged, analysis_run._Plan([child], False, False, None, ("reports",)))
    copied = staged.project_dir / video.relative_to(w.project_dir)
    assert provenance._read(provenance._cache(copied, root)) == proof
    assert not (root / "projects" / "训练" / ".lab").exists()


@pytest.mark.parametrize("child", [Path("."), Path("早场")])
def test_review_creates_sibling_even_for_batch_child(monkeypatch, child):
    w = lab_projects.fresh("训练/一组/深蹲 01")
    w.create()
    saved, warnings = [], []
    session = SimpleNamespace(project=w.project_dir, trial=w.project_dir / child,
                              save=lambda key, *_: saved.append(key))
    editor = SimpleNamespace(job=None, session=session, background=lambda job, *_: job(None))
    monkeypatch.setattr(ui, "_warn", lambda _, message: warnings.append(str(message)))
    for name in ("深蹲 02", "深蹲 01", "../其他", "子目录/新建"):
        monkeypatch.setattr(ui, "text_input", lambda *_, **kw: (name, True))
        ui.Editor.save(editor, False)
    assert saved == ["训练/一组/深蹲 02"]
    assert len(warnings) == 3


def _batch(tmp_path, monkeypatch):
    # Establish the legacy batch boundary before the force result is written.
    (tmp_path / "original/projects/project/videos").mkdir(parents=True)
    trial, _, out, motion = _case(tmp_path, monkeypatch)
    return trial, out, motion


def test_force_history_moves_twice_without_rewriting_original_or_trusting_replaced_inputs(tmp_path, monkeypatch):
    trial, out, motion = _batch(tmp_path, monkeypatch)
    originals = {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}
    assert force.load_force(trial, motion=motion).linked
    tree.move("project", "训练/一组/project")
    tree.move("训练", "冬训")
    moved = paths.PROJECTS_DIR / "冬训/一组/project/test"
    track = moved / motion.relative_to(trial)
    series = force.load_force(moved, motion=track)
    assert series.current and series.linked
    current = series.result.output_dir
    assert current == paths.OUTPUTS_DIR / "冬训/一组/project/forcepose/test/cam01/run"
    assert all((current / name).read_bytes() == data for name, data in originals.items())
    (moved / "videos/cam01.mp4").write_bytes(b"replacement")
    history = force.load_force(moved, motion=track)
    assert history is not None and not history.current and not history.linked
    # The receipt is bound to the exact record, not just the trial name.
    metadata = current / "metadata.json"
    metadata.write_bytes(metadata.read_bytes() + b"\n")
    assert force.load_force(moved) is None


def test_single_project_force_result_with_other_owner_is_not_reassigned(tmp_path, monkeypatch):
    trial, out, _ = _batch(tmp_path, monkeypatch)
    # Simulate an old manual reorganization, with no MotionLab move to attest it.
    trial.rename(paths.PROJECTS_DIR / "训练/test")
    manual = paths.OUTPUTS_DIR / "训练/test/forcepose"
    manual.parent.mkdir(parents=True)
    lab_projects._publish_project(out.parents[1], manual)
    assert force.load_force(paths.PROJECTS_DIR / "训练/test") is None
    tree.move("训练/test", "训练/一组/test")
    assert force.load_force(paths.PROJECTS_DIR / "训练/一组/test") is None
    assert not list(paths.OUTPUTS_DIR.rglob(force._RELOCATION))


def test_force_move_rollback_and_single_project_origin(tmp_path, monkeypatch):
    trial, out, _ = _batch(tmp_path, monkeypatch)
    # Convert the synthetic run to a direct project result. Its old signature
    # stays stale, while its original measurements remain available.
    key = "训练/test"
    standalone = paths.PROJECTS_DIR / key
    trial.rename(standalone)
    force_root = paths.OUTPUTS_DIR / key / "forcepose"
    force_root.parent.mkdir(parents=True)
    lab_projects._publish_project(out.parents[1], force_root)
    folder = force_root / "cam01/run"
    meta = json.loads((folder / "metadata.json").read_bytes())
    meta["source_video"] = str(standalone / "videos/cam01.mp4")
    (folder / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    assert force.load_force(standalone) is not None
    rename = Path.rename

    def busy(source, destination):
        if source == force_root.parent:
            raise PermissionError("busy")
        return rename(source, destination)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", busy)
        with pytest.raises(PermissionError):
            tree.move(key, "test")
    assert not (folder / force._RELOCATION).exists()
    assert force.load_force(standalone) is not None
    tree.move(key, "test")
    moved = force.load_force(paths.PROJECTS_DIR / "test")
    assert moved is not None and not moved.current
