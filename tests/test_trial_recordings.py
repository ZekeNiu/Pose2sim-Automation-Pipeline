"""Trial assignment, local originals and protected analysis in an isolated workspace."""

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest

from pose2sim_pipeline_gui import lab_projects, paths, workspace
from pose2sim_pipeline_gui.trial_recordings import (
    RAW, RECORD, Recording, TrialSheet, assess, create_retake, inspect_sheet, next_trial, read_sheet, save_sheet,
)
from pose2sim_pipeline_gui.video import VideoInfo


PLAN = ("正面", "侧面")


@pytest.fixture
def trial(tmp_path, monkeypatch):
    for module in (paths, lab_projects, workspace):
        for key, suffix in (
            ("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
            ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards"),
        ):
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / suffix)

    def normalize(src, dst):
        dst.write_bytes(src.read_bytes() + b"-encoded")
        return VideoInfo(dst)

    monkeypatch.setattr(workspace, "normalize_video", normalize)
    monkeypatch.setattr(workspace, "inspect_video", lambda p: VideoInfo(p))
    w = workspace.ProjectWorkspace("试次一")
    w.create()
    return w


def clip(folder, contents, camera, name="录像.MOV"):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(contents)
    return Recording(path, camera)


@pytest.fixture
def pair(tmp_path):
    return clip(tmp_path / "设备甲", b"front", 1), clip(tmp_path / "设备乙", b"side", 2)


def reopen(w):
    return read_sheet(workspace.ProjectWorkspace(w.name).project_dir)


def inventory(w):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns)
            for root in (w.project_dir, w.output_dir) for p in root.rglob("*") if p.is_file()}


def test_plan_pending_and_missing_middle_then_confirm_after_reopen(trial, pair, tmp_path):
    plan = ("正面", "背面", "侧面")
    front, side = pair
    save_sheet(trial, TrialSheet(plan))
    empty = reopen(trial)
    assert empty.plan == plan and not assess(empty).complete
    save_sheet(trial, TrialSheet(plan, (replace(side, camera=3), front)))
    partial = reopen(trial)
    result = inspect_sheet(trial.project_dir, partial, verify=True)
    assert not result.complete and not result.ready
    assert any("缺少背面" in s and "cam02" not in s for s in result.issues)
    assert not lab_projects.videos(trial.project_dir)
    pending = clip(tmp_path / "设备丙", b"back", 0)
    save_sheet(trial, replace(partial, recordings=(*partial.recordings, pending)))
    for item in (*pair, pending):
        item.path.unlink()  # Devices have been disconnected.
    draft = reopen(trial)
    assert not assess(draft).complete and "待确认" in assess(draft).summary
    assert not lab_projects.videos(trial.project_dir)
    confirmed = tuple(replace(r, camera=r.camera or 2) for r in draft.recordings)
    save_sheet(trial, replace(draft, recordings=confirmed), original=draft)
    final = reopen(trial)
    assert final.trial_id == empty.trial_id
    assert inspect_sheet(trial.project_dir, final, verify=True).complete
    assert {r.camera: Path(r.origin) for r in final.recordings} == {1: front.path, 2: pending.path, 3: side.path}
    assert [p.read_bytes() for p in lab_projects.videos(trial.project_dir)] == [
        b"front-encoded", b"back-encoded", b"side-encoded",
    ]


def test_no_plan_does_not_prove_completeness_and_swap_preserves_originals(trial, pair, monkeypatch):
    front, side = pair
    save_sheet(trial, TrialSheet(recordings=(replace(front, camera=2), replace(side, camera=1))))
    first = reopen(trial)
    result = assess(first)
    assert result.ready and not result.complete and "无法判断" in result.summary
    monkeypatch.setattr(workspace, "normalize_video", lambda *_: pytest.fail("encoded a working copy twice"))
    swap = tuple(replace(r, camera=3 - r.camera) for r in first.recordings)
    save_sheet(trial, TrialSheet(PLAN, swap), original=first)
    second = reopen(trial)
    assert inspect_sheet(trial.project_dir, second, verify=True).complete
    assert {r.camera: r.path.read_bytes() for r in second.recordings} == {1: b"front", 2: b"side"}
    assert [p.read_bytes() for p in lab_projects.videos(trial.project_dir)] == [b"front-encoded", b"side-encoded"]
    assert any(p.read_bytes() == b"side" for p in (trial.project_dir / "source/_archive").glob("*/source/videos/cam01.*"))
    before = inventory(trial)
    with pytest.raises(ValueError, match="已更新"):
        save_sheet(trial, first, original=first)
    with pytest.raises(ValueError, match="机位"):
        trial.import_trial_videos([side.path, front.path])
    assert inventory(trial) == before


def test_unchanged_sheet_does_not_rewrite_or_archive_media(trial, pair):
    save_sheet(trial, TrialSheet(PLAN, pair))
    saved = reopen(trial)
    before = inventory(trial)
    save_sheet(trial, saved, original=saved)
    assert inventory(trial) == before and not (trial.project_dir / "source/_archive").exists()


@pytest.mark.parametrize("case", ["same-camera", "same-path", "renamed", "working-copy"])
def test_conflicts_identify_trial_and_views_without_publishing(trial, pair, tmp_path, case):
    front, side = pair
    if case == "same-camera":
        side = replace(side, camera=1)
    elif case == "same-path":
        side = replace(front, camera=2)
    elif case == "renamed":
        side = clip(tmp_path, b"front", 2, "另一个名字.mp4")
    else:
        side = Recording(tmp_path / "转码副本.mp4", 2)
        workspace.normalize_video(front.path, side.path)
    with pytest.raises(ValueError) as exc:
        save_sheet(trial, TrialSheet(PLAN, (front, side)))
    message = str(exc.value)
    assert trial.name in message and "正面" in message
    assert ("同一机位" if case == "same-camera" else "侧面") in message
    assert not inventory(trial)


def test_retake_preserves_originals_and_rejects_cross_take_reuse_both_ways(trial, pair, tmp_path):
    save_sheet(trial, TrialSheet(PLAN, pair))
    original = reopen(trial)
    before = inventory(trial)
    with pytest.raises(ValueError, match="原因"):
        create_retake(trial, "补拍", "  ")
    retake = create_retake(trial, "补拍", " 侧面被遮挡 ")
    draft = reopen(retake)
    assert draft.plan == PLAN and not draft.recordings and not lab_projects.videos(retake.project_dir)
    assert draft.trial_id != original.trial_id
    assert (draft.retake_id, draft.retake_of, draft.reason) == (original.trial_id, trial.name, "侧面被遮挡")
    fresh = (clip(tmp_path / "重拍甲", b"next", 1), clip(tmp_path / "重拍乙", b"new", 2))
    for source in (pair[0].path, lab_projects.videos(trial.project_dir)[0]):
        with pytest.raises(ValueError, match="试次一"):
            save_sheet(retake, TrialSheet(PLAN, (Recording(source, 1), fresh[1])))
    save_sheet(retake, TrialSheet(PLAN, fresh))
    final = reopen(retake)
    assert final.retake_id == original.trial_id and final.reason == draft.reason and assess(final).complete
    with pytest.raises(ValueError, match="补拍"):
        save_sheet(trial, TrialSheet(PLAN, (fresh[0], pair[1])))
    assert inventory(trial) == before
    third = workspace.ProjectWorkspace("试次三")
    third.create()
    with pytest.raises(ValueError, match="不同试次"):
        save_sheet(third, TrialSheet(PLAN, (pair[0], fresh[1])))
    assert not inventory(third)


@pytest.mark.parametrize("legacy", [True, False])
def test_offline_parent_still_excludes_original_and_working_files(trial, pair, legacy, tmp_path):
    if legacy:
        trial.import_trial_videos([r.path for r in pair])
    else:
        save_sheet(trial, TrialSheet(PLAN, pair))
    retake = create_retake(trial, "补拍", "重拍")
    before = inventory(retake)
    offline = tmp_path / "offline"
    assert trial.project_dir.resolve().is_relative_to(tmp_path.resolve())
    assert offline.resolve().is_relative_to(tmp_path.resolve())
    trial.project_dir.rename(offline)
    for path in (pair[0].path, offline / "videos/cam01.mp4"):
        with pytest.raises(ValueError, match="试次一"):
            save_sheet(retake, TrialSheet(PLAN, (Recording(path, 1),)))
    assert inventory(retake) == before


def test_sibling_retakes_cannot_share_a_video(trial, pair):
    save_sheet(trial, TrialSheet(PLAN))
    first = create_retake(trial, "补拍甲", "重拍")
    second = create_retake(trial, "补拍乙", "重拍")
    save_sheet(first, TrialSheet(PLAN, pair))
    with pytest.raises(ValueError, match="补拍甲"):
        save_sheet(second, TrialSheet(PLAN, (pair[0],)))
    assert not reopen(second).recordings


def test_plan_only_copy_and_next_trial_are_independent_of_the_previous_action(trial, pair):
    save_sheet(trial, TrialSheet(PLAN, (pair[0],)))
    copied = lab_projects.copy_project("迁移副本", trial.project_dir)
    assert reopen(copied).trial_id == reopen(trial).trial_id
    assert reopen(copied).recordings[0].path.is_relative_to(copied.project_dir)
    other = next_trial(trial, "第二跳", False)
    assert reopen(other).plan == PLAN and not reopen(other).recordings
    assert reopen(other).trial_id != reopen(trial).trial_id and not reopen(other).retake_of
    save_sheet(other, TrialSheet(PLAN, (pair[1],)))
    with pytest.raises(ValueError, match="不同试次"):
        save_sheet(trial, TrialSheet(PLAN, (*reopen(trial).recordings, pair[1])))


def test_legacy_working_files_of_different_projects_are_not_one_action(trial, pair):
    rows = []
    for i, item in enumerate(pair, 1):
        other = workspace.ProjectWorkspace(f"旧项目{i}")
        path = other.import_trial_videos([item.path])[0].path
        rows.append(Recording(path, i))
    with pytest.raises(ValueError, match="不同试次"):
        save_sheet(trial, TrialSheet(PLAN, tuple(rows)))


def test_analysis_preflight_requires_intact_recorded_inputs(trial, pair):
    from pose2sim_pipeline_gui.analysis_run import _plan

    save_sheet(trial, TrialSheet(PLAN, pair))
    def plan():
        return _plan(trial, False, False, True, False, None, ())

    with pytest.raises(ValueError, match="校准"):
        plan()
    (trial.project_dir / "calibration/camera.toml").write_text("[metadata]\n")
    assert plan().detects
    movie = lab_projects.videos(trial.project_dir)[0]
    stat = movie.stat()
    movie.write_bytes(b"x" * stat.st_size)
    os.utime(movie, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="cam01"):
        plan()
    save_sheet(trial, reopen(trial))
    assert plan().detects


@pytest.mark.parametrize("legacy", [True, False])
def test_existing_analysis_or_legacy_media_corrected_in_separate_project(trial, pair, legacy):
    if legacy:
        trial.import_trial_videos([r.path for r in pair])
    else:
        save_sheet(trial, TrialSheet(PLAN, pair))
    clip(trial.project_dir / "kinematics", b"mot", 0, "motion.mot")
    clip(trial.output_dir / "reports", b"report", 0, "index.html")
    lab_projects.remember_inputs(trial)
    before = inventory(trial)
    source = reopen(trial)
    if legacy:
        assert not source.trial_id and len(source.recordings) == 2
        assert all(not r.camera for r in source.recordings) and not assess(source).complete
    swapped = tuple(replace(r, camera=n) for n, r in enumerate(reversed(source.recordings), 1))
    with pytest.raises(ValueError, match="另存"):
        save_sheet(trial, TrialSheet(PLAN, swapped))
    fixed = save_sheet(trial, TrialSheet(PLAN, swapped), target_name="修正版")
    correction = reopen(fixed)
    assert correction.revision_of == trial.name and inspect_sheet(fixed.project_dir, correction, verify=True).complete
    assert [p.read_bytes() for p in lab_projects.videos(fixed.project_dir)] == [b"side-encoded", b"front-encoded"]
    assert not fixed.status().has_kinematics and not (fixed.output_dir / "reports/index.html").exists()
    assert inventory(trial) == before and not lab_projects.inputs_changed(trial)


@pytest.mark.parametrize("fault", ["encode", "publish"])
def test_failure_restores_both_trees_and_sheet(trial, pair, monkeypatch, tmp_path, fault):
    save_sheet(trial, TrialSheet(PLAN, pair))
    before = inventory(trial)
    if fault == "encode":
        def fail(*_):
            raise RuntimeError("encode failed")
        monkeypatch.setattr(workspace, "normalize_video", fail)
    else:
        rename = Path.rename

        def locked(path, target):
            if path.parent.name.startswith(".import-") and target == trial.project_dir / "videos":
                raise PermissionError("publish failed")
            return rename(path, target)

        monkeypatch.setattr(Path, "rename", locked)
    new = clip(tmp_path, b"replacement", 2)
    with pytest.raises((ValueError, PermissionError), match="failed"):
        save_sheet(trial, TrialSheet(PLAN, (pair[0], new)))
    assert inventory(trial) == before and inspect_sheet(trial.project_dir, reopen(trial), verify=True).complete


@pytest.mark.parametrize("kind", ["missing", "content", "extra", "raw-extra"])
def test_missing_tampered_or_unregistered_video_cannot_be_complete(trial, pair, kind):
    save_sheet(trial, TrialSheet(PLAN, pair))
    if kind == "missing":
        reopen(trial).recordings[0].path.unlink()
    elif kind == "content":
        working = lab_projects.videos(trial.project_dir)[0]
        stat = working.stat()
        working.write_bytes(b"x" * stat.st_size)
        os.utime(working, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    else:
        folder = RAW if kind == "raw-extra" else Path("videos")
        (trial.project_dir / folder / "unknown.mp4").write_bytes(b"another")
    result = inspect_sheet(trial.project_dir, reopen(trial), verify=True)
    assert result.issues and not result.ready and not result.complete


@pytest.mark.parametrize("kind", ["invalid-path", "swapped-camera"])
def test_tampered_record_does_not_redirect_originals_or_relabel_a_camera(trial, pair, kind):
    save_sheet(trial, TrialSheet(PLAN, pair))
    record = trial.project_dir / RECORD
    data = json.loads(record.read_text(encoding="utf-8"))
    first, second = data["recordings"]
    if kind == "invalid-path":
        first["path"] = "../cam01.mov"
    else:
        first["camera"], second["camera"] = second["camera"], first["camera"]
    record.write_text(json.dumps(data), encoding="utf-8")
    before = inventory(trial)
    with pytest.raises(ValueError, match="试次一"):
        reopen(trial)
    assert inventory(trial) == before
