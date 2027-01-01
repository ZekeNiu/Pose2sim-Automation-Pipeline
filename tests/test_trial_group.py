"""Logical project membership, movement, corrections and offline import."""
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil

import pytest

from pose2sim_pipeline_gui import lab_projects, paths, trial_group as group, workspace
from pose2sim_pipeline_gui.trial_recordings import (
    RECORD, Recording, TrialSheet, assess, read_sheet, save_sheet, view_name, view_names,
)

LAYOUT = dict(mode="capture", scope="static", cameras=[
    dict(name="左前方 45°", angle=-45, distance=3), dict(name="右前方 45°", angle=45, distance=3),
])
PLAN = tuple(row["name"] for row in LAYOUT["cameras"])
UNKNOWN = dict(mode="import", scope="line", cameras=[])


@pytest.fixture
def original(tmp_path, monkeypatch):
    for module in (paths, lab_projects, workspace):
        for key, suffix in (
            ("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
            ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards"),
        ):
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / suffix)
    monkeypatch.setattr(workspace, "normalize_video", lambda src, dst: dst.write_bytes(src.read_bytes() + b"mp4"))
    w = workspace.ProjectWorkspace("训练")
    w.create()
    return w


def clip(tmp_path, camera, data):
    path = tmp_path / str(camera) / "IMG_1234.mov"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return Recording(path, camera)


def clips(tmp_path):
    return clip(tmp_path, 2, b"right"), clip(tmp_path, 1, b"left")


def calibration(fx=500, count=2):
    return "".join(
        f"[cam{i + 1:02d}]\nsize=[640,480]\nmatrix=[[{fx},0,320],[0,{fx},240],[0,0,1]]\n"
        "distortions=[0,0,0,0]\nrotation=[0,0,0]\ntranslation=[0,0,0]\n" for i in range(count)
    )


def inventory(w):
    return {file: (file.read_bytes(), file.stat().st_mtime_ns)
            for root in (w.project_dir, w.output_dir) for file in root.rglob("*") if file.is_file()}


def test_three_members_reopen_switch_and_names(original, tmp_path):
    group.save_layout(original, LAYOUT)
    group.save_note(original, "首跳", title="热身")
    right, left = clips(tmp_path)
    save_sheet(original, TrialSheet(PLAN, (right, left)))
    second = group.create_member(original)
    save_sheet(second, TrialSheet(PLAN, (clip(tmp_path / "2", 1, b"another"),)))
    group.save_note(second, "缺右前方")
    third = group.create_member(original)
    loaded = group.list_group(workspace.ProjectWorkspace(third.name))
    assert [w.name for w in loaded] == [original.name, second.name, third.name]
    assert group.root(second).name == original.name == group.group_title(third)
    assert group.project_roots([third.name, original.name, second.name, "另一个"]) == [original.name, "另一个"]
    assert [group.info(w).title for w in loaded] == ["热身", "试次 02", "试次 03"]
    assert [group.info(w).note for w in loaded] == ["首跳", "缺右前方", ""]
    assert len({group.info(w).trial_id for w in loaded}) == 3
    assert all(group.info(w).trial_id == read_sheet(w.project_dir).trial_id for w in loaded)
    assert all(group.info(w).layout == LAYOUT for w in loaded)
    assert [len(read_sheet(w.project_dir).recordings) for w in loaded] == [2, 1, 0]
    assert view_names(second.project_dir) == PLAN
    assert view_name(("CAM 01",), 1) == "机位 1"
    assert view_name((), 7) == "机位 7"
    assert view_name((), 0) == "待确认"


@pytest.mark.parametrize("before", ["note", "recordings", "new-trial"])
def test_unknown_plan_keeps_one_id_without_inferring_positions(original, tmp_path, before):
    if before == "note":
        group.save_note(original, "待查")
    elif before == "new-trial":
        group.create_member(original)
    else:
        save_sheet(original, TrialSheet(recordings=clips(tmp_path)))
    known = group.info(original).trial_id or read_sheet(original.project_dir).trial_id
    assert known
    if before != "recordings":
        save_sheet(original, TrialSheet(recordings=clips(tmp_path)))
    group.save_layout(original, UNKNOWN)
    sheet = read_sheet(original.project_dir)
    assert known == group.info(original).trial_id == sheet.trial_id
    assert assess(sheet).ready and not assess(sheet).complete
    assert not view_names(original.project_dir)
    prior = [p.stat().st_mtime_ns for p in lab_projects.videos(original.project_dir)]
    group.save_layout(original, LAYOUT)
    assert assess(read_sheet(original.project_dir)).complete
    assert prior == [p.stat().st_mtime_ns for p in lab_projects.videos(original.project_dir)]


def test_plan_change_with_missing_subsequent_video_republishes(original, tmp_path):
    group.save_layout(original, LAYOUT)
    save_sheet(original, TrialSheet(PLAN, clips(tmp_path)))
    wider = dict(LAYOUT, cameras=[*LAYOUT["cameras"], dict(name="正前方", angle=0, distance=3)])
    group.save_layout(original, wider)
    assert not lab_projects.videos(original.project_dir)
    incomplete = read_sheet(original.project_dir)
    assert not assess(incomplete).complete and len(incomplete.recordings) == 2
    with pytest.raises(ValueError, match="计划内"):
        group.save_layout(original, dict(LAYOUT, cameras=LAYOUT["cameras"][:1]))
    assert group.info(original).layout == wider
    group.save_layout(original, LAYOUT)
    assert assess(read_sheet(original.project_dir)).complete
    assert len(lab_projects.videos(original.project_dir)) == 2


def test_calibration_snapshot_isolated_after_move_and_recalibration(original):
    group.save_layout(original, LAYOUT)
    source = original.project_dir / "calibration/Calib.toml"
    source.write_text(calibration(), encoding="utf-8")
    reused = group.create_member(original, reuse=True)
    assert group.info(reused).inherited_calibration
    assert (reused.project_dir / "calibration/Calib.toml").read_bytes() == source.read_bytes()
    assert not group.create_member(reused, reuse=False).status().has_calibration_toml
    moved = dict(LAYOUT, cameras=[dict(LAYOUT["cameras"][0], distance=4), LAYOUT["cameras"][1]])
    group.save_layout(reused, moved, moved=True)
    assert group.info(reused).calibration_changed
    assert group.calibration_changed(reused.project_dir)
    with pytest.raises(ValueError, match="重新校准"):
        group.create_member(reused, reuse=True)
    cal = reused.project_dir / "calibration/Calib.toml"
    cal.touch()
    assert group.info(reused).calibration_changed
    cal.write_text(calibration(fx=600))
    assert not group.info(reused).calibration_changed
    assert not group.calibration_changed(reused.project_dir)
    assert group.info(original).layout == LAYOUT and "500" in source.read_text()
    latest = group.create_member(reused, reuse=True)
    assert (latest.project_dir / "calibration/Calib.toml").read_bytes() == cal.read_bytes()


def test_reuse_requires_confirmed_bytes_before_and_during_copy(original, monkeypatch):
    group.save_layout(original, LAYOUT)
    source = original.project_dir / "calibration/Calib.toml"
    source.write_text(calibration())
    original_id = group.calibration_fingerprint(original.project_dir)
    source.write_text(calibration(fx=520))
    with pytest.raises(ValueError, match="相机参数已更改"):
        group.create_member(original, reuse=True, expected_calibration=original_id)
    confirmed = group.calibration_fingerprint(original.project_dir)
    second = group.create_member(original, reuse=True, expected_calibration=confirmed)
    assert group.info(second).inherited_calibration == confirmed
    copy = shutil.copy2

    def interrupted(src, dst):
        copy(src, dst)
        if src == source:
            source.write_text(calibration(fx=530))

    monkeypatch.setattr(shutil, "copy2", interrupted)
    with pytest.raises(ValueError, match="复制时已更改"):
        group.create_member(original, reuse=True, expected_calibration=confirmed)
    assert len(group.list_group(original)) == 2


def test_ambiguous_incomplete_or_wrong_count_cannot_be_reused(original):
    group.save_layout(original, LAYOUT)
    first = original.project_dir / "calibration/a.toml"
    second = first.with_name("b.toml")
    first.write_text(calibration(count=1))
    with pytest.raises(ValueError, match="计划"):
        group.create_member(original, reuse=True)
    first.write_text("[metadata]")
    with pytest.raises(ValueError, match="不完整"):
        group.create_member(original, reuse=True)
    first.write_text(calibration())
    second.write_text(calibration(fx=530))
    stamp = first.stat().st_mtime_ns
    os.utime(second, ns=(stamp, stamp))
    with pytest.raises(ValueError, match="多份"):
        group.create_member(original, reuse=True)
    assert len(group.list_group(original)) == 1
    group.save_layout(original, LAYOUT, moved=True)
    first.unlink()
    assert group.info(original).calibration_changed


def test_hand_copied_group_never_merges_duplicate_or_conflicting_members(original):
    group.save_layout(original, LAYOUT)
    second = group.create_member(original)
    manual = paths.PROJECTS_DIR / "手工副本"
    shutil.copytree(second.project_dir, manual)
    with pytest.raises(ValueError, match="编号冲突"):
        lab_projects.copy_project("新项目", original.project_dir)
    assert not (paths.PROJECTS_DIR / "新项目").exists()
    marker = manual / group.MEMBER
    data = json.loads(marker.read_text("utf-8"))
    data["number"] += 1
    marker.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="编号冲突"):
        group.create_member(original)


def test_external_import_does_not_infer_sibling_outputs_from_dir_name(original, tmp_path):
    group.save_layout(original, LAYOUT)
    other = group.create_member(original)
    archive = tmp_path / "external"
    source = archive / "projects" / original.name
    shutil.copytree(original.project_dir, source)
    shutil.copytree(other.project_dir, source.parent / other.name)
    unrelated = archive / "outputs" / original.name / "reports"
    unrelated.mkdir(parents=True)
    (unrelated / "secret.html").write_text("unrelated")
    (original.output_dir / "unrelated.txt").write_text("local unrelated")
    (original.output_dir / "reports").mkdir()
    (original.output_dir / "reports" / "current.html").write_text("local report")
    copied = lab_projects.copy_project("导入外部", source)
    assert len(group.list_group(copied)) == 2
    assert not copied.output_dir.exists()
    local = lab_projects.copy_project("本机另存", original.project_dir)
    assert (local.output_dir / "reports/current.html").read_text() == "local report"
    assert not (local.output_dir / "unrelated.txt").exists()


def test_same_content_cannot_cross_members_either_way_or_offline(original, tmp_path):
    group.save_layout(original, LAYOUT)
    right, left = clips(tmp_path)
    save_sheet(original, TrialSheet(PLAN, (right,)))
    second = group.create_member(original)
    with pytest.raises(ValueError, match="试次 01"):
        save_sheet(second, TrialSheet(PLAN, (replace(right, camera=1),)))
    save_sheet(second, TrialSheet(PLAN, (left,)))
    with pytest.raises(ValueError, match="试次 02"):
        save_sheet(original, TrialSheet(PLAN, (right, left)))
    original.project_dir.rename(tmp_path / "离线")
    with pytest.raises(ValueError, match="重复"):
        save_sheet(second, TrialSheet(PLAN, (right, left)))


@pytest.mark.parametrize("grouped", [False, True])
def test_correction_stays_in_group_but_does_not_count_as_new_take(original, tmp_path, grouped):
    if grouped:
        group.save_layout(original, LAYOUT)
    save_sheet(original, TrialSheet(PLAN, clips(tmp_path)))
    (original.project_dir / "kinematics").mkdir()
    (original.project_dir / "kinematics/result.mot").write_bytes(b"accepted-result")
    (original.output_dir / "index.html").write_bytes(b"report")
    before = inventory(original)
    previous = read_sheet(original.project_dir)
    fixed = replace(previous, recordings=tuple(replace(row, camera=3-row.camera) for row in previous.recordings))
    revised = save_sheet(original, fixed, target_name=group.safe_revision_name(original))
    group.save_layout(revised, LAYOUT)
    assert group.info(revised).revision == 1
    assert group.info(revised).trial_id == previous.trial_id == group.info(original).trial_id
    assert group.info(revised).number == group.info(original).number == 1
    third = group.create_member(revised)
    assert group.info(third).number == 2
    assert [w.name for w in group.list_group(original)] == [original.name, revised.name, third.name]
    assert inventory(original) == before
    new = lab_projects.copy_project("另存", third.project_dir)
    members = group.list_group(new)
    assert len(members) == 3 and (new.output_dir / "index.html").read_bytes() == b"report"
    assert read_sheet(members[1].project_dir).revision_of == new.name
    assert group.info(new).group_id != group.info(original).group_id
    assert group.info(new).trial_id == group.info(original).trial_id
    assert inventory(original) == before


def test_legacy_ungrouped_is_read_only_and_no_name_inference(original, tmp_path):
    movie = original.project_dir / "videos/cam01.mp4"
    movie.write_bytes(b"legacy")
    workspace.ProjectWorkspace(original.name + "_试次02").create()
    before = inventory(original)
    assert not group.info(original).layout
    assert len(group.list_group(original)) == 1
    other = group.create_member(original)
    assert len(group.list_group(other)) == 2
    assert other.name != original.name + "_试次02"
    assert inventory(original) == before
    with pytest.raises(ValueError, match="重复"):
        save_sheet(other, TrialSheet(recordings=(clip(tmp_path, 1, b"legacy"),)))
    group.save_note(original, "旧项目说明")
    assert movie.read_bytes() == b"legacy" and not (original.project_dir / RECORD).exists()
    assert read_sheet(original.project_dir).recordings[0].path == movie
    assert group.info(original).group_id == group.info(other).group_id


@pytest.mark.parametrize("layout", [LAYOUT, UNKNOWN])
def test_missing_registered_sheet_never_falls_back_to_legacy(original, tmp_path, layout):
    group.save_layout(original, layout)
    save_sheet(original, replace(read_sheet(original.project_dir), recordings=clips(tmp_path)))
    (original.project_dir / RECORD).unlink()
    before = inventory(original)
    with pytest.raises(ValueError, match="录像记录缺失"):
        read_sheet(original.project_dir)
    with pytest.raises(ValueError, match="录像记录缺失"):
        group.save_layout(original, UNKNOWN)
    assert inventory(original) == before


def test_invalid_layout_or_record_not_overwritten(original):
    group.save_layout(original, LAYOUT)
    before = inventory(original)
    with pytest.raises(ValueError):
        group.save_layout(original, dict(LAYOUT, cameras=[LAYOUT["cameras"][1]] * 2))
    assert inventory(original) == before
    path = original.project_dir / group.MEMBER
    data = json.loads(path.read_text("utf-8"))
    data["version"] = 99
    path.write_text(json.dumps(data))
    before = inventory(original)
    with pytest.raises(ValueError, match="试次资料"):
        group.save_note(original, "不可覆盖")
    assert inventory(original) == before
    assert original.name in group.project_roots([original.name])


def test_failed_group_publication_or_layout_change_restores_files(original, tmp_path, monkeypatch):
    group.save_layout(original, LAYOUT)
    other = group.create_member(original)
    before = inventory(original)
    publish = lab_projects._publish_project

    def fail(folder, target):
        if "试次02" in target.name:
            raise OSError("failed")
        publish(folder, target)

    monkeypatch.setattr(lab_projects, "_publish_project", fail)
    with pytest.raises(OSError, match="failed"):
        lab_projects.copy_project("测试迁移", original.project_dir)
    assert not (paths.PROJECTS_DIR / "测试迁移").exists()
    assert not (paths.OUTPUTS_DIR / "测试迁移").exists()
    assert inventory(original) == before and group.info(other).layout == LAYOUT
    saved = read_sheet(other.project_dir)
    old = Path.replace
    def fail_replace(path, target):
        if target == other.project_dir / RECORD:
            raise OSError("locked")
        return old(path, target)
    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(OSError, match="locked"):
        group.save_layout(other, UNKNOWN)
    assert group.info(other).layout == LAYOUT and read_sheet(other.project_dir) == saved
