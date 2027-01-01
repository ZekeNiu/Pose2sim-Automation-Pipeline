"""Explorer-style changes are simulated only inside isolated test workspaces."""
import json
import shutil
from pathlib import Path

import pytest
import toml

from pose2sim_pipeline_gui import (
    analysis_run, lab_projects, paths, project_folders as tree,
    project_locations as locations, workspace,
)
from test_project_folders import inventory, isolated, sample, write


def rename(old, new):
    target = paths.project_dir(new)
    target.parent.mkdir(parents=True, exist_ok=True)
    paths.project_dir(old).rename(target)
    return target


def test_follow_project_then_whole_folder_including_hidden_and_old_batch():
    root = sample("纵跳")
    write(root.project_dir / "Trial/videos/cam01.mp4")
    write(root.project_dir / "Trial/Config.toml", toml.dumps({
        "project": {"project_dir": str(root.project_dir / "Trial")}}).encode())
    paths.project_dir("冬训/一组").mkdir(parents=True)
    hidden = sample("冬训/一组/左")
    tree.hide(hidden.name)
    first = locations.synchronize()
    assert not first.issues
    assert set(first.watched) == {paths.PROJECTS_DIR, paths.project_dir("冬训"), paths.project_dir("冬训/一组")}
    assert tree.projects() == ["纵跳"]
    assert tree.folders() == ["冬训", "冬训/一组"]
    with pytest.raises(ValueError):
        workspace.ProjectWorkspace("纵跳/Trial")
    rename(root.name, "冬训/一组/深蹲")
    with pytest.raises(ValueError):
        tree.remove("冬训/一组/深蹲")
    change = locations.synchronize()
    assert not change.issues and change.moved == {"纵跳": "冬训/一组/深蹲"}
    rename("冬训", "存档/训练")
    change = locations.synchronize()
    assert not change.issues
    assert change.moved == {"冬训": "存档/训练", "冬训/一组": "存档/训练/一组",
                            "冬训/一组/深蹲": "存档/训练/一组/深蹲", hidden.name: "存档/训练/一组/左"}
    assert tree.projects() == ["存档/训练/一组/深蹲"]
    w = workspace.ProjectWorkspace(tree.projects()[0])
    assert w.status().is_batch
    for folder in (w.project_dir, w.project_dir / "Trial"):
        assert toml.load(folder / "Config.toml")["project"]["project_dir"] == str(folder)
    for key in (w.name, "存档/训练/一组/左"):
        directory, output, history = tree._locations(key)
        assert (directory / "videos/cam01.mp4").read_bytes() == b"evidence"
        assert (output / "reports/old.html").read_bytes() == b"evidence"
        assert (history / "snapshot/before.mot").read_bytes() == b"evidence"
    tree.restore("存档/训练/一组/左")
    assert len(tree.projects()) == 2
    assert not locations.synchronize().moved


def test_initial_baseline_and_picker_are_read_only_outside_index():
    sample("项目")
    orphan = write(paths.OUTPUTS_DIR / "旧名/reports/before.html")
    before = inventory()
    assert not locations.synchronize().issues
    index = locations._index_file()
    stamp = index.stat().st_mtime_ns
    assert tree.projects() == ["项目"]
    workspace.ProjectWorkspace("项目")
    assert not locations.synchronize().issues
    assert index.stat().st_mtime_ns == stamp and inventory() == before
    write(paths.project_dir("旧名") / "videos/cam.mp4")
    assert "旧名" in locations.synchronize().blocked
    with pytest.raises(ValueError, match="其他结果"):
        tree.remove("旧名")
    assert orphan.read_bytes() == b"evidence"


def test_move_and_name_reuse_are_distinct_from_copy_then_remove():
    w = sample("原项目")
    unique = write(w.output_dir / "reports/source.html")
    write(w.project_dir / "source/motionlab_trial.json", json.dumps({
        "group_id": "a" * 32, "trial_id": "b" * 32, "version": 1}).encode())
    locations.synchronize()
    target = rename(w.name, "分组/新项目")
    shutil.copytree(target, w.project_dir)
    result = locations.synchronize()
    assert not result.moved and set(result.blocked) == {w.name, "分组/新项目"}
    with pytest.raises(ValueError):
        tree.remove(w.name)
    assert unique.is_file() and not paths.output_dir("分组/新项目").exists()
    w.project_dir.rename(paths.WORKSPACE_ROOT / "隔离的同名副本")
    assert locations.synchronize().moved == {w.name: "分组/新项目"}
    new_file = paths.output_dir("分组/新项目") / "reports/source.html"
    assert new_file.is_file()
    shutil.copytree(target, w.project_dir)
    result = locations.synchronize()
    assert w.name in result.blocked
    assert not result.moved and new_file.exists()
    target.rename(paths.WORKSPACE_ROOT / "移出")
    result = locations.synchronize()
    assert "分组/新项目" in result.missing
    assert not result.moved and new_file.exists()


@pytest.mark.parametrize("collision", ["output", "history", "replacement", "busy", "interrupted"])
def test_conflict_preserves_configs_outputs_and_history(collision):
    w = sample("甲")
    locations.synchronize()
    rename("甲", "新组/乙")
    if collision == "output":
        write(paths.output_dir("新组/乙") / "reports/own.html")
    if collision == "history":
        write(tree._locations("新组/乙")[2] / "snapshot/own.mot")
    if collision == "replacement":
        w.output_dir.rename(paths.WORKSPACE_ROOT / "原结果")
        write(w.output_dir / "reports/other.html")
    if collision == "interrupted":
        write(analysis_run._runs(w) / "20270101_010101_000000/pending.json", b"[]")
    before = inventory()
    if collision == "busy":
        with analysis_run._exclusive(w):
            result = locations.synchronize()
    else:
        result = locations.synchronize()
    assert "新组/乙" in result.blocked
    assert not result.moved and inventory() == before
    with pytest.raises(ValueError):
        workspace.ProjectWorkspace("新组/乙")
    with pytest.raises(ValueError):
        tree.remove("新组/乙")
    assert inventory() == before


@pytest.mark.parametrize("failure", ["history", "index"])
def test_external_rollback_does_not_move_user_directory_back(failure, monkeypatch):
    sample("旧")
    locations.synchronize()
    target = rename("旧", "另一层/新")
    before = inventory()
    rename_dir = Path.rename
    history = tree._locations("旧")[2]

    def busy(source, destination):
        if source == history:
            raise PermissionError("in use")
        return rename_dir(source, destination)

    with monkeypatch.context() as patch:
        if failure == "history":
            patch.setattr(Path, "rename", busy)
            assert locations.synchronize().blocked
        else:
            patch.setattr(locations, "_save", lambda *_: (_ for _ in ()).throw(PermissionError("index")))
            with pytest.raises(PermissionError):
                locations.synchronize()
    assert inventory() == before and target.is_dir()
    assert locations.synchronize().moved == {"旧": "另一层/新"}
    assert not lab_projects.inputs_changed(workspace.ProjectWorkspace("另一层/新"))


def test_internal_operations_keep_tracking_after_plain_folder_dissolves():
    paths.project_dir("普通").mkdir()
    sample("普通/原名")
    locations.synchronize()
    tree.move("普通/原名", "普通/改名")
    tree.dissolve("普通")
    assert not locations.synchronize().issues
    rename("改名", "外部改名")
    assert locations.synchronize().moved == {"改名": "外部改名"}
    tree.remove("外部改名")
    assert not locations.synchronize().missing
    sample("外部改名")
    assert not locations.synchronize().blocked


def test_move_into_existing_project_never_publishes_a_project_as_batch_child():
    a = sample("项目一")
    b = sample("项目二")
    locations.synchronize()
    a.project_dir.rename(b.project_dir / "项目一")
    result = locations.synchronize()
    assert not result.moved and "项目二" in result.blocked
    assert tree.projects() == ["项目二"]
    with pytest.raises(ValueError):
        tree.remove("项目二")
    assert a.output_dir.exists() and (b.project_dir / "项目一").exists()


@pytest.mark.parametrize("operation", ["move", "dissolve", "remove"])
def test_index_write_failure_rolls_back_in_app_operation(operation, monkeypatch):
    tree.create_folder("目录")
    w = sample("目录/项目")
    locations.synchronize()
    before = inventory()
    file = locations._index_file()
    original = file.read_bytes()
    with monkeypatch.context() as patch:
        def fail(*_):
            raise PermissionError("read-only index")
        patch.setattr(locations, "_save", fail)
        with pytest.raises(PermissionError):
            if operation == "move":
                tree.move(w.name, "改名")
            elif operation == "dissolve":
                tree.dissolve("目录")
            else:
                tree.remove(w.name)
    assert inventory() == before and file.read_bytes() == original
    assert not locations.synchronize().issues
    assert workspace.ProjectWorkspace(w.name).status().has_videos


def test_analysis_correction_copy_and_different_measurement_are_not_duplicates(tmp_path, monkeypatch):
    from dataclasses import replace
    from pose2sim_pipeline_gui import trial_group as group, trial_recordings as media
    from test_project_measurements import analysed

    monkeypatch.setattr(workspace, "normalize_video", lambda a, b: b.write_bytes(a.read_bytes()))
    w = workspace.ProjectWorkspace("训练")
    w.create()
    locations.synchronize()
    old = analysed(w, tmp_path)
    assert not locations.synchronize().issues
    clone = lab_projects.copy_project("副本", w.project_dir, single=True)
    derived = group.derive(w, "补拍")
    assert not locations.synchronize().issues
    assert group.info(clone).trial_id == group.info(w).trial_id
    assert group.info(derived).parent_id == group.info(w).trial_id
    edited = replace(old, recordings=tuple(replace(r, camera=3-r.camera) for r in old.recordings))
    media.save_sheet(w, edited, preserve_history=True, original=old)
    assert not locations.synchronize().issues
    rename(w.name, "分组/测试")
    assert locations.synchronize().moved == {w.name: "分组/测试"}
    assert not locations.synchronize().issues
    moved = workspace.ProjectWorkspace("分组/测试")
    assert media.read_sheet(moved.project_dir).trial_id == old.trial_id
    assert group.info(derived).parent_id == old.trial_id
    assert (clone.output_dir / "reports/jump.html").read_bytes() == b"report"
    assert list(tree._locations(moved.name)[2].rglob("jump.html"))


def test_force_provenance_for_externally_moved_legacy_batch(tmp_path, monkeypatch):
    from pose2sim_pipeline_gui import lab_force
    from test_nested_analysis import _batch

    trial, output, motion = _batch(tmp_path, monkeypatch)
    for module in (paths, workspace, lab_projects):
        for name, suffix in (("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
                             ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards")):
            monkeypatch.setattr(module, name, tmp_path / "original" / suffix, raising=False)
    originals = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    assert not locations.synchronize().issues
    target = rename("project", "归档/一组") / "test"
    assert locations.synchronize().moved == {"project": "归档/一组"}
    series = lab_force.load_force(target, motion=target / motion.relative_to(trial))
    assert series.current and series.linked
    assert all((series.result.output_dir / name).read_bytes() == data for name, data in originals.items())


def test_case_only_external_rename_rewrites_exact_spelling():
    sample("JUMP")
    locations.synchronize()
    rename("JUMP", "Jump")
    assert locations.synchronize().moved == {"JUMP": "Jump"}
    w = workspace.ProjectWorkspace("Jump")
    assert toml.load(w.project_dir / "Config.toml")["project"]["project_dir"] == str(w.project_dir)
    assert not locations.synchronize().issues


def test_invalid_index_never_overwrites_evidence():
    sample("训练")
    locations.synchronize()
    index = locations._index_file()
    index.write_bytes(b"broken")
    rename("训练", "改名")
    before = inventory()
    for fn in [locations.synchronize, lambda: tree.remove("改名")]:
        with pytest.raises(ValueError, match="位置记录"):
            fn()
    assert index.read_bytes() == b"broken" and inventory() == before


def test_external_rename_keeps_verified_calibration_undo(monkeypatch):
    import hashlib
    from pose2sim_pipeline_gui import kineo_bridge

    monkeypatch.setattr(kineo_bridge, "WORKSPACE_ROOT", paths.WORKSPACE_ROOT)
    w = sample("校准")
    folder = w.project_dir / kineo_bridge.WORK
    previous = toml.dumps({"project": {"project_dir": str(w.project_dir), "prior": True}}).encode()
    run = "a" * 32
    backup = write(folder / run / "previous_config.bin", previous)
    calib = write(w.project_dir / "calibration" / kineo_bridge.NAME, b"[calibration]\n")
    config = w.project_dir / "Config.toml"
    record = dict(run=run, active=hashlib.sha256(calib.read_bytes()).hexdigest(),
                  config=hashlib.sha256(config.read_bytes()).hexdigest(), old_target=None,
                  old_config=dict(digest=hashlib.sha256(previous).hexdigest(), mtime_ns=backup.stat().st_mtime_ns))
    write(folder / "active.json", json.dumps(record).encode())
    locations.synchronize()
    new = rename("校准", "甲/已标定")
    assert not locations.synchronize().issues
    kineo_bridge.rollback(new)
    assert toml.load(new / "Config.toml")["project"] == {"project_dir": str(new), "prior": True}


def test_directory_junction_cannot_take_over_old_key_or_block_other_projects(tmp_path):
    import os

    first = sample("已登记")
    sample("正常")
    locations.synchronize()
    other = tmp_path / "另一份资料"
    first.project_dir.rename(other)
    if os.name == "nt":
        from _winapi import CreateJunction
        CreateJunction(str(other), str(first.project_dir))
    else:
        first.project_dir.symlink_to(other, target_is_directory=True)
    rename("正常", "正常改名")
    result = locations.synchronize()
    assert result.moved == {"正常": "正常改名"}
    assert "已登记" in result.blocked
    with pytest.raises(ValueError):
        tree.remove("已登记")
    assert (other / "videos/cam01.mp4").read_bytes() == b"evidence"
