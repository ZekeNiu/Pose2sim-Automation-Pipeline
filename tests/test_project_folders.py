"""All destructive operations below use a new, isolated synthetic workspace."""
import hashlib
import json
import os
from pathlib import Path

import pytest
import toml

from pose2sim_pipeline_gui import analysis_run, lab_projects, paths, project_folders as tree, workspace


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    for module in (paths, workspace, lab_projects):
        for name, suffix in (("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
                             ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards")):
            monkeypatch.setattr(module, name, tmp_path / suffix, raising=False)
    paths.ensure_workspace()


def write(file, data=b"evidence"):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    return file


def sample(key):
    w = lab_projects.fresh(key)
    w.create()
    write(w.project_dir / "videos/cam01.mp4")
    config = toml.dumps({"project": {"project_dir": str(w.project_dir), "name": "原片"}})
    write(w.project_dir / "Config.toml", (config + "# keep comment\n").encode())
    write(w.project_dir / "kinematics/result.mot")
    write(w.output_dir / "reports/old.html")
    write(paths.WORKSPACE_ROOT / ".lab/history" / key / "snapshot/before.mot")
    lab_projects.remember_inputs(w)
    return w


def inventory():
    return {p: p.read_bytes() for root in (paths.PROJECTS_DIR, paths.OUTPUTS_DIR, paths.WORKSPACE_ROOT / ".lab/history")
            if root.exists() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("key", ["", ".", "..", "../A", "/root", "A/", "A//B", "A/./B", "A/../B",
                                "C:project", "A\\..\\B", "A/.hidden", "a|b", "x/aux", "x/COM¹.csv",
                                "x/Bad.", " bad", "bad ", "A/文件\t夹", "A/NUL.txt", "a" * 81])
def test_refuse_unsafe_names(key):
    with pytest.raises(ValueError):
        workspace.ProjectWorkspace(key)
    with pytest.raises(ValueError):
        tree.create_folder(key)


def test_same_names_in_distinct_folders_with_legacy_batch():
    root = sample("纵跳 01")
    tree.create_folder("冬训")
    tree.create_folder("冬训/张三")
    nested = sample("冬训/张三/纵跳 01")
    assert workspace.ProjectWorkspace("冬训\\张三\\纵跳 01").name == nested.name
    assert nested.output_dir != root.output_dir
    assert paths.PROJECTS_DIR / nested.name == nested.project_dir
    assert tree.contents() == (["冬训"], ["纵跳 01"])
    assert tree.contents("冬训/张三") == ([], [nested.name])
    assert tree.folders() == ["冬训", "冬训/张三"]
    assert workspace.list_projects() == [nested.name, root.name]
    for key in ("冬训", "冬训/张三", "纵跳 01/内部", nested.name + "/videos"):
        with pytest.raises(ValueError):
            workspace.ProjectWorkspace(key)
    with pytest.raises(FileExistsError):
        tree.available(nested.name)
    write(root.project_dir / "Child/videos/cam01.mp4")
    write(root.project_dir / "Child/Config.toml", b"[project]\n")
    assert root.status().is_batch
    with pytest.raises(ValueError):
        tree.move("纵跳 01/Child", "new")
    with pytest.raises(ValueError):
        tree.move("冬训", "冬训/张三/冬季")
    assert root.status().is_batch and nested.project_dir.exists()


def test_move_and_rename_preserve_config_provenance_and_history():
    w = sample("步行 01")
    old_stat = (w.project_dir / "Config.toml").stat()
    assert not lab_projects.inputs_changed(w)
    tree.create_folder("训练")
    tree.create_folder("训练/一组")
    tree.move(w.name, "训练/一组/步行 01")
    tree.move("训练", "冬训")
    tree.move("冬训/一组/步行 01", "冬训/一组/测试 01")
    new = workspace.ProjectWorkspace("冬训/一组/测试 01")
    cfg = new.project_dir / "Config.toml"
    assert cfg.stat().st_mtime_ns == old_stat.st_mtime_ns
    assert "# keep comment" in cfg.read_text(encoding="utf-8")
    assert toml.load(cfg)["project"] == {"project_dir": str(new.project_dir), "name": "原片"}
    assert not lab_projects.inputs_changed(new)
    assert (new.project_dir / "videos/cam01.mp4").read_bytes() == b"evidence"
    assert (new.output_dir / "reports/old.html").read_bytes() == b"evidence"
    assert (paths.WORKSPACE_ROOT / ".lab/history" / new.name / "snapshot/before.mot").read_bytes() == b"evidence"
    assert not w.project_dir.exists() and not w.output_dir.exists()
    tree.dissolve("冬训/一组")
    tree.dissolve("冬训")
    assert tree.contents() == ([], ["测试 01"])
    assert not lab_projects.inputs_changed(workspace.ProjectWorkspace("测试 01"))


def test_rebase_batch_configs_without_blessing_unrelated_input_changes():
    w = sample("组")
    write(w.project_dir / "单次/Config.toml", b'[project]\nproject_dir = "old"  # batch\n')
    write(w.project_dir / "单次/videos/cam01.mp4")
    write(w.output_dir / "单次/reports/index.html")
    old = json.loads((w.project_dir / "source/motionlab_inputs.json").read_text())
    with (w.project_dir / "Config.toml").open("ab") as file:
        file.write(b"changed=true\n")
    tree.move(w.name, "组2")
    moved = workspace.ProjectWorkspace("组2")
    child = moved.project_dir / "单次"
    assert toml.load(child / "Config.toml")["project"]["project_dir"] == str(child)
    assert lab_projects.inputs_changed(moved)
    old_hash = old["Config.toml"]
    assert json.loads((moved.project_dir / "source/motionlab_inputs.json").read_text())["Config.toml"] == old_hash
    assert old_hash != hashlib.sha256((moved.project_dir / "Config.toml").read_bytes()).hexdigest()


def test_dissolve_refuses_to_merge_colliding_children_and_includes_hidden():
    tree.create_folder("夹")
    sample("夹/第一组")
    hidden = sample("夹/第二组")
    sample("第二组")
    tree.hide(hidden.name)
    before = inventory()
    with pytest.raises(FileExistsError):
        tree.dissolve("夹")
    assert inventory() == before
    tree.move("第二组", "第三组")
    tree.dissolve("夹")
    assert tree.hidden("第二组")
    assert "第二组" not in workspace.list_projects()
    tree.restore("第二组")
    assert set(workspace.list_projects()) == {"第一组", "第二组", "第三组"}


@pytest.mark.parametrize("operation", ["move", "dissolve", "remove"])
def test_in_use_outputs_roll_back_every_tree_and_config(operation, monkeypatch):
    tree.create_folder("分组")
    sample("分组/甲")
    w = sample("分组/乙")
    before = inventory()
    rename = Path.rename

    def busy(source, destination):
        if source == w.output_dir:
            raise PermissionError("busy")
        return rename(source, destination)

    monkeypatch.setattr(Path, "rename", busy)
    with pytest.raises(PermissionError):
        if operation == "move":
            tree.move(w.name, "新位置")
        elif operation == "remove":
            tree.remove(w.name)
        else:
            tree.dissolve("分组")
    assert inventory() == before
    assert not (paths.PROJECTS_DIR / "新位置").exists()
    assert not list((paths.WORKSPACE_ROOT / ".lab").glob("deleting-*"))


def test_hide_restore_then_remove_only_selected_project(tmp_path):
    external = write(tmp_path / "手机原片/01.mp4")
    tree.create_folder("上层")
    untouched = sample("独立")
    before = inventory()
    w = sample("上层/独立")
    write(w.project_dir / "source/videos/recordings.json", json.dumps({"origin": str(external)}).encode())
    tree.hide(w.name)
    assert workspace.list_projects() == [untouched.name] and tree.hidden(w.name)
    tree.restore(w.name)
    assert w.name in workspace.list_projects()
    with pytest.raises(ValueError):
        tree.remove("上层")
    tree.remove(w.name)
    assert external.read_bytes() == b"evidence"
    assert inventory() == before
    assert not any(p.exists() for p in tree._locations(w.name))
    tree.dissolve("上层")


def test_reject_unrelated_outputs_or_missing_project_and_conflicting_history():
    build = write(paths.OUTPUTS_DIR / "_installer/runtime.zip")
    write(paths.PROJECTS_DIR / "_installer/videos/cam01.mp4")
    with pytest.raises(ValueError):
        tree.remove("_installer")
    with pytest.raises(ValueError):
        tree.move("_installer", "new")
    assert build.read_bytes() == b"evidence"
    write(paths.WORKSPACE_ROOT / ".lab/history/档案/example.txt")
    with pytest.raises(FileExistsError):
        tree.available("档案")
    write(paths.PROJECTS_DIR / "其他/用户数据.txt")
    with pytest.raises(ValueError):
        tree.remove("其他")


def test_dissolve_preserves_unexpected_data_and_rejects_unmatched_outputs():
    tree.create_folder("组")
    sample("组/测试")
    output = write(paths.OUTPUTS_DIR / "组/找不到对应项目的资料/notes.txt")
    with pytest.raises(ValueError):
        tree.move("组", "其他")
    assert output.read_bytes() == b"evidence"
    unrelated = write(paths.PROJECTS_DIR / "组/notes.txt")
    with pytest.raises(ValueError):
        tree.dissolve("组")
    assert unrelated.read_bytes() == b"evidence"
    assert workspace.list_projects() == ["组/测试"]


def test_failed_config_update_restores_other_members(monkeypatch):
    tree.create_folder("组")
    sample("组/甲")
    sample("组/乙")
    before = inventory()
    replace = Path.replace
    calls = []

    def fail_second(src, dest):
        if dest.name == "Config.toml":
            calls.append(dest)
            if len(calls) == 2:
                raise PermissionError("occupied")
        return replace(src, dest)

    monkeypatch.setattr(Path, "replace", fail_second)
    with pytest.raises(PermissionError):
        tree.move("组", "新组")
    assert inventory() == before
    assert workspace.list_projects() == ["组/乙", "组/甲"]


def test_case_only_rename_keeps_one_project():
    sample("JUMP")
    tree.move("JUMP", "Jump")
    assert tree.contents() == ([], ["Jump"])
    assert (paths.OUTPUTS_DIR / "Jump/reports/old.html").exists()
    assert toml.load(paths.PROJECTS_DIR / "Jump/Config.toml")["project"]["project_dir"] == str(paths.PROJECTS_DIR / "Jump")


@pytest.mark.parametrize("damaged", ["", "config", "backup"])
def test_moved_project_can_undo_kineo_only_with_intact_inputs(monkeypatch, damaged):
    from pose2sim_pipeline_gui import kineo_bridge

    monkeypatch.setattr(kineo_bridge, "WORKSPACE_ROOT", paths.WORKSPACE_ROOT)
    w = sample("训练")
    run = "a" * 32
    folder = w.project_dir / kineo_bridge.WORK
    previous = toml.dumps({"project": {"project_dir": str(w.project_dir), "prior": True}}).encode()
    backup = write(folder / run / "previous_config.bin", previous)
    calib = write(w.project_dir / "calibration" / kineo_bridge.NAME, b"[calibration]\n")
    config = w.project_dir / "Config.toml"
    record = dict(run=run, active=hashlib.sha256(calib.read_bytes()).hexdigest(),
                  config=hashlib.sha256(config.read_bytes()).hexdigest(), old_target=None,
                  old_config=dict(digest=hashlib.sha256(previous).hexdigest(), mtime_ns=backup.stat().st_mtime_ns))
    write(folder / "active.json", json.dumps(record).encode())
    if damaged:
        with (config if damaged == "config" else backup).open("ab") as file:
            file.write(b"# manual edit")
    tree.create_folder("已完成")
    tree.move(w.name, "已完成/训练 01")
    target = paths.project_dir("已完成/训练 01")
    if damaged:
        with pytest.raises(ValueError, match="配置已修改|备份校验失败"):
            kineo_bridge.rollback(target)
        assert (target / "calibration" / kineo_bridge.NAME).exists()
    else:
        kineo_bridge.rollback(target)
        assert toml.load(target / "Config.toml")["project"] == {"project_dir": str(target), "prior": True}
        assert not (target / "calibration" / kineo_bridge.NAME).exists()


def test_lock_prevents_folder_operations_during_analysis():
    tree.create_folder("组")
    w = sample("组/样本")
    with analysis_run._exclusive(w):
        for fn in (lambda: tree.move("组", "其他"), lambda: tree.remove(w.name), lambda: tree.dissolve("组")):
            with pytest.raises(ValueError, match="分析"):
                fn()
    assert w.project_dir.exists()


def test_reject_linked_roots_and_contents(tmp_path):
    external = write(tmp_path / "outside/data")
    w = sample("测试")

    def make_link(link, target):
        if os.name == "nt":
            # Directory junctions do not require developer-mode symlink privileges.
            from _winapi import CreateJunction

            CreateJunction(str(target), str(link))
        else:
            link.symlink_to(target, target_is_directory=True)

    make_link(w.project_dir / "source/link", external.parent)
    with pytest.raises(ValueError):
        tree.remove(w.name)
    with pytest.raises(ValueError):
        tree.move(w.name, "重命名")
    make_link(paths.PROJECTS_DIR / "linked", w.project_dir)
    with pytest.raises(ValueError):
        workspace.ProjectWorkspace("linked")
    assert external.read_bytes() == b"evidence"
