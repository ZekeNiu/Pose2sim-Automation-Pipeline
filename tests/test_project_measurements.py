"""One visible project per measurement, including migrated and reassigned footage."""
from dataclasses import replace

import pytest

from pose2sim_pipeline_gui import analysis_run, lab_projects, paths, project_folders as folders
from pose2sim_pipeline_gui import trial_group as group, trial_recordings as media, workspace

LAYOUT = dict(mode="import", scope="static", cameras=[
    dict(name="正面", angle=0, distance=None), dict(name="侧方", angle=90, distance=None),
])


@pytest.fixture
def project(tmp_path, monkeypatch):
    for module in (paths, lab_projects, workspace):
        for key, sub in (("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
                         ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards")):
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / sub)
    monkeypatch.setattr(workspace, "normalize_video", lambda a, b: b.write_bytes(a.read_bytes()))
    paths.ensure_workspace()
    folders.create_folder("冬训")
    folders.create_folder("冬训/运动员 1")
    w = workspace.ProjectWorkspace("冬训/运动员 1/纵跳 01")
    w.create()
    return w


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def snap(w):
    return {p: p.read_bytes() for d in (w.project_dir, w.output_dir) for p in d.rglob("*") if p.is_file()}


def analysed(w, tmp_path):
    group.save_layout(w, LAYOUT)
    sheet = media.read_sheet(w.project_dir)
    clips = tuple(media.Recording(write(tmp_path / k / "IMG.mp4", k.encode()), n)
                  for n, k in enumerate(("one", "two"), 1))
    media.save_sheet(w, replace(sheet, recordings=clips))
    write(w.project_dir / "kinematics/jump.mot", b"motion")
    write(w.project_dir / "calibration/matched.toml", b"[metadata]")
    write(w.output_dir / "reports/jump.html", b"report")
    write(w.output_dir / "forcepose/one/sample.csv", b"force")
    write(w.output_dir / "captures/source.mp4", b"capture")
    return media.read_sheet(w.project_dir)


def test_legacy_annotation_preserves_unmapped_media_and_reports(project):
    write(project.project_dir / "videos/channel_2.mp4", b"two")
    write(project.output_dir / "reports/read.html", b"old")
    original = snap(project)
    group.save_layout(project, LAYOUT)
    assert original.items() <= snap(project).items()
    assert media.view_names(project.project_dir) == ("正面", "侧方")
    old = media.read_sheet(project.project_dir)
    assert not old.trial_id and not old.recordings[0].camera and not media.assess(old).complete
    assert not (project.project_dir / media.RECORD).exists()
    media.save_sheet(project, replace(old, recordings=(replace(old.recordings[0], camera=2),)),
                     original=old, preserve_history=True)
    assert not group.info(project).legacy_layout
    assert media.read_sheet(project.project_dir).recordings[0].camera == 2
    assert not media.assess(media.read_sheet(project.project_dir)).complete


def test_rename_slot_updates_labels_only(project, tmp_path):
    original = analysed(project, tmp_path)
    old = snap(project)
    new = dict(LAYOUT, cameras=[dict(LAYOUT["cameras"][0], name="前方"), LAYOUT["cameras"][1]])
    group.save_layout(project, new)
    assert media.read_sheet(project.project_dir) == replace(original, plan=("前方", "侧方"))
    for path, content in old.items():
        if path.name not in {"recordings.json", "motionlab_trial.json"}:
            assert path.read_bytes() == content


def test_correction_same_project_archive_and_rollback(project, tmp_path, monkeypatch):
    old = analysed(project, tmp_path)
    updated = replace(old, recordings=tuple(replace(r, camera=3-r.camera) for r in old.recordings))
    before = snap(project)
    move = analysis_run._move
    def fail(source, target, stamp):
        if target == project.project_dir / "videos":
            raise PermissionError("locked")
        move(source, target, stamp)
    with monkeypatch.context() as patch:
        patch.setattr(analysis_run, "_move", fail)
        with pytest.raises(ValueError, match="保留|还原"):
            media.save_sheet(project, updated, preserve_history=True, original=old)
    # The lock also prevented the immediate rollback. Reopening must recover it.
    analysis_run.recover_analysis(project)
    assert snap(project) == before
    media.save_sheet(project, updated, preserve_history=True, original=old)
    assert media.read_sheet(project.project_dir).trial_id == old.trial_id
    assert (project.project_dir / "videos/cam01.mp4").read_bytes() == b"two"
    assert not (project.output_dir / "reports").exists()
    assert not (project.project_dir / "kinematics").exists()
    assert (project.output_dir / "captures/source.mp4").read_bytes() == b"capture"
    assert group.info(project).calibration_changed
    assert folders.projects() == [project.name]
    history, = (d for d in (paths.WORKSPACE_ROOT / ".lab/history" / project.name).iterdir()
                if not d.name.endswith("_interrupted"))
    for path, content in before.items():
        # Captured originals and older import archives already have stable locations.
        if "captures" in path.parts or "_archive" in path.parts:
            assert path.read_bytes() == content
        else:
            assert (history / path.relative_to(tmp_path)).read_bytes() == content


def test_link_survives_physical_move_without_transferring_inputs(project, tmp_path):
    original = analysed(project, tmp_path)
    second = group.derive(project, group.derived_name(project))
    assert second.name == "冬训/运动员 1/纵跳 02"
    assert group.info(second).parent_id == original.trial_id
    assert group.info(second).layout == LAYOUT
    assert not media.read_sheet(second.project_dir).recordings
    assert not second.status().has_calibration_toml and not second.status().has_kinematics
    folders.move(second.name, "冬训/纵跳 02")
    second = workspace.ProjectWorkspace("冬训/纵跳 02")
    sheet = media.read_sheet(second.project_dir)
    with pytest.raises(ValueError, match="重复"):
        media.save_sheet(second, replace(sheet, recordings=original.recordings))
    assert not media.read_sheet(second.project_dir).recordings
    clone = lab_projects.copy_project("冬训/副本", project.project_dir, single=True)
    assert (clone.output_dir / "reports/jump.html").read_bytes() == b"report"
    assert len(folders.projects()) == 3


def test_legacy_unmarked_parent_after_moving_only_child(project):
    source = workspace.ProjectWorkspace("原始拍摄")
    source.create()
    write(source.project_dir / "videos/cam01.mp4", b"original")
    before = snap(source)
    sibling = group.create_member(source)
    folders.move(sibling.name, "冬训/第二次")
    sibling = workspace.ProjectWorkspace("冬训/第二次")
    assert snap(source) == before
    assert group.info(source).group_id == group.info(sibling).group_id != ""
    assert group.list_group(sibling)[0].name == source.name
    folders.move(source.name, "冬训/运动员 1/第一拍")
    original = workspace.ProjectWorkspace("冬训/运动员 1/第一拍")
    assert group.info(original).group_id == group.info(sibling).group_id

@pytest.mark.parametrize("raw", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
def test_add_positions_to_existing_channels_without_retiring_results(project, monkeypatch, raw, reverse):
    trial = project.project_dir
    for i in (1, 2):
        write(trial / f"videos/cam{i:02d}.mp4", f"working {i}".encode())
        if raw:
            write(trial / f"source/videos/cam{i:02d}.mov", f"raw {i}".encode())
    write(trial / "calibration/scene.toml", b"prior calibration")
    write(trial / "kinematics/jump.mot", b"prior motion")
    write(trial / "pose/cam01_json/frame.json", b"prior pose")
    write(project.output_dir / "reports/overview.html", b"prior report")
    write(project.output_dir / "forcepose/cam01/latest.json", b"prior force")
    lab_projects.remember_inputs(project)
    before = snap(project)
    stamps = {p:p.stat().st_mtime_ns for p in before}
    group.save_layout(project, LAYOUT)
    old = media.read_sheet(trial)
    assert all(not r.camera for r in old.recordings)
    draft = replace(old, recordings=tuple(replace(r, camera=3-i if reverse else i)
                                         for i,r in enumerate(old.recordings,1)))
    monkeypatch.setattr(workspace,"normalize_video",lambda *a: pytest.fail("unexpected encoding"))
    assert media.keeps_inputs(trial,old,draft)
    media.save_sheet(project,draft,original=old,preserve_history=True)
    saved = media.read_sheet(trial)
    names = ("侧方","正面") if reverse else ("正面","侧方")
    assert saved.plan == names == group._plan(group.info(project).layout)
    assert media.inspect_sheet(trial,saved,verify=True).complete
    assert media.inspect_sheet(trial,saved).complete
    assert not group.calibration_changed(trial) and not lab_projects.inputs_changed(project)
    assert not (paths.WORKSPACE_ROOT / ".lab/history" / project.name).exists()
    assert before.items() <= snap(project).items()
    assert all(p.stat().st_mtime_ns == t for p,t in stamps.items())
    changed = replace(saved, recordings=tuple(replace(r,camera=3-r.camera) for r in saved.recordings))
    assert not media.keeps_inputs(trial,saved,changed)


def test_same_names_from_different_source_are_not_annotations(project,tmp_path):
    old = analysed(project,tmp_path)
    new = write(tmp_path / "fresh/cam01.mp4",b"unrelated")
    draft = replace(old, recordings=(media.Recording(new,1),old.recordings[1]))
    assert not media.keeps_inputs(project.project_dir,old,draft)
    media.save_sheet(project,draft,original=old,preserve_history=True)
    assert not project.status().has_kinematics and group.info(project).calibration_changed
    assert next((paths.WORKSPACE_ROOT/".lab/history"/project.name).rglob("jump.mot")).read_bytes()==b"motion"


def test_changed_during_confirmation_cannot_silently_retire_analysis(project,tmp_path):
    old = analysed(project,tmp_path)
    swap = replace(old,recordings=tuple(replace(r,camera=3-r.camera) for r in old.recordings))
    before = snap(project)
    with pytest.raises(ValueError,match="重新打开"):
        media.save_sheet(project,swap,original=old,preserve_history=True,allow_archive=False)
    assert snap(project)==before
