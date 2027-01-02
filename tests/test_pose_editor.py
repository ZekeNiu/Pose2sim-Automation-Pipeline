"""Use generated OpenPose records in a temporary workspace only."""

import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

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


def test_timeline_black_frames_and_undetected_people_are_separate(trial):
    from pose2sim_pipeline_gui.analysis_time import MAP
    from pose2sim_pipeline_gui.trial_recordings import _digest
    path = trial / MAP
    path.parent.mkdir(exist_ok=True)
    document = dict(indices=[[0, -1, 8, 10, 12]], working={"cam01.mp4": _digest(trial / "videos/cam01.mp4")})
    path.write_text(json.dumps(document), encoding="utf-8")
    for n in (1, 3, 4):
        f = trial / f"pose/cam01_json/cam01_{n:06}.json"
        f.write_text(json.dumps({"people": [{"pose_keypoints_2d": [float("nan")] * 78}]}))
    s = ed.Session(trial, trial, mode="raw")
    assert s.source_frame(0, 2) == 8
    assert not s.available(0, 1, 0)
    with pytest.raises(ValueError):
        s.change((0, 1, 0, 0), (40, 50, 1))
    review = s.inspect(0)
    assert review.intervals("未检出人物") == [((0, 3, 0, 0), 4, "未检出人物")]
    assert review.intervals("无原片") == [((0, 1, 0, 0), 1, "无原片")]
    assert all(key[1] not in (1, 3, 4) for key in review.problems)
    s.change((0, 3, 0, 0), (40, 50, 1))
    saved = s.save("检查")
    revised = ed.Session(saved.project_dir, saved.project_dir)
    assert revised.source_frame(0, 3) == 10
    assert revised.points(0, 3, 0)[0].tolist() == [40, 50, 1]
    document["indices"][0][4] = 9
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="对应不完整"):
        ed.Session(trial, trial)


def test_spatial_alerts_need_unique_track_and_do_not_modify_input(tmp_path):
    from pose2sim_pipeline_gui.analysis_quality import length_alerts
    folder = tmp_path / "pose-3d"
    folder.mkdir()
    trc = folder / "sample.trc"
    trc.write_text("test\nDataRate\tUnits\tNumMarkers\n30\tm\t2\nFrame#\tTime\tLElbow\t\t\tLWrist\t\t\n"
                   "\t\tX1\tY1\tZ1\tX2\tY2\tZ2\n" +
                   "".join(f"{i}\t{i / 30}\t1\t1\t1\t{1.6 if i == 4 else 1.3}\t1\t1\n" for i in range(11)))
    assert list(length_alerts(tmp_path)) == [(4, "LWrist")]
    shutil.copy(trc, folder / "other.trc")
    assert not list(length_alerts(tmp_path))


def test_partial_nonfinite_keypoint_is_not_a_missing_person(trial):
    source = trial / "pose/cam01_json/cam01_000000.json"
    source.write_text(json.dumps({"people":[{"pose_keypoints_2d":[float("nan"), 1, .9]}]}))
    with pytest.raises(ValueError, match="无效"):
        ed.Session(trial, trial)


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


@pytest.fixture
def editor(trial, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent, Qt
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication
    from pose2sim_pipeline_gui.pose_editor_ui import Editor

    app = QApplication.instance() or QApplication([])
    frame = QImage(100, 100, QImage.Format_RGB32)
    frame.fill(Qt.black)
    monkeypatch.setattr(Editor, "_frame", lambda *args: frame)
    session = ed.Session(trial, trial)
    session.records[0][0][0][1] = (36, 70, 0.76)
    dialog = Editor(None, session, session.inspect(0))
    dialog.setAttribute(Qt.WA_DontShowOnScreen)
    dialog.show()
    app.processEvents()
    yield dialog
    dialog.release()
    dialog.hide()
    dialog.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_selection_preserves_image_confidence_and_history(editor):
    from PySide6.QtCore import Qt, QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    v = editor.view
    editor.kp.setCurrentIndex(1)
    assert v.active == 1
    before = v.grab().toImage()
    # The neighbouring point is also within the hit radius.
    pos = v.screen(36, 70).toPoint() + QPoint(3, 0)
    end = pos + QPoint(max(0, QApplication.startDragDistance() - 1), 0)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, pos)
    assert v.grab().toImage() == before
    QTest.mouseMove(v, end)
    assert v.grab().toImage() == before
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, end)
    for modifier in (Qt.NoModifier, Qt.AltModifier):
        QTest.mouseClick(v, Qt.LeftButton, modifier, v.screen(70, 40).toPoint())
    assert v.grab().toImage() == before
    assert np.allclose(v.points[1], (36, 70, 0.76))
    assert not editor.session.history and not editor.session.edits
    point2 = v.screen(35, 70).toPoint()
    QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, point2)
    assert editor.kp.currentIndex() == 2
    editor.kp.setCurrentIndex(3)
    QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, point2)
    assert editor.kp.currentIndex() == 3  # Exact tie favours the named point.
    assert not editor.session.history


def test_drag_respects_zoom_and_grab_offset_committing_once(editor):
    from PySide6.QtCore import Qt, QPoint
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    v = editor.view
    v.zoom = 1.5
    _, scale = v.bounds()
    pos = v.screen(36, 70).toPoint() + QPoint(4, -1)
    delta = QPoint(max(QApplication.startDragDistance(), 15), -3)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, pos)
    assert v.active == 1 and v.preview is None
    QTest.mouseMove(v, pos + delta)
    assert v.preview == v.screen(36, 70) + delta
    assert not editor.session.history
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, pos + delta)
    expected = (36 + delta.x() / scale, 70 + delta.y() / scale, 1)
    assert np.allclose(v.points[1], expected)
    assert len(editor.session.history) == 1
    editor.undo_btn.click()
    assert np.allclose(v.points[1], (36, 70, 0.76))
    assert not editor.session.edits
    editor.redo_btn.click()
    assert np.allclose(v.points[1], expected)


def test_cancel_drag_and_one_shot_placement(editor):
    from PySide6.QtCore import Qt, QPoint
    from PySide6.QtTest import QTest

    v = editor.view
    pos = v.screen(36, 70).toPoint()
    dest = v.screen(70, 40).toPoint()
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, pos)
    QTest.mouseMove(v, dest)
    QTest.keyClick(editor, Qt.Key_Escape)
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, dest)
    assert not editor.session.history and editor.isVisible()
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, pos)
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, QPoint(-3, -7))
    assert not editor.session.history
    editor.place_btn.click()
    assert v.placing
    QTest.keyClick(editor, Qt.Key_Escape)
    assert not v.placing and not editor.place_btn.isChecked() and editor.isVisible()
    editor.place_btn.click()
    editor.kp.setCurrentIndex(2)
    assert not v.placing
    editor.erase.click()
    assert editor.place_btn.text() == "补点"
    editor.place_btn.click()
    QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, pos)
    assert v.active == 2 and v.points[2, 2] == 1  # Near another joint.
    assert not v.placing and editor.place_btn.text() == "重定位"
    QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, dest)
    assert len(editor.session.history) == 2
    editor.place_btn.click()
    QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, dest)
    target = v.pixel(dest)
    assert np.allclose(v.points[2], (target.x(), target.y(), 1))
    assert len(editor.session.history) == 3
    editor.place_btn.click()
    editor.step(1)
    assert not v.placing and not editor.place_btn.isEnabled()


def test_editor_contextual_save_and_restore_buttons(editor, monkeypatch):
    from pose2sim_pipeline_gui import pose_editor_ui as ui

    assert editor.update_btn.isHidden() and editor.restore_btn.isHidden()
    trial = editor.session.trial
    session = ed.Session(trial, trial)
    session.change((0, 0, 0, 3), (22, 25, 1))
    folder = session.save("校对甲").project_dir
    monkeypatch.setattr(ui, "confirm", lambda *args: True)
    monkeypatch.setattr(ui.Editor, "background", lambda self, work, done, caption: done(work(print)))
    for restoring in (False, True):
        revision = ed.Session(folder, folder)
        dialog = ui.Editor(editor, revision, revision.inspect(0))
        dialog.kp.setCurrentIndex(3)
        assert "人工标注" in dialog.coords.text()
        assert not dialog.update_btn.isHidden() and not dialog.update_btn.isEnabled()
        assert not dialog.save_btn.isHidden()
        if restoring:
            assert not dialog.restore_btn.isHidden() and dialog.restore_btn.isEnabled()
            dialog.restore_btn.click()
        else:
            assert dialog.restore_btn.isHidden()
            dialog.place(3, 38, 40)
            assert dialog.update_btn.isEnabled() and dialog.save_btn.isEnabled()
            dialog.update_btn.click()
        assert dialog.revision.project_dir == folder
        dialog.release()
        expected = (22, 25, 1) if restoring else (38, 40, 1)
        assert ed.Session(folder, folder).original_point((0, 0, 0, 3)) == expected


@pytest.fixture
def two_cameras(trial, monkeypatch):
    shutil.copy2(trial / "videos/cam01.mp4", trial / "videos/cam02.mp4")
    for layer in (ed.RAW, ed.SYNC, ed.ALIGNED):
        shutil.copytree(trial / layer / "cam01_json", trial / layer / "cam02_json")
    calibration = "calibration/camera.toml"
    (trial / calibration).write_text("[metadata]")
    monkeypatch.setattr(ed, "_calibration", lambda project, trial, clips: (trial / calibration, None, ""))
    return trial


@pytest.mark.parametrize("mode", ["best", "raw"])
def test_regular_run_uses_saved_revision_and_archives_only_outputs(two_cameras, mode, monkeypatch):
    from pose2sim_pipeline_gui import desktop

    s = ed.Session(two_cameras, two_cameras, mode=mode)
    s.change((0, 1, 0, 3), (15, 28, 1))
    w = s.save("校对甲")
    folder = w.project_dir
    path = folder / s.layer / "cam01_json/cam01_000001.json"
    edited = path.read_bytes()
    log = json.loads((folder / ed.LOG).read_text(encoding="utf-8"))
    assert log["changes"][0]["before_xyc"] == ([90, 50, 0.7] if mode == "raw" else [35, 70, 0.9])
    (folder / "kinematics").mkdir()
    old = folder / "kinematics/old.mot"
    old.write_bytes(b"old")
    if mode == "raw":
        (folder / ed.SYNC).mkdir()
        (folder / ed.ALIGNED).mkdir()
    assert lab_projects.inputs_changed(w)
    runs = []

    class Runner:
        cancelled = False

        def cancel(self):
            pass

        def write_reports(self, root):
            out = self.workspace_root / "outputs" / root.name / "reports"
            out.mkdir(parents=True)
            for suffix in ("html", "xlsx"):
                (out / f"{root.name}_关节活动度.{suffix}").write_bytes(b"new")

        def run_steps(self, root, steps, skip, log):
            assert root == self.workspace_root / "projects" / folder.name and root != folder
            assert old.read_bytes() == b"old" and not (root / "kinematics").exists()
            assert path.read_bytes() == edited
            assert (root / path.relative_to(folder)).read_bytes() == edited
            assert "poseEstimation" not in steps
            assert steps[0] == ("triangulation" if mode == "best" else "synchronization")
            assert all((root / name).exists() == (mode == "best") for name in (ed.SYNC, ed.ALIGNED))
            (root / "kinematics").mkdir()
            (root / "kinematics/old.mot").write_bytes(b"new")
            self.write_reports(root)
            runs.append("compute")
            return RunResult(0, [])

        def generate_reports(self, root, log):
            assert root != folder
            self.write_reports(root)
            runs.append("report")
            return RunResult(0, [])

    monkeypatch.setattr(desktop, "confirm", lambda *a: True)
    monkeypatch.setattr(desktop, "PipelineRunner", Runner)
    unchecked = SimpleNamespace(isChecked=lambda: False)
    host = SimpleNamespace(
        need=lambda: w,
        setup=SimpleNamespace(skip=unchecked),
        full_run=unchecked,
        console=SimpleNamespace(show=lambda: None),
        run_task=lambda work, done, cancel: work(print),
    )
    desktop.LabWindow.analyze(host, existing=True)
    assert next((paths.WORKSPACE_ROOT / ".lab/history").rglob("old.mot")).read_bytes() == b"old"
    assert old.read_bytes() == b"new"
    desktop.LabWindow.analyze(host, existing=True)
    assert runs == ["compute", "report"]
    data = json.loads(edited)
    data["people"][0]["pose_keypoints_2d"][9] = 48.0
    path.write_text(json.dumps(data))
    assert lab_projects.inputs_changed(w)
    with pytest.raises(ValueError):
        desktop.LabWindow.analyze(host, existing=True)
    assert runs == ["compute", "report"] and old.read_bytes() == b"new"


def test_resaving_creates_distinct_version_without_stale_results(trial):
    first = ed.Session(trial, trial)
    first.change((0, 1, 0, 3), (12, 14, 1))
    a = first.save("校对甲").project_dir
    (a / "kinematics").mkdir()
    (a / "kinematics/old.mot").write_text("old")
    previous = {p: p.read_bytes() for p in a.rglob("*") if p.is_file()}
    second = ed.Session(a, a)
    second.change((0, 1, 0, 3), (18, 15, 1))
    b = second.save("校对乙").project_dir
    info = json.loads((b / ed.LOG).read_text(encoding="utf-8"))
    assert info["trial"] == "projects/校对甲" and info["changes"][0]["before_xyc"] == [12, 14, 1]
    assert not (b / "kinematics").exists() and not (b / "source/motionlab_inputs.json").exists()
    assert all(p.read_bytes() == value for p, value in previous.items())


@pytest.mark.parametrize("mode", ["best", "raw"])
def test_update_and_restore_in_place_without_video_copy(trial, mode, monkeypatch):
    original = ed.Session(trial, trial, mode=mode)
    original.change((0, 1, 0, 3), (12, 14, 1))
    with pytest.raises(ValueError):
        original.update_revision()
    source = {p: p.read_bytes() for p in trial.rglob("*") if p.is_file()}
    w = original.save("校对甲")
    folder = w.project_dir
    current = ed.Session(folder, folder)
    assert current.can_update and current.layer == original.layer
    if mode == "best":
        assert not ed.Session(folder, folder, mode="raw").can_update
    before = {p: p.read_bytes() for p in current.hashes}
    clip = folder / "videos/cam01.mp4"
    video = clip.stat()
    mot = folder / "kinematics/old.mot"
    mot.parent.mkdir()
    mot.write_bytes(b"old")
    report = w.output_dir / "reports/old.html"
    report.parent.mkdir(parents=True)
    report.write_bytes(b"old")
    monkeypatch.setattr(ed, "_copy_videos", lambda *a: pytest.fail("unexpected video copy"))
    current.change((0, 2, 0, 3), (30, 31, 1))
    current.update_revision()
    assert not mot.exists() and not report.exists() and lab_projects.inputs_changed(w)
    assert {p.name for p in (paths.WORKSPACE_ROOT / ".lab/history").rglob("old.*")} == {"old.mot", "old.html"}
    after = ed.Session(folder, folder)
    assert after.can_update and len(after.revision_info["changes"]) == 2
    assert after.original_point((0, 2, 0, 3)) == (30, 31, 1)
    snapshot = ed._snapshot(folder, after.revision_info["previous"])
    assert len(snapshot) == (4 if mode == "best" else 2)
    assert all("videos/" not in name for name in snapshot)
    after.update_revision(restore=True)
    restored = ed.Session(folder, folder)
    assert len(restored.revision_info["changes"]) == 1
    assert all(p.read_bytes() == value for p, value in before.items())
    assert all(p.read_bytes() == value for p, value in source.items())
    assert (clip.stat().st_ino, clip.stat().st_mtime_ns) == (video.st_ino, video.st_mtime_ns)
    restored.update_revision(restore=True)
    assert ed.Session(folder, folder).original_point((0, 2, 0, 3)) == (30, 31, 1)


def test_in_place_rejects_concurrent_writer_and_modified_media(trial):
    folder = ed.Session(trial, trial).save("校对甲").project_dir
    first = ed.Session(folder, folder)
    stale = ed.Session(folder, folder)
    first.change((0, 1, 0, 3), (44, 46, 1))
    stale.change((0, 2, 0, 3), (33, 34, 1))
    with ed._revision_lock(folder), pytest.raises(ValueError, match="正在保存"):
        first.update_revision()
    first.update_revision()
    with pytest.raises(ValueError, match="其他窗口"):
        stale.update_revision()
    current = ed.Session(folder, folder)
    assert current.original_point((0, 1, 0, 3)) == (44, 46, 1)
    assert current.original_point((0, 2, 0, 3)) == (35, 70, 0.9)
    clip = current.clips[0].video
    old_time = clip.stat().st_mtime_ns
    clip.write_bytes(b"x" * clip.stat().st_size)
    os.utime(clip, ns=(old_time, old_time))
    with pytest.raises(ValueError, match="录像已改变"):
        current.update_revision(restore=True)


@pytest.mark.parametrize("crash", [False, True])
def test_interruption_rolls_back_frame_files_and_log(trial, monkeypatch, crash):
    folder = ed.Session(trial, trial).save("校对").project_dir
    current = ed.Session(folder, folder)
    current.change((0, 1, 0, 3), (14, 15, 1))
    before = {p: p.read_bytes() for p in folder.rglob("*.json")}
    replace = ed._replace_files

    def interrupt(directory, files):
        monkeypatch.setattr(ed, "_replace_files", replace)
        first = next(key for key in files if key != ed.LOG)
        replace(directory, {first: files[first]})
        if crash:
            raise KeyboardInterrupt()
        raise OSError("test error")

    monkeypatch.setattr(ed, "_replace_files", interrupt)
    with pytest.raises(KeyboardInterrupt if crash else OSError):
        current.update_revision()
    assert (folder / ed.PENDING).exists() == crash
    assert ed.Session(folder, folder).can_update
    assert not (folder / ed.PENDING).exists()
    assert all(p.read_bytes() == value for p, value in before.items())


def test_bad_snapshot_does_not_replace_current_revision(trial):
    folder = ed.Session(trial, trial).save("校对").project_dir
    current = ed.Session(folder, folder)
    current.change((0, 1, 0, 3), (15, 17, 1))
    current.update_revision()
    latest = ed.Session(folder, folder)
    next((folder / ed.VERSIONS).glob("*.zip")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="校验失败"):
        latest.update_revision(restore=True)
    assert ed.Session(folder, folder).original_point((0, 1, 0, 3)) == (15, 17, 1)


def test_restore_preserves_unrelated_external_edit_in_same_frame(trial):
    folder = ed.Session(trial, trial, mode="raw").save("校对").project_dir
    session = ed.Session(folder, folder)
    session.change((0, 1, 0, 3), (10, 18, 1))
    session.update_revision()
    path = folder / "pose/cam01_json/cam01_000001.json"
    data = json.loads(path.read_bytes())
    data["people"][0]["pose_keypoints_2d"][0] = 54
    path.write_text(json.dumps(data))
    current = ed.Session(folder, folder)
    assert current.can_update
    with pytest.raises(ValueError, match="待恢复帧"):
        current.update_revision(restore=True)
    assert json.loads(path.read_bytes()) == data


@pytest.mark.parametrize("crash", [False, True])
def test_interrupted_save_reports_archived_result_location(trial, monkeypatch, crash):
    folder = ed.Session(trial, trial).save("校对").project_dir
    session = ed.Session(folder, folder)
    session.change((0, 1, 0, 3), (10, 18, 1))
    (folder / "kinematics").mkdir()
    (folder / "kinematics/old.mot").write_bytes(b"old")
    before = (folder / ed.LOG).read_bytes()
    original = ed._replace_files

    def fail(root, files):
        monkeypatch.setattr(ed, "_replace_files", original)
        state = json.loads((root / ed.PENDING).read_bytes())
        assert next(Path(state["history"]).rglob("old.mot")).read_bytes() == b"old"
        if crash:
            raise KeyboardInterrupt()
        raise OSError("blocked")

    monkeypatch.setattr(ed, "_replace_files", fail)
    with pytest.raises(KeyboardInterrupt if crash else ValueError) as error:
        session.update_revision()
    recovered = ed.Session(folder, folder)
    message = recovered.recovery_note if crash else str(error.value)
    assert str(next((paths.WORKSPACE_ROOT / ".lab/history/校对").iterdir())) in message
    assert (folder / ed.LOG).read_bytes() == before


@pytest.mark.parametrize("change", ["Config.toml", "calibration/camera.toml", "pose/cam01_json/cam01_000001.json"])
def test_changed_during_analysis_is_not_recorded_as_current(two_cameras, change):
    w = ed.Session(two_cameras, two_cameras, mode="raw").save("校对")

    class Runner:
        cancelled = False

        def run_steps(self, root, steps, skip, log):
            (root / "kinematics").mkdir()
            (root / "kinematics/stale.mot").write_text("stale")
            (root / change).write_text("changed")
            return RunResult(0, [])

    with pytest.raises(ValueError, match="分析期间输入已改变"):
        ed.resume_revision(w, Runner())
    assert not (w.project_dir / "source/motionlab_inputs.json").exists()
    assert not (w.project_dir / "kinematics/stale.mot").exists()
    assert next((paths.WORKSPACE_ROOT / ".lab/history").rglob("stale.mot")).read_text() == "stale"


def test_new_derived_layers_do_not_invalidate_raw_run(two_cameras):
    w = ed.Session(two_cameras, two_cameras, mode="raw").save("校对")

    class Runner:
        cancelled = False

        def run_steps(self, root, steps, skip, log):
            for name in (ed.SYNC, ed.ALIGNED):
                shutil.copytree(root / ed.RAW, root / name)
            return RunResult(0, [])

    ed.resume_revision(w, Runner())
    assert not lab_projects.inputs_changed(w)
    assert ed.Session(w.project_dir, w.project_dir).layer == ed.RAW
