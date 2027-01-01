"""Real Qt actions, local media, FFmpeg and reopening the recent project."""
import gc
import shutil
import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMenu, QPushButton
from pose2sim_pipeline_gui import desktop, lab_projects, paths, workspace
from pose2sim_pipeline_gui import lab_project_page, lab_trial_view, lab_video_page, trial_group
from pose2sim_pipeline_gui.trial_recordings import create_retake, inspect_sheet, read_sheet


@pytest.fixture(autouse=True)
def no_unexpected_prompts(monkeypatch):
    prompts = []
    monkeypatch.setattr(QDialog, "exec", lambda dialog: prompts.append(dialog.accessibleName()) or QDialog.Rejected)
    yield
    # Release Python signal closures while the Qt application still owns its widgets.
    gc.collect()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not prompts, f"Unexpected modal dialogs: {prompts}"


def put_calibration(first):
    cal = first.project_dir / "calibration/test.toml"
    cal.write_text("".join(
        f"[cam0{i}]\nsize=[640,480]\nmatrix=[[500,0,320],[0,500,240],[0,0,1]]\n"
        "distortions=[0,0,0,0]\nrotation=[0,0,0]\ntranslation=[0,0,0]\n" for i in (1, 2)
    ))


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg for a real import")
def test_group_recordings_and_previous_retake_survive_desktop_restart(tmp_path, monkeypatch):
    import numpy as np
    cv2 = pytest.importorskip("cv2")
    for module in (paths, lab_projects, workspace, desktop):
        for key, suffix in (
            ("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
            ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards"),
        ):
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / suffix)
    monkeypatch.setattr(desktop.LabWindow, "accelerator", lambda self: None)
    app = QApplication.instance() or QApplication([])
    original = workspace.ProjectWorkspace("纵跳_01")
    original.create()

    def clip(folder, value):
        path = tmp_path / folder / "IMG_0001.avi"
        path.parent.mkdir()
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 120))
        try:
            assert writer.isOpened()
            for i in range(8):
                frame = np.full((120, 160, 3), value, np.uint8)
                cv2.circle(frame, (40 + 6 * i, 60), 15, (10, 120, 220), -1)
                writer.write(frame)
        finally:
            writer.release()
        return path

    front, side = clip("手机甲", 160), clip("手机乙", 40)
    second_front, second_side = clip("补拍甲", 130), clip("补拍乙", 90)
    duplicate = tmp_path / "副本.avi"
    errors = []

    def launch():
        window = desktop.LabWindow()
        window.setAttribute(Qt.WA_DontShowOnScreen)
        window.resize(1060, 705)
        window.show()
        app.processEvents()
        return window

    def close():
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()

    def wait():
        deadline = time.monotonic() + 30
        while window.busy:
            app.processEvents()
            assert time.monotonic() < deadline
            time.sleep(.01)
        app.processEvents()
        assert window.video.editor is None or errors

    def save():
        editor = window.video.editor
        assert ("同次拍摄" in editor.save.text()) == (len(editor.items) > 1)
        assert editor.save.isEnabled()
        editor.save.click()
        wait()

    monkeypatch.setattr(lab_trial_view, "text_input", lambda *args, **kwargs: (kwargs["text"], True))
    monkeypatch.setattr(desktop.LabWindow, "alert", lambda self, text: errors.append(text))
    window = launch()
    try:
        window.choose_name(original.name)
        window.go(desktop.Page.LAYOUT)
        window.placement.continue_button.click()
        assert window.pages.currentIndex() == desktop.Page.VIDEO
        assert not window.trials.isVisible()
        assert not any(b.text() in (
            "核对录像与机位", "新建补拍", "编辑机位", "准备拍摄", "导入已有录像", "采用此布置",
            "新增试次", "再拍一次", "基于此项目新建",
        ) for b in window.findChildren(QPushButton))
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(side)], ""))
        window.video.import_clips.click()
        assert window.video.editor and not window.video.editor.isWindow()
        window.video.tiles[0].picker.setCurrentIndex(2)
        save()
        assert "缺 1 路" in window.video.status.summary
        assert "左前方" in window.video.summary.text()
        assert len(window.video.tiles) == 2 and not window.compute_btn.isEnabled()
        close()
        window = launch()
        assert "手机乙" in window.video.sheet.recordings[0].origin
        assert "缺 1 路" in window.video.status.summary
        window.open_video()
        monkeypatch.setattr(lab_video_page, "confirm", lambda *a: True)
        window.video.add_files([front], camera=1)
        wait()
        assert window.compute_btn.isEnabled() and window.video.status.complete
        before = read_sheet(original.project_dir)
        assert inspect_sheet(original.project_dir, before, verify=True).complete
        assert (original.project_dir / "source/videos/cam01.avi").read_bytes() == front.read_bytes()
        assert (original.project_dir / "source/videos/cam02.avi").read_bytes() == side.read_bytes()
        assert "左前方" in window.force.camera.itemText(0)
        assert window.force.camera.itemData(0) == "cam01.mp4"
        assert "校准" in window.video.next.text()
        window.video.next.click()
        assert window.pages.currentIndex() == desktop.Page.CALIBRATION
        assert not window.to_video.isEnabled()
        put_calibration(original)
        window.reload_project()
        assert window.to_video.isEnabled() and window.to_video.text() == "进入分析"
        window.to_video.click()
        assert window.pages.currentIndex() == desktop.Page.ANALYSIS
        window.go(desktop.Page.PROJECT)

        class DeriveMenu(QMenu):
            def exec(self, *args):
                return next(a for a in self.actions() if a.text() == "基于此项目新建")

        monkeypatch.setattr(lab_project_page, "QMenu", DeriveMenu)
        monkeypatch.setattr(lab_trial_view, "choice", lambda *args: 2)
        app.processEvents()
        window.project_menu(window.list.visualItemRect(window.list.currentItem()).center())
        wait()
        assert window.workspace.name == "纵跳_02"
        assert window.list.count() == 2 and window.trials.count() == 1
        assert trial_group.info(window.workspace).parent_id == before.trial_id
        assert not window.video.sheet.recordings
        window.open_video()
        assert "缺 2 路" in window.video.status.summary
        window.update_note("侧面遮挡")
        name = window.workspace.name
        assert window.video.note == "侧面遮挡"
        shutil.copyfile(second_front, duplicate)
        window.video.add_files([second_front, duplicate])
        window.video.editor.order.click()
        save()
        assert len(errors) == 1 and "重复" in errors[0] and "左前方" in errors[0] and "右前方" in errors[0]
        assert len(window.video.editor.items) == 2
        assert [r.camera for r in window.video.editor.items] == [1, 2]
        window.video.remove(1)
        window.video.add_files([second_side])
        window.video.editor.order.click()
        save()
        assert len(errors) == 1 and window.video.status.complete
        assert read_sheet(original.project_dir) == before
        window.video.reassign(0, 2)
        wait()
        assert window.video.sheet.recordings[0].camera == 2
        close()
        window = launch()
        assert window.workspace.name == name and window.video.note == "侧面遮挡"
        assert window.video.sheet.recordings[0].camera == 2
        source = next(a for a in window.video.history.menu().actions() if "来源项目" in a.text())
        source.trigger()
        assert window.workspace.name == original.name
        assert read_sheet(original.project_dir) == before
        retake = create_retake(original, "旧版补拍", "画面遮挡")
        window.choose_name(retake.name)
        assert "画面遮挡" in window.video.history.menu().actions()[0].text()
        window.video.history.menu().actions()[-1].trigger()
        assert window.workspace.name == original.name
        assert any("补拍" in a.text() for a in window.video.history.menu().actions())

        # A legacy project may only have working videos and final motion data.
        legacy = workspace.ProjectWorkspace("旧试拍")
        legacy.create()
        for num, source in enumerate((side, front), 1):
            shutil.copy2(source, legacy.project_dir / f"videos/cam{num:02d}.avi")
        motion = legacy.project_dir / "kinematics/test.mot"
        motion.parent.mkdir()
        motion.write_text("inDegrees=yes\nendheader\ntime knee_angle_r\n0 5\n0.1 15\n")
        original_files = {p: p.read_bytes() for p in legacy.project_dir.rglob("*") if p.is_file()}
        window.open_project(legacy.name)
        assert window.pages.currentIndex() == desktop.Page.VIDEO
        assert "无法判断" in window.video.status.summary
        assert window.reports.motion.currentIndex() == 0

        assert not any(item.camera for item in window.video.sheet.recordings)
        window.video.edit_clips.click()
        editor = window.video.editor
        assert editor.protected
        assert not editor.save.isEnabled()  # No empty commit may retire legacy inputs.
        assert {p: p.read_bytes() for p in legacy.project_dir.rglob("*") if p.is_file()} == original_files
        window.video.tiles[0].picker.setCurrentIndex(2)
        window.video.tiles[1].picker.setCurrentIndex(1)
        prompts = []
        monkeypatch.setattr(lab_video_page, "confirm", lambda *args: prompts.append(args[2]) or True)
        assert "历史" not in editor.issues.text()
        save()
        assert len(prompts) == 1 and "历史" in prompts[0]
        assert window.workspace.name == legacy.name
        assert (window.trial / "source/videos/cam01.avi").read_bytes() == front.read_bytes()
        archive = tmp_path / ".lab/history" / legacy.name
        preserved = next(archive.glob("*/projects/旧试拍"))
        assert all((preserved / p.relative_to(legacy.project_dir)).read_bytes() == old
                   for p, old in original_files.items())
        assert not motion.exists() and not window.has_results
        opened = []
        monkeypatch.setattr(window, "open_path", opened.append)
        next(a for a in window.video.history.menu().actions() if "历史" in a.text()).trigger()
        assert opened == [archive] and len(errors) == 1
    finally:
        close()


@pytest.fixture
def dashboard(tmp_path, monkeypatch):
    for module in (paths, lab_projects, workspace, desktop):
        for key, suffix in (
            ("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
            ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards"),
        ):
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / suffix)
    monkeypatch.setattr(desktop.LabWindow, "accelerator", lambda self: None)
    app = QApplication.instance() or QApplication([])
    window = desktop.LabWindow()
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.show()
    errors = []
    monkeypatch.setattr(window, "alert", errors.append)
    monkeypatch.setattr(lab_project_page, "text_input", lambda *a, **kw: ("现场测试", True))
    monkeypatch.setattr(lab_trial_view, "text_input", lambda *a, **kw: (kw["text"], True))
    window.create()
    assert window.pages.currentIndex() == desktop.Page.LAYOUT
    yield window
    window.layout_dirty = False
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    assert not errors


def settle(window):
    deadline = time.monotonic() + 12
    while window.busy:
        QApplication.processEvents()
        assert time.monotonic() < deadline
        time.sleep(.01)
    QApplication.processEvents()


def test_consecutive_trials_reuse_once_and_expire_after_change(dashboard, monkeypatch):
    from pose2sim_pipeline_gui import pose_editor
    w = dashboard
    w.placement.continue_button.click()
    first = w.workspace
    put_calibration(first)
    w.reload_project()
    answers = []
    monkeypatch.setattr(lab_trial_view, "choice", lambda *args: answers.append(args[1]) or 1)
    w.open_video()
    for _ in range(2):
        w.derive_project(w.workspace.name)
        settle(w)
        assert trial_group.info(w.workspace).inherited_calibration
    assert len(answers) == 1
    assert w.list.count() == 3 and not w.trials.isVisible()
    changed = w.trial / "calibration/test.toml"
    changed.write_text(changed.read_text().replace("500", "550"))
    w.derive_project(w.workspace.name)
    settle(w)
    assert len(answers) == 2
    w.open_project(first.name)
    w.derive_project(w.workspace.name)
    settle(w)
    assert len(answers) == 3
    monkeypatch.setattr(lab_trial_view, "confirm", lambda *args: True)
    w.changed_setup()
    assert trial_group.info(w.workspace).calibration_changed
    assert "变动" in pose_editor._calibration(w.trial, w.trial, [])[2]
    assert not trial_group.info(first).calibration_changed


def test_report_only_and_switch_to_missing_trial(dashboard, monkeypatch):
    w = dashboard
    w.continue_layout()
    first = w.workspace
    report = first.output_dir / "reports" / "legacy.html"
    report.parent.mkdir()
    report.write_text("old report")
    second = trial_group.create_member(first)
    w.reload_project()
    w.go(desktop.Page.RESULTS)
    assert w.report_pages.currentWidget() is w.saved_only
    opened = []
    monkeypatch.setattr(w, "open_path", opened.append)
    w.saved_report.click()
    assert opened == [report]
    assert w.trials.count() == 1
    assert {w.list.item(i).data(Qt.UserRole) for i in range(w.list.count())} == {first.name, second.name}
    w.open_project(second.name)
    assert w.workspace.name == second.name
    assert w.pages.currentIndex() == desktop.Page.VIDEO
    assert not w.nav[desktop.Page.RESULTS].isEnabled()


def test_import_without_plan_and_reopen(dashboard):
    w = dashboard
    w.nav[desktop.Page.VIDEO].click()
    assert w.pages.currentIndex() == desktop.Page.VIDEO
    assert not w.video.sheet.plan and not w.video.status.complete
    w.reload_project()
    assert not read_sheet(w.trial).plan and not trial_group.info(w.workspace).layout


@pytest.mark.parametrize("views", [(), ("正面", "侧面")])
def test_legacy_first_assignment_keeps_analyzed_channels_and_reports(dashboard, monkeypatch, views):
    import numpy as np
    cv2 = pytest.importorskip("cv2")
    w = dashboard
    legacy = w.workspace
    media = {}
    for index in (1, 2):
        path = legacy.project_dir / f"videos/cam{index:02d}.avi"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (80, 60))
        try:
            assert writer.isOpened()
            writer.write(np.full((60, 80, 3), 70 * index, np.uint8))
        finally:
            writer.release()
        media[path] = path.read_bytes()
    motion = legacy.project_dir / "kinematics/test.mot"
    motion.parent.mkdir()
    motion.write_text("inDegrees=yes\nendheader\ntime knee_angle_r\n0 5\n0.1 15\n")
    report = legacy.output_dir / "reports/old.html"
    report.parent.mkdir()
    report.write_text("old report")
    if views:
        trial_group.save_layout(legacy, {
            "mode": "import", "scope": "static",
            "cameras": [{"name": view, "angle": None, "distance": None} for view in views],
        })
    prompts = []
    monkeypatch.setattr(lab_video_page, "confirm", lambda *args: prompts.append(args[2]) or False)
    w.reload_project()
    w.open_video()
    assert w.video.sheet.plan == views and w.has_results and w.report_available
    w.video.edit_clips.click()
    for row, camera in enumerate((2, 1) if views else (1, 2)):
        w.video.tiles[row].picker.setCurrentIndex(camera)
    assert w.video.editor.save.text() == "确认同次拍摄并分配"
    w.video.editor.save.click()
    settle(w)
    assert not prompts and not w.video.editor
    w.reload_project()
    assert w.has_results and w.report_available and motion.is_file() and report.read_text() == "old report"
    assert all(path.read_bytes() == data for path, data in media.items())
    assert w.video.sheet.plan == views[::-1]
    assert [row.camera for row in w.video.sheet.recordings] == [1, 2]
    for row in w.video.sheet.recordings:
        assert row.path.read_bytes() == media[legacy.project_dir / f"videos/cam{row.camera:02d}.avi"]
    if views:
        assert [tile.heading.text() for tile in w.video.tiles] == list(views[::-1])
        assert [slot["name"] for slot in w.placement.value()["cameras"]] == list(views[::-1])
    assert w.video.status.ready and w.video.status.complete == bool(views)
    assert not (paths.WORKSPACE_ROOT / ".lab/history" / legacy.name).exists()


def test_seven_steps_and_unsaved_assignments_are_protected(dashboard, monkeypatch, tmp_path):
    w = dashboard
    assert [item.text().strip() for item in w.nav] == ["环境", "项目", "机位", "视频", "校准", "分析", "结果"]
    assert w.pages.count() == 7
    w.placement.continue_button.click()
    path = tmp_path / "pending.mp4"
    path.write_bytes(b"pending clip")
    w.video.add_files([path])
    decisions = []
    monkeypatch.setattr(lab_video_page, "confirm", lambda *args: decisions.append(args[1]) or len(decisions) == 3)
    w.go(desktop.Page.PROJECT)
    assert w.pages.currentIndex() == desktop.Page.VIDEO and w.video.editor
    w.devices_btn.click()
    assert w.cameras.currentIndex() == 0 and w.video.editor
    w.go(desktop.Page.CALIBRATION)
    assert w.pages.currentIndex() == desktop.Page.CALIBRATION and not w.video.editor
    assert w.to_video.text() == "添加录像"
    w.to_video.click()
    assert w.pages.currentIndex() == desktop.Page.VIDEO and not w.video.sheet.recordings
    assert len(decisions) == 3


def test_real_folders_same_leaf_and_active_project_move(dashboard, monkeypatch):
    w = dashboard
    w.go(desktop.Page.PROJECT)
    root = w.workspace
    monkeypatch.setattr(lab_project_page, "text_input", lambda *a, **kw: ("冬训 A", True))
    w.create_folder()
    folder = next(w.list.item(i) for i in range(w.list.count()) if w.list.item(i).data(Qt.UserRole + 1))
    w.list.setCurrentItem(folder)
    w.open_project_btn.click()
    assert w.folder == "冬训 A" and w.workspace.name == root.name
    monkeypatch.setattr(lab_project_page, "text_input", lambda *a, **kw: (root.name, True))
    w.create()
    nested = w.workspace
    assert nested.project_dir == root.project_dir.parent / "冬训 A" / root.name
    assert nested.output_dir.is_dir() and nested.project_dir.is_dir()
    w.placement.continue_button.click()
    w.go(desktop.Page.PROJECT)
    monkeypatch.setattr(lab_project_page, "text_input", lambda *a, **kw: ("运动员甲", True))
    w.rename_item(nested.name)
    settle(w)
    assert w.workspace.name == "冬训 A/运动员甲" and root.project_dir.is_dir()
    assert w.workspace.output_dir.is_dir() and not nested.output_dir.exists()
    assert read_sheet(w.trial).plan
    w.move_item(w.workspace.name, "")
    settle(w)
    assert w.workspace.name == "运动员甲" and w.workspace.project_dir.parent == root.project_dir.parent
    assert w.folder == "" and read_sheet(w.trial).plan
    assert not read_sheet(root.project_dir).plan


def test_folder_deletion_preserves_contents_and_project_removal_is_explicit(dashboard, monkeypatch, tmp_path):
    w = dashboard
    w.placement.continue_button.click()
    original = w.workspace
    assert original.project_dir.is_relative_to(tmp_path) and original.output_dir.is_relative_to(tmp_path)
    saved = read_sheet(original.project_dir)
    w.go(desktop.Page.PROJECT)
    monkeypatch.setattr(lab_project_page, "text_input", lambda *a, **kw: ("第一组", True))
    w.create_folder()
    w.move_item(original.name, "第一组")
    settle(w)
    w.browse("")
    monkeypatch.setattr(lab_project_page, "confirm", lambda *args: True)
    w.remove_item("第一组", True)
    settle(w)
    assert w.workspace.name == original.name and read_sheet(w.trial) == saved
    assert not (original.project_dir.parent / "第一组").exists()

    monkeypatch.setattr(lab_project_page, "choice", lambda *args: 1)
    w.remove_item(original.name, False)
    settle(w)
    assert w.list.count() == 0 and not w.workspace
    assert not any(b.isEnabled() for b in w.nav[desktop.Page.LAYOUT:])
    assert read_sheet(original.project_dir) == saved
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(original.project_dir))
    w.import_project()
    assert w.list.count() == 1 and w.workspace.name == original.name and w.video.sheet == saved

    w.go(desktop.Page.PROJECT)
    monkeypatch.setattr(lab_project_page, "choice", lambda *args: 2)
    monkeypatch.setattr(lab_project_page, "confirm", lambda *args: False)
    w.remove_item(original.name, False)
    assert not w.busy and read_sheet(original.project_dir) == saved
    monkeypatch.setattr(lab_project_page, "confirm", lambda *args: True)
    w.remove_item(original.name, False)
    settle(w)
    assert w.list.count() == 0 and not w.workspace
    assert not original.project_dir.exists() and not original.output_dir.exists()


def test_legacy_batch_switches_videos_without_project_management(dashboard):
    w = dashboard
    batch = w.workspace
    (batch.project_dir / "Config.toml").write_text("[project]\n")
    for member in ("跳跃 A", "跳跃 B"):
        directory = batch.project_dir / member
        (directory / "videos").mkdir(parents=True)
        (directory / "Config.toml").write_text("[project]\n")
        (directory / "videos/cam01.mp4").write_bytes(b"unavailable preview")
    w.reload_project()
    w.open_project(batch.name)
    assert w.batch and not w.nav[desktop.Page.LAYOUT].isEnabled()
    assert w.pages.currentIndex() == desktop.Page.VIDEO
    assert w.trials.isVisible() and w.trials.count() == 2
    assert not w.video.acceptDrops() and not w.video.import_clips.isVisible()
    for row in (1, 0):
        w.trials.setCurrentIndex(row)
        assert w.trial == w.video.path == batch.project_dir / w.trials.currentText()
        assert len(w.video.tiles) == 1 and w.video.tiles[0].recording.path.is_relative_to(w.trial)
    w.prev.click()
    assert w.pages.currentIndex() == desktop.Page.PROJECT

def test_explorer_live_move_keeps_open_project_and_unsaved_layout(dashboard, tmp_path):
    window = dashboard
    old = window.workspace
    out = old.output_dir / "reports/test.html"
    out.parent.mkdir(exist_ok=True,parents=True)
    out.write_text("matches")
    window.sync_projects()
    window.setup.mass.setText("76")
    layout = window.placement.value()
    layout["cameras"][0]["distance"] = 4.5
    window.placement.set_layout(layout)
    window.layout_edited()
    new = "训练/移动后"
    dest = tmp_path / "projects" / new
    dest.parent.mkdir()
    old.project_dir.rename(dest)
    limit = time.monotonic() + 8
    while window.current_project != new:
        QApplication.processEvents()
        assert time.monotonic() < limit, window.status.text()
        time.sleep(.05)
    assert window.prefs.value("recent") == new
    assert window.layout_dirty and window.placement.value() == layout
    assert window.setup.mass.text()=="76" and window.setup.settings.project_name==new
    assert (tmp_path/"outputs"/new/"reports/test.html").read_text() == "matches"
    assert not out.exists()
    assert str(dest.parent) in window.project_watcher.directories()
    window.layout_dirty = False
    window.setup.initial = window.setup.read()


def test_explorer_move_between_launches_follows_recent(dashboard, tmp_path):
    first = dashboard
    original = first.workspace
    first.close()
    original.project_dir.rename(tmp_path / "projects/新名")
    second = desktop.LabWindow()
    try:
        assert second.current_project == "新名"
        assert second.prefs.value("recent") == "新名"
        assert second.workspace.name == "新名"
        second.workspace.project_dir.rename(tmp_path / "暂移至外部")
        second.sync_projects()
        assert second.workspace is None and not second.nav[desktop.Page.ANALYSIS].isEnabled()
    finally:
        second.close()
        second.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
