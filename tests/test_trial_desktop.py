"""Real Qt actions, local media, FFmpeg and reopening the recent project."""
import shutil
import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QPushButton
from pose2sim_pipeline_gui import desktop, lab_projects, paths, workspace
from pose2sim_pipeline_gui.lab_recording_dialog import RecordingDialog
from pose2sim_pipeline_gui.trial_recordings import create_retake, inspect_sheet, read_sheet
from pose2sim_pipeline_gui import lab_video_page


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
    dialogs = []

    def execute(dialog):
        dialog.setAttribute(Qt.WA_DontShowOnScreen)
        dialog.show()
        app.processEvents()
        assert isinstance(dialog, RecordingDialog)
        dialogs.pop(0)(dialog)
        return dialog.result()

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
        assert not dialogs

    def save(dialog):
        dialog.same_take.click()
        dialog.save.click()

    def partial(dialog):
        dialog.table.cellWidget(0, 2).setCurrentIndex(2)
        save(dialog)

    def assign_remaining(dialog):
        dialog.order.click()
        save(dialog)

    def correct(dialog):
        assert errors and "重复" in errors[0] and "左前方" in errors[0] and "右前方" in errors[0]
        assert len(dialog.items) == 2
        dialog.table.setCurrentCell(1, 0)
        dialog.remove.click()
        dialog._add([second_side])
        assign_remaining(dialog)

    monkeypatch.setattr(QDialog, "exec", execute)
    monkeypatch.setattr(desktop.LabWindow, "alert", lambda self, text: errors.append(text))
    window = launch()
    try:
        window.choose_name(original.name)
        window.go(desktop.Page.LAYOUT)
        window.placement.continue_button.click()
        assert window.pages.currentIndex() == desktop.Page.CALIBRATION
        window.to_video.click()
        assert window.pages.currentIndex() == desktop.Page.VIDEO
        assert window.video.rail.count() == 1
        assert not any(b.text() in ("核对录像与机位", "新建补拍") for b in window.findChildren(QPushButton))
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(side)], ""))
        dialogs.append(partial)
        window.video.browse()
        wait()
        assert "缺 1 路" in window.video.status.summary
        assert "左前方" in window.video.rail.currentItem().text()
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
        window.video.new_trial.click()
        wait()
        assert window.video.rail.count() == 2 and window.list.count() == 1
        assert "缺 2 路" in window.video.status.summary
        window.update_note("侧面遮挡")
        name = window.workspace.name
        assert window.video.note == "侧面遮挡"
        shutil.copyfile(second_front, duplicate)
        dialogs.extend((assign_remaining, correct))
        window.video.add_files([second_front, duplicate])
        wait()
        assert len(errors) == 1 and window.video.status.complete
        assert read_sheet(original.project_dir) == before
        window.video.reassign(0, 2)
        wait()
        assert window.video.sheet.recordings[0].camera == 2
        close()
        window = launch()
        assert window.workspace.name == name and window.video.note == "侧面遮挡"
        assert window.video.sheet.recordings[0].camera == 2
        window.video.rail.setCurrentRow(0)
        assert window.workspace.name == original.name
        assert read_sheet(original.project_dir) == before
        retake = create_retake(original, "旧版补拍", "画面遮挡")
        window.choose_name(retake.name)
        assert "画面遮挡" in window.video.history.menu().actions()[0].text()
        window.video.history.menu().actions()[-1].trigger()
        assert window.workspace.name == original.name
        assert "补拍" in window.video.history.menu().actions()[0].text()

        # A legacy project may only have working videos and final motion data.
        legacy = workspace.ProjectWorkspace("旧试拍")
        legacy.create()
        for num, source in enumerate((side, front), 1):
            shutil.copy2(source, legacy.project_dir / f"videos/cam{num:02d}.avi")
        motion = legacy.project_dir / "kinematics/test.mot"
        motion.parent.mkdir()
        motion.write_text("inDegrees=yes\nendheader\ntime knee_angle_r\n0 5\n0.1 15\n")
        original_files = {p: p.read_bytes() for p in legacy.project_dir.rglob("*") if p.is_file()}
        window.choose_name(legacy.name)
        assert "无法判断" in window.video.status.summary
        assert window.reports.motion.currentIndex() == 0

        def fix_legacy(dialog):
            assert dialog.protected
            dialog.table.cellWidget(0, 2).setCurrentIndex(2)
            dialog.table.cellWidget(1, 2).setCurrentIndex(1)
            save(dialog)

        dialogs.append(fix_legacy)
        window.video.edit()
        wait()
        assert window.workspace.name.startswith("旧试拍_修正")
        assert "修正自" in window.video.history.menu().actions()[0].text()
        assert (window.trial / "source/videos/cam01.avi").read_bytes() == front.read_bytes()
        assert {p: p.read_bytes() for p in legacy.project_dir.rglob("*") if p.is_file()} == original_files
        window.video.history.menu().actions()[-1].trigger()
        assert window.workspace.name == legacy.name and window.reports.motion.currentIndex() == 0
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
    monkeypatch.setattr(desktop.QInputDialog, "getText", lambda *a: ("现场测试", True))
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
    from pose2sim_pipeline_gui import lab_trial_view, trial_group, pose_editor
    w = dashboard
    w.placement.continue_button.click()
    first = w.workspace
    cal = first.project_dir / "calibration/test.toml"
    cal.write_text("".join(
        f"[cam0{i}]\nsize=[640,480]\nmatrix=[[500,0,320],[0,500,240],[0,0,1]]\n"
        "distortions=[0,0,0,0]\nrotation=[0,0,0]\ntranslation=[0,0,0]\n" for i in (1, 2)
    ))
    w.reload_project()
    answers = []
    monkeypatch.setattr(lab_trial_view, "choice", lambda *args: answers.append(args[1]) or 1)
    w.open_video()
    for _ in range(2):
        w.video.new_trial.click()
        settle(w)
        assert trial_group.info(w.workspace).inherited_calibration
    assert len(answers) == 1
    assert w.video.rail.count() == 3
    changed = w.trial / "calibration/test.toml"
    changed.write_text(changed.read_text().replace("500", "550"))
    w.video.new_trial.click()
    settle(w)
    assert len(answers) == 2
    w.open_project(first.name)
    w.create_trial()
    settle(w)
    assert len(answers) == 3
    w.changed_setup()
    assert trial_group.info(w.workspace).calibration_changed
    assert "变动" in pose_editor._calibration(w.trial, w.trial, [])[2]
    assert not trial_group.info(first).calibration_changed


def test_report_only_and_switch_to_missing_trial(dashboard, monkeypatch):
    from pose2sim_pipeline_gui import trial_group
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
    w.trials.setCurrentIndex(1)
    assert w.workspace.name == second.name
    assert w.pages.currentIndex() == desktop.Page.VIDEO
    assert not w.nav[desktop.Page.RESULTS].isEnabled()


def test_import_without_plan_and_reopen(dashboard):
    w = dashboard
    w.placement.modes[1].click()
    w.placement.continue_button.click()
    assert w.pages.currentIndex() == desktop.Page.VIDEO
    assert not w.video.sheet.plan and not w.video.status.complete
    w.reload_project()
    assert w.placement.value()["mode"] == "import"
    assert not w.placement.value()["cameras"]
