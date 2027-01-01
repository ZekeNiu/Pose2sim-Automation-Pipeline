"""Real Qt actions, local media, FFmpeg and reopening the recent project."""
import shutil
import time

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QLineEdit, QPushButton
from pose2sim_pipeline_gui import desktop, lab_projects, paths, workspace
from pose2sim_pipeline_gui.lab_recording_dialog import RecordingDialog
from pose2sim_pipeline_gui.trial_recordings import inspect_sheet, read_sheet


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg for a real import")
def test_recording_review_and_retake_survive_desktop_restart(tmp_path, monkeypatch):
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
        if isinstance(dialog, RecordingDialog):
            dialogs.pop(0)(dialog)
        else:
            assert dialog.windowTitle() == "新建补拍"
            title, reason = dialog.findChildren(QLineEdit)
            title.setText("纵跳_02")
            save = next(b for b in dialog.findChildren(QPushButton) if b.text() == "新建补拍")
            assert not save.isEnabled()
            reason.setText("第一跳侧面遮挡")
            save.click()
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
        dialog.plan.setText("正面，侧面")
        dialog.table.cellWidget(0, 2).setCurrentIndex(2)
        save(dialog)

    def assign_remaining(dialog):
        dialog.order.click()
        save(dialog)

    def correct(dialog):
        assert errors and "重复" in errors[0] and "cam01" in errors[0] and "cam02" in errors[0]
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
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(side)], ""))
        dialogs.append(partial)
        window.add_recordings.click()
        wait()
        assert "缺 1 路" in window.recording_status.text() and "cam01" in window.files.toPlainText()
        assert window.open_video.isEnabled() and not window.review_video.isEnabled()
        assert window.video_thumbs[0].name == "cam02 · 侧面"
        assert not window.compute_btn.isEnabled()
        close()
        window = launch()
        assert "手机乙" in window.files.toPlainText() and "缺 1 路" in window.list.currentItem().text()
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(front)], ""))
        dialogs.append(assign_remaining)
        window.add_recordings.click()
        wait()
        assert window.compute_btn.isEnabled() and "已收齐 2/2" in window.summary.text()
        before = read_sheet(original.project_dir)
        assert inspect_sheet(original.project_dir, before, verify=True).complete
        assert (original.project_dir / "source/videos/cam01.avi").read_bytes() == front.read_bytes()
        assert (original.project_dir / "source/videos/cam02.avi").read_bytes() == side.read_bytes()
        window.video_retake.click()
        wait()
        assert window.workspace.name == "纵跳_02" and "缺 2 路" in window.recording_status.text()
        assert "侧面遮挡" in window.files.toPlainText()
        shutil.copyfile(second_front, duplicate)
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(second_front), str(duplicate)], ""))
        dialogs.extend((assign_remaining, correct))
        window.add_recordings.click()
        wait()
        assert len(errors) == 1 and "已收齐" in window.recording_status.text()
        assert read_sheet(original.project_dir) == before
        close()
        window = launch()
        assert window.workspace.name == "纵跳_02" and "侧面遮挡" in window.summary.text()
        assert "已收齐" in window.list.currentItem().text()
        window.related.menu().actions()[0].trigger()
        assert window.workspace.name == original.name and "补拍" in window.related.menu().actions()[0].text()
        assert read_sheet(original.project_dir) == before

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
        assert "无法判断" in window.recording_status.text()
        assert window.reports.motion.currentIndex() == 0

        def fix_legacy(dialog):
            assert dialog.protected
            dialog.plan.setText("正面，侧面")
            dialog.table.cellWidget(0, 2).setCurrentIndex(2)
            dialog.table.cellWidget(1, 2).setCurrentIndex(1)
            save(dialog)

        dialogs.append(fix_legacy)
        window.project_review.click()
        wait()
        assert window.workspace.name == "旧试拍_修正"
        assert "修正自" in window.files.toPlainText()
        assert (window.trial / "source/videos/cam01.avi").read_bytes() == front.read_bytes()
        assert {p: p.read_bytes() for p in legacy.project_dir.rglob("*") if p.is_file()} == original_files
        window.related.menu().actions()[0].trigger()
        assert window.workspace.name == legacy.name and window.reports.motion.currentIndex() == 0
    finally:
        close()
