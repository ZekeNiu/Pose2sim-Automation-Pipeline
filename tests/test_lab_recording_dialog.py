"""Operate the camera editor on isolated, synthetic recordings."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QPushButton

from pose2sim_pipeline_gui.lab_recording_dialog import RecordingDialog
from pose2sim_pipeline_gui.trial_recordings import Recording, TrialSheet, assess


@pytest.fixture
def editor(tmp_path):
    app = QApplication.instance() or QApplication([])
    dialogs = []

    def show(sheet=TrialSheet(), paths=(), **kw):
        dialog = RecordingDialog(None, tmp_path / ("跨场地试次" * 12), sheet, list(paths), **kw)
        dialogs.append(dialog)
        dialog.setAttribute(Qt.WA_DontShowOnScreen)
        dialog.resize(800, 520)
        dialog.show()
        app.processEvents()
        assert dialog.width() == 800
        return dialog

    yield show
    for dialog in dialogs:
        dialog.close()
        dialog.deleteLater()
    app.processEvents()


def test_plan_without_files_and_inherited_context(editor):
    dlg = editor(TrialSheet(retake_of="第一次", reason="漏拍"))
    assert not dlg.order.isEnabled() and not dlg.remove.isEnabled()
    assert not dlg.same_take.isVisible()
    for invalid in ("侧面，侧面", "正面,,侧面"):
        dlg.plan.setText(invalid)
        assert not dlg.save.isEnabled()
    dlg.plan.setText("正面，侧面、 背面")
    assert "cam03" in dlg.issues.toPlainText()
    dlg.save.click()
    assert dlg.result() == QDialog.Accepted and not dlg.target_name
    assert dlg.result_sheet == TrialSheet(plan=("正面", "侧面", "背面"), retake_of="第一次", reason="漏拍")


@pytest.fixture
def clips(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    side, front = [tmp_path / folder / "DCIM" / "片段.avi" for folder in ("手机甲", "手机乙")]
    for path, value in ((side, 40), (front, 190)):
        path.parent.mkdir(parents=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (80, 60))
        try:
            assert writer.isOpened()
            writer.write(np.full((60, 80, 3), value, dtype=np.uint8))
        finally:
            writer.release()
    return side, front


def test_same_name_from_two_folders_preview_and_fix_assignment(editor, clips, tmp_path, monkeypatch):
    side, front = clips
    dlg = editor(TrialSheet(plan=("正面", "侧面")), [side])
    assert not dlg.preview.image.isNull() and dlg.preview.image.pixelColor(0, 0).red() < 60
    assert dlg.result_sheet.recordings[0].camera == 0
    dlg.same_take.click()
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(front)], ""))
    next(b for b in dlg.findChildren(QPushButton) if b.text() == "添加录像").click()
    assert [dlg.table.item(i, 1).text() for i in range(2)] == [
        str(p.parent.relative_to(tmp_path)) for p in (side, front)
    ]
    assert str(front) in dlg.location.toPlainText() and dlg.preview.image.pixelColor(0, 0).red() > 170
    assert not dlg.same_take.isChecked() and not dlg.save.isEnabled()
    dlg.table.cellWidget(0, 2).setCurrentIndex(2)
    dlg.order.click()
    assert [r.camera for r in dlg.result_sheet.recordings] == [2, 1]
    dlg.same_take.click()
    assert dlg.save.isEnabled()
    QTest.keyClick(dlg.table.cellWidget(0, 2), Qt.Key_Up)
    assert not dlg.same_take.isChecked()
    dlg.same_take.click()
    assert not dlg.save.isEnabled() and "cam01" in dlg.issues.toPlainText()
    dlg.table.cellWidget(0, 2).setCurrentIndex(2)
    dlg.same_take.click()
    dlg.save.click()
    assert dlg.result() == QDialog.Accepted and assess(dlg.result_sheet).complete
    assert [(r.path, r.camera) for r in dlg.result_sheet.recordings] == [(side, 2), (front, 1)]


def test_same_path_conflict_can_be_removed_and_pending_can_be_saved(editor, clips):
    path, _ = clips
    dlg = editor(TrialSheet(plan=("正面", "侧面")), [path, path])
    dlg.order.click()
    dlg.same_take.click()
    assert not dlg.save.isEnabled() and "重复" in dlg.issues.toPlainText()
    dlg.remove.click()
    assert dlg.table.rowCount() == 1
    dlg.table.cellWidget(0, 2).setCurrentIndex(0)
    dlg.same_take.click()
    dlg.save.click()
    assert dlg.result() == QDialog.Accepted
    assert dlg.result_sheet.recordings[0].camera == 0 and not assess(dlg.result_sheet).ready


def test_missing_original_requires_replacement(editor, tmp_path):
    item = Recording(tmp_path / "不在线.mp4", 1)
    dlg = editor(TrialSheet(plan=("正面",), recordings=(item,)))
    dlg.same_take.click()
    assert dlg.preview.image.isNull() and not dlg.save.isEnabled()
    assert "不在线.mp4" in dlg.issues.toPlainText()
    dlg.remove.click()
    assert dlg.save.isEnabled() and "归档" in dlg.issues.toPlainText()


def test_saved_copy_and_archive_decision_are_separate(editor, tmp_path, clips):
    item = Recording(clips[0], 1, str(tmp_path / "相机甲" / "原片.mov"))
    sheet = TrialSheet(recordings=(item,))
    dlg = editor(sheet)
    assert "无法判断" in dlg.summary.text()
    assert item.origin in dlg.location.toPlainText() and str(item.path) in dlg.location.toPlainText()
    dlg.remove.click()
    assert "归档" in dlg.issues.toPlainText() and not dlg.same_take.isVisible()
    dlg.reject()
    assert dlg.result() == QDialog.Rejected and sheet.recordings == (item,)
    dlg = editor(sheet, protected=True)
    dlg.name.clear()
    dlg.same_take.click()
    assert not dlg.save.isEnabled()
    dlg.name.setText("试次修正")
    dlg.save.click()
    assert dlg.result() == QDialog.Accepted and dlg.target_name == "试次修正"
