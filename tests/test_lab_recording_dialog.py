"""Operate the inline camera assignment editor on isolated, synthetic recordings."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QDialog, QFileDialog

from pose2sim_pipeline_gui import lab_video_page, trial_recordings
from pose2sim_pipeline_gui.lab_recording_dialog import RecordingEditor
from pose2sim_pipeline_gui.lab_video_page import VideoPage
from pose2sim_pipeline_gui.trial_recordings import Recording, TrialSheet, assess


@pytest.fixture
def page(tmp_path):
    app = QApplication.instance() or QApplication([])
    page = VideoPage()
    page.setAttribute(Qt.WA_DontShowOnScreen)
    page.resize(800, 520)
    page.show()

    def show(sheet, paths=(), *, protected=False):
        page.set_trial(tmp_path, [], protected=protected)
        page.sheet = sheet
        page.status = assess(sheet)
        page.edit(paths=paths)
        app.processEvents()
        assert page.width() == 800
        assert isinstance(page.editor, RecordingEditor)
        assert not page.findChildren(QDialog)
        assert not page.editor.findChildren(QCheckBox)
        return page

    yield show
    page.close()
    page.deleteLater()
    app.processEvents()


def test_plan_is_inherited_instead_of_reentered(page):
    original = TrialSheet(plan=("正面", "侧面", "背面"), retake_of="第一次", reason="漏拍")
    editor = page(original).editor
    assert not editor.order.isVisible()
    for invalid in (("侧面", "侧面"), ("正面", "", "侧面")):
        assert assess(TrialSheet(plan=invalid)).conflicts
    assert not editor.save.isEnabled() and editor.result_sheet == original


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


def test_same_name_from_two_folders_preview_and_fix_assignment(page, clips, monkeypatch):
    side, front = clips
    video = page(TrialSheet(plan=("正面", "侧面")), [side])
    saved = []
    video.save_requested.connect(lambda *args: saved.append(args))
    editor = video.editor
    assert not video.tiles[0].preview.image.isNull() and video.tiles[0].preview.image.pixelColor(0, 0).red() < 60
    assert editor.result_sheet.recordings[0].camera == 0
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(front)], ""))
    video.import_clips.click()
    QApplication.processEvents()
    assert "手机甲" in video.tiles[0].caption.text()
    assert "手机乙" in video.tiles[1].caption.text()
    assert str(front) in video.tiles[1].caption.toolTip() and video.tiles[1].preview.image.pixelColor(0, 0).red() > 170
    assert editor.save.isEnabled() and editor.save.text() == "确认同次拍摄并暂存"
    video.tiles[0].picker.setCurrentIndex(2)
    editor.order.click()
    assert [r.camera for r in editor.result_sheet.recordings] == [2, 1]
    assert editor.save.isEnabled() and editor.save.text() == "确认同次拍摄并分配"
    QTest.keyClick(video.tiles[0].picker, Qt.Key_Up)
    assert not editor.save.isEnabled() and "正面" in editor.issues.text()
    video.tiles[0].picker.setCurrentIndex(2)
    assert not saved and editor.save.text() == "确认同次拍摄并分配"
    editor.save.click()
    assert not video.editor and assess(saved[0][1]).complete
    assert [(r.path, r.camera) for r in saved[0][1].recordings] == [(side, 2), (front, 1)]


def test_same_path_conflict_can_be_removed_and_pending_can_be_saved(page, clips):
    path, _ = clips
    video = page(TrialSheet(plan=("正面", "侧面")), [path, path])
    saved = []
    video.save_requested.connect(lambda *args: saved.append(args))
    editor = video.editor
    editor.order.click()
    assert not editor.save.isEnabled() and "重复" in editor.issues.text()
    video.remove(0)
    assert len(video.tiles) == 1
    video.tiles[0].picker.setCurrentIndex(0)
    assert editor.save.text() == "暂存录像" and editor.save.isEnabled()
    editor.save.click()
    assert saved[0][1].recordings[0].camera == 0 and not assess(saved[0][1]).ready


def test_missing_original_requires_replacement(page, tmp_path):
    item = Recording(tmp_path / "不在线.mp4", 1)
    video = page(TrialSheet(plan=("正面",), recordings=(item,)))
    editor = video.editor
    assert video.tiles[0].preview.image.isNull() and not editor.save.isEnabled()
    assert "不在线.mp4" in editor.issues.text()
    video.remove(0)
    assert editor.save.isEnabled() and "归档" in editor.issues.text()


def test_multiple_pending_recordings_need_an_explicit_same_take_action(page, clips):
    video = page(TrialSheet(plan=("正面", "侧面")), clips)
    saved = []
    video.save_requested.connect(lambda *args: saved.append(args))
    editor = video.editor
    video.tiles[1].picker.setCurrentIndex(2)
    assert not saved and editor.save.text() == "确认同次拍摄并暂存"
    assert editor.save.isEnabled() and editor.save.x() > editor.cancel.x()
    QTest.mouseClick(editor.save, Qt.LeftButton)
    assert len(saved) == 1 and not video.editor
    assert [item.camera for item in saved[0][1].recordings] == [0, 2]
    assert not assess(saved[0][1]).ready


def test_disconnected_camera_storage_blocks_commit_without_losing_choices(page, clips):
    video = page(TrialSheet(plan=("正面", "侧面")), clips)
    saved = []
    video.save_requested.connect(lambda *args: saved.append(args))
    editor = video.editor
    editor.order.click()
    assert editor.save.isEnabled()
    clips[1].unlink()
    editor.save.click()
    assert not saved and video.editor is editor and not editor.save.isEnabled()
    assert "侧面" in editor.issues.text() and "缺失" in editor.issues.text()
    assert [item.camera for item in editor.items] == [1, 2]


def test_existing_results_protected_without_additional_name_prompt(page, tmp_path, clips, monkeypatch):
    item = Recording(clips[0], 1, str(tmp_path / "相机甲" / "原片.mov"))
    sheet = TrialSheet(recordings=(item,))
    video = page(sheet)
    saved = []
    video.save_requested.connect(lambda *args: saved.append(args))
    assert "无法判断" in video.summary.text()
    assert item.origin in video.tiles[0].caption.toolTip() and str(item.path) in video.tiles[0].caption.toolTip()
    video.remove(0)
    assert "归档" in video.editor.issues.text() and video.editor.save.text() == "移除录像"
    video.editor.cancel.click()
    assert not saved and video.sheet == sheet
    video = page(sheet, protected=True)
    prompts = []
    monkeypatch.setattr(lab_video_page, "confirm", lambda *args: prompts.append(args[2]) or len(prompts) > 1)
    video.add_files([clips[1]], camera=1)
    assert not prompts and "历史" not in video.editor.issues.text()
    video.editor.save.click()
    assert "历史" in prompts[0] and "校准" in prompts[0] and not saved
    assert video.editor.items[0].path == clips[1]
    video.editor.save.click()
    assert saved[0][2] == "" and saved[0][1].recordings[0].path == clips[1]


def test_confirming_original_assignments_keeps_results_without_archive_warning(page, clips, monkeypatch):
    checks, prompts, saved = [], [], []
    monkeypatch.setattr(trial_recordings, "keeps_inputs", lambda *args: checks.append(args) or True)
    monkeypatch.setattr(lab_video_page, "confirm", lambda *args: prompts.append(args) or False)
    sheet = TrialSheet(plan=("正面", "侧面"), recordings=tuple(Recording(path) for path in clips))
    video = page(sheet, protected=True)
    video.save_requested.connect(lambda *args: saved.append(args))
    video.editor.order.click()
    QApplication.processEvents()
    assert not checks and not prompts and not video.editor.issues.isVisible()
    draft = video.editor.result_sheet
    video.editor.save.click()
    assert checks == [(video.path, sheet, draft)]
    assert not prompts and saved == [(sheet, draft, "")]
