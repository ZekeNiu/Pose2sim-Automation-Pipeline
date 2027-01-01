"""Screen-level tests with generated, device-local files and independently saved takes."""
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QCoreApplication, QEvent, QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QInputDialog

from pose2sim_pipeline_gui import lab_projects, lab_video_page, paths, trial_group, workspace
from pose2sim_pipeline_gui.lab_video_page import VideoPage
from pose2sim_pipeline_gui.trial_recordings import (
    RECORD, Recording, TrialSheet, create_retake, read_sheet, save_sheet,
)

PLAN = ("左前方 45°", "右前方 45°")


@pytest.fixture
def page(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    for module in (paths, lab_projects, workspace):
        for key, suffix in (
            ("WORKSPACE_ROOT", ""), ("PROJECTS_DIR", "projects"),
            ("OUTPUTS_DIR", "outputs"), ("GENERATED_CHECKERBOARD_DIR", "boards"),
        ):
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / suffix)
    monkeypatch.setattr(workspace, "normalize_video", lambda src, dst: dst.write_bytes(src.read_bytes()))
    widget = VideoPage()
    widget.setAttribute(Qt.WA_DontShowOnScreen)
    widget.resize(784, 450)
    widget.show()
    yield widget
    widget.close()
    widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


@pytest.fixture
def clips(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    files = []
    for name, value in (("手机甲", 200), ("手机乙", 40)):
        clip = tmp_path / name / "DCIM/IMG_0204.avi"
        clip.parent.mkdir(parents=True)
        writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 25, (80, 60))
        try:
            assert writer.isOpened()
            writer.write(np.full((60, 80, 3), value, dtype=np.uint8))
        finally:
            writer.release()
        files.append(clip)
    return files


def project(title, plan=PLAN, recordings=()):
    w = workspace.ProjectWorkspace(title)
    w.create()
    return save_sheet(w, TrialSheet(plan=plan, recordings=recordings))


def show(page, w, **kwargs):
    page.set_trial(w.project_dir, [(w.project_dir, "试次 01")], **kwargs)
    QApplication.processEvents()


def test_two_slots_allow_targeted_drop_and_preserve_order_across_exchange(page, clips, monkeypatch):
    w = project("起跳")
    saved = []

    def save(original, draft, target):
        assert not target
        save_sheet(w, draft, original=original)
        saved.append(draft)
        show(page, w)

    page.save_requested.connect(save)
    show(page, w)
    assert page.rail.width() <= 135
    assert [t.heading.text() for t in page.tiles] == list(PLAN)
    assert page.tiles[1].width() > 250
    assert not page.next.isVisible()
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(clips[1]))])
    event = QDropEvent(QPointF(5, 5), Qt.CopyAction | Qt.MoveAction, data, Qt.LeftButton, Qt.NoModifier)
    page.tiles[1].dropEvent(event)
    assert event.isAccepted() and event.dropAction() == Qt.CopyAction
    QApplication.processEvents()
    assert "缺左前方" in page.rail.currentItem().text()
    assert page.tiles[0].add.isVisible() and page.tiles[1].recording.camera == 2
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *args: ([str(clips[0])], ""))
    monkeypatch.setattr(lab_video_page, "confirm", lambda *args: False)
    page.tiles[0].add.click()
    assert len(saved) == 1
    monkeypatch.setattr(lab_video_page, "confirm", lambda *args: True)
    page.tiles[0].add.click()
    assert page.next.isVisible() and page.preview.isVisible() and page.status.complete
    assert page.tiles[0].preview.image.pixelColor(0, 0).red() > 180
    assert "手机甲" in page.tiles[0].caption.text() and "手机乙" in page.tiles[1].caption.text()
    assert page.tiles[0].row == 1
    menu = page.tiles[0].more.menu()
    swap = next(a.menu() for a in menu.actions() if a.menu())
    assert "交换" in swap.actions()[0].text()
    swap.actions()[0].trigger()
    assert page.tiles[0].preview.image.pixelColor(0, 0).red() < 60
    assert page.tiles[1].preview.image.pixelColor(0, 0).red() > 180
    assert len(saved) == 3 and read_sheet(w.project_dir).plan == PLAN
    page.remove(page.tiles[0].row)
    assert "缺左前方" in page.rail.currentItem().text()


def test_unknown_plan_assign_and_retry_preserves_new_material(page, clips, monkeypatch):
    w = project("机位未知", ())
    show(page, w)
    saved = []
    page.save_requested.connect(lambda *args: saved.append(args))
    events = []

    def accept(dialog):
        assert len(dialog.items) == 2 and not dialog.labels
        if not events:
            assert not any(r.camera for r in dialog.items)
            dialog.order.click()
        else:
            assert [r.camera for r in dialog.items] == [1, 2]
            assert [r.path for r in dialog.items] == clips
        events.append("保存")
        dialog.same_take.click()
        dialog.save.click()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", accept)
    page.add_files(clips)
    page.retry()
    assert len(saved) == 2
    original, draft, name = saved[-1]
    save_sheet(w, draft, target_name=name, original=original)
    show(page, w)
    assert not page.status.complete and page.status.ready
    assert "未知" in page.rail.currentItem().text() and "无法判断" in page.issue.text()
    assert [t.heading.text() for t in page.tiles] == ["机位 1", "机位 2"]
    assert page.edit_clips.isVisible()
    page.retry()
    assert len(events) == 2


def test_history_notes_rail_and_new_trial_do_not_touch_recordings(page, monkeypatch):
    first = project("第一跳")
    second = create_retake(first, "旧版补拍", "右侧被遮挡")
    entries = [(first.project_dir, "试次 01"), (second.project_dir, "试次 02")]
    signals = []
    page.switch.connect(signals.append)
    page.renamed.connect(signals.append)
    page.note_changed.connect(signals.append)
    page.note_changed.connect(page.set_note)
    page.add_trial.connect(lambda: signals.append("新增"))
    page.set_trial(second.project_dir, entries, "已有备注", history=[(first.project_dir, "原试次")])
    assert not signals
    assert "右侧被遮挡" in page.history.menu().actions()[0].text()
    page.history.menu().actions()[-1].trigger()
    page.rail.setCurrentRow(0)
    page.new_trial.click()
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("试跳", True))
    monkeypatch.setattr(QInputDialog, "getMultiLineText", lambda *a, **k: ("已补齐", True))
    page.rename.click()
    page.notes.click()
    assert page.note == "已补齐"
    assert signals == [first.project_dir, first.project_dir, "新增", "试跳", "已补齐"]
    show(page, first, batch=True)
    assert not page.notes.isVisible() and not page.new_trial.isVisible()
    assert not page.acceptDrops() and not any(t.add for t in page.tiles)
    assert not page.history.isVisible()


def test_protected_move_requires_named_copy_and_leaves_source_untouched(page, clips, monkeypatch):
    w = project("有结果", recordings=(Recording(clips[0], 1), Recording(clips[1], 2)))
    show(page, w, protected=True)
    saved = []
    page.save_requested.connect(lambda *args: saved.append(args))

    def accept(dialog):
        assert dialog.protected
        assert not dialog.save.isEnabled()
        dialog.same_take.click()
        dialog.save.click()
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", accept)
    page.reassign(0, 2)
    original, draft, name = saved[0]
    assert name == trial_group.safe_revision_name(w)
    assert draft == replace(original, recordings=tuple(replace(r, camera=3-r.camera) for r in original.recordings))
    assert original == read_sheet(w.project_dir)


def test_broken_record_missing_file_and_recovery(page, clips):
    w = project("试拍", recordings=(Recording(clips[0], 1), Recording(clips[1], 2)))
    show(page, w)
    assert page.status.complete
    page.sheet.recordings[1].path.unlink()
    show(page, w)
    assert "需核对" in page.rail.currentItem().text()
    assert "右前方" in page.issue.text() and page.edit_clips.isVisible()
    assert not page.next.isVisible()
    (w.project_dir / RECORD).write_text("{}", encoding="utf-8")
    show(page, w)
    assert not page.acceptDrops() and not page.tiles and not page.next.isVisible()
    assert "录像记录无法读取" in page.issue.text()
    other = project("恢复")
    show(page, other)
    assert page.acceptDrops() and not page.issue.isVisible()
    page.add_files([Path("不能导入.txt")])
    assert "无法添加" in page.issue.text()


def test_delayed_drop_cannot_land_on_next_trial(page, clips):
    first, second = project("第一跳"), project("第二跳")
    show(page, first)
    edits = []
    page.save_requested.connect(lambda *args: edits.append(args))
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(clips[0]))])
    move_only = QDropEvent(QPointF(5, 5), Qt.MoveAction, data, Qt.LeftButton, Qt.NoModifier)
    page.tiles[0].dropEvent(move_only)
    assert not move_only.isAccepted()
    event = QDropEvent(QPointF(5, 5), Qt.CopyAction, data, Qt.LeftButton, Qt.NoModifier)
    page.tiles[0].dropEvent(event)
    show(page, second)
    assert not edits
