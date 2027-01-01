"""Exercise the automatic suggestions and actual drag targets at desktop sizes."""

from math import hypot

import pytest

from pose2sim_pipeline_gui.camera_layout import angles, arrange, coordinates, placement, position_name

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QDialog, QDoubleSpinBox, QLineEdit, QPlainTextEdit, QPushButton, QTextEdit

from pose2sim_pipeline_gui.lab_layout import LayoutPage
from pose2sim_pipeline_gui.lab_ui import choice, confirm, text_input


@pytest.fixture
def page():
    app = QApplication.instance() or QApplication([])
    widget = LayoutPage()
    widget.setAttribute(Qt.WA_DontShowOnScreen)
    widget.resize(778, 455)
    widget.show()
    app.processEvents()
    yield widget
    widget.close()
    widget.deleteLater()
    app.processEvents()


@pytest.mark.parametrize(
    "scope, expected",
    [
        ("static", [-45, 45]),
        ("line", [-30, 30]),
        ("area", [-45, 45]),
    ],
)
def test_examples_have_unique_names_and_preserve_slot_order(scope, expected):
    assert angles(2, scope) == expected
    assert angles(3, scope) == expected + [0]
    assert angles(4, scope) == expected + [-135, 135]
    assert angles(5, scope) == expected + [0, -70, 70]
    for n in (1, 2, 3, 4, 5, 6, 9, 12, 99):
        cameras = arrange(n, scope)
        assert len(cameras) == len({camera["name"] for camera in cameras}) == n
        for camera in cameras:
            assert camera["distance"] == 3
            assert placement(*coordinates(camera["angle"], 3)) == (camera["angle"], 3)
    assert position_name(0, -90) == "左侧 90°"
    assert position_name(1, 180) == "正后方"


def test_single_layout_has_no_capture_mode_or_edit_menu(page):
    changes, proceed = QSignalSpy(page.changed), QSignalSpy(page.proceed)
    page.set_layout(None)
    assert changes.count() == 0
    assert page.value()["cameras"] == arrange(2, "static")
    controls = {b.text() for b in page.findChildren(QPushButton)}
    assert not controls.intersection({"准备拍摄", "导入已有录像", "编辑机位", "采用此布置"})
    assert page.continue_button.text() == "下一步"
    page.continue_button.click()
    assert changes.count() == 0 and proceed.count() == 1
    page.minus.click()
    assert not page.minus.isEnabled()
    assert page.continue_button.text() == "下一步"


def test_legacy_layout_never_invents_positions_or_plans(page):
    changes, proceed = QSignalSpy(page.changed), QSignalSpy(page.proceed)
    page.set_layout({"mode": "import", "scope": "static", "cameras": []})
    assert page.value() == {"mode": "import", "scope": "static", "cameras": []}
    assert not page.minus.isEnabled()
    assert not page.range_controls.isEnabled()
    assert page.continue_button.text() == "下一步"
    page.continue_button.click()
    assert changes.count() == 0 and proceed.count() == 1
    page.plus.click()
    assert page.value()["cameras"] == [{"name": "机位 1", "angle": None, "distance": None}]
    page.scopes[1].click()
    assert page.value()["cameras"][0]["angle"] is None
    assert not page.reset.isVisible()
    page.minus.click()
    assert not page.value()["cameras"]
    page.set_layout(None, ("正面", "cam02"))
    assert [camera["name"] for camera in page.value()["cameras"]] == ["正面", "cam02"]
    assert all(cam["angle"] is None for cam in page.value()["cameras"])


def test_all_unplaced_cameras_reachable_when_list_exceeds_canvas(page):
    page.set_layout(None, tuple(f"手机 {i}" for i in range(20)))
    QApplication.processEvents()
    canvas = page.canvas
    assert canvas.unplaced.isVisible()
    assert 0 in canvas.regions and 19 not in canvas.regions
    for _ in range(20):
        QTest.keyClick(canvas, Qt.Key_Space)
    QApplication.processEvents()
    assert canvas.active == 19
    assert 19 in canvas.regions and 0 not in canvas.regions
    canvas.unplaced.setValue(0)
    QApplication.processEvents()
    assert 0 in canvas.regions and 19 not in canvas.regions
    page.set_layout(None)
    assert not canvas.unplaced.isVisible()


def test_layout_edits_round_trip_and_are_isolated(page):
    initial = {"mode": "capture", "scope": "area", "cameras": arrange(4, "area")}
    initial["cameras"][1].update(name="靠门的相机", angle=73, distance=5.2)
    page.set_layout(initial)
    page.scopes[1].click()
    # Changing the movement scope should not silently discard manual edits.
    assert page.value()["cameras"] == initial["cameras"]
    assert page.reset.isVisible()
    page.reset.click()
    assert page.value()["cameras"][1] == {"name": "靠门的相机", "angle": 30, "distance": 3}
    assert not page.reset.isVisible()
    assert initial["cameras"][1]["angle"] == 73
    data = page.value()
    data["cameras"].clear()
    assert len(page.value()["cameras"]) == 4


def test_drag_rescales_preserves_slot_and_has_one_edit_signal(page):
    changes = QSignalSpy(page.changed)
    canvas = page.canvas
    start = canvas.regions[1][0].center().toPoint()
    end = start + QPoint(70, 45)
    first = page.value()["cameras"][0]
    QTest.mousePress(canvas, Qt.LeftButton, pos=start)
    QTest.mouseMove(canvas, end)
    assert changes.count() == 0
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=end)
    QApplication.processEvents()
    assert changes.count() == 1
    left, right = page.value()["cameras"]
    assert left == first
    assert 45 < right["angle"] < 90 and right["distance"] > 3
    assert right["name"] == position_name(1, right["angle"])
    assert page.reset.isVisible()
    for width, height in ((780, 460), (1100, 670)):
        page.resize(width, height)
        QApplication.processEvents()
        center, scale = canvas._transform()
        for index, camera in enumerate((left, right)):
            position = canvas.regions[index][0].center() - center
            assert hypot(position.x(), position.y()) == pytest.approx(scale * camera["distance"])
    saved = page.value()
    page.set_layout(saved)
    assert changes.count() == 1 and page.value() == saved
    page.reset.click()
    assert page.value()["cameras"] == arrange(2, "static")


def test_unplaced_slot_drag_can_be_cancelled_or_assigned(page):
    page.set_layout(None, ("侧方手机", "背面手机"))
    QApplication.processEvents()
    canvas = page.canvas
    source = canvas.regions[1][0].center().toPoint()
    target = canvas._transform()[0].toPoint() + QPoint(65, 0)
    changes = QSignalSpy(page.changed)
    QTest.mousePress(canvas, Qt.LeftButton, pos=source)
    QTest.mouseMove(canvas, target)
    QTest.keyClick(canvas, Qt.Key_Escape)
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=target)
    QApplication.processEvents()
    assert changes.count() == 0 and page.value()["cameras"][1]["angle"] is None
    QTest.mousePress(canvas, Qt.LeftButton, pos=source)
    QTest.mouseMove(canvas, target)
    QTest.mouseRelease(canvas, Qt.LeftButton, pos=target)
    assert changes.count() == 1
    first, second = page.value()["cameras"]
    assert first["angle"] is None
    assert second["name"] == "背面手机" and second["angle"] == 90


def test_editor_blocks_duplicate_labels_and_allows_unknown_distance(page):
    page.set_layout(None, ("正面", "侧面"))
    QApplication.processEvents()
    duplicate = []

    def edit():
        dialog = QApplication.activeModalWidget()
        if not isinstance(dialog, QDialog):
            return
        try:
            name = dialog.findChild(QLineEdit)
            save = next(b for b in dialog.findChildren(QPushButton) if b.text() == "确定")
            name.setText("正面")
            duplicate.append(not save.isEnabled())
            name.setText("看台")
            dialog.findChildren(QDoubleSpinBox)[0].setValue(90)
            save.click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, edit)
    QTest.mouseClick(page.canvas, Qt.LeftButton, pos=page.canvas.regions[1][1].center().toPoint())
    assert duplicate == [True]
    assert page.value()["cameras"][1] == {"name": "看台", "angle": 90, "distance": None}


def test_keyboard_changes_and_unknown_location_on_new_project(page):
    changes = QSignalSpy(page.changed)
    QTest.keyClick(page.canvas, Qt.Key_Space)
    QTest.keyClick(page.canvas, Qt.Key_Right)
    QTest.keyClick(page.canvas, Qt.Key_Up)
    assert page.value()["cameras"][0] == {"name": "左前方 44°", "angle": -44, "distance": 3.1}

    def clear():
        dialog = QApplication.activeModalWidget()
        try:
            buttons = {b.text(): b for b in dialog.findChildren(QPushButton)}
            buttons["位置未知"].click()
            buttons["确定"].click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, clear)
    QTest.keyClick(page.canvas, Qt.Key_Return)
    assert changes.count() == 3
    assert page.value()["cameras"][0] == {"name": "机位 1", "angle": None, "distance": None}
    page.reset.click()
    assert page.value()["cameras"] == arrange(2, "static")


def test_small_window_and_many_cameras(page):
    for n in (1, 2, 3, 4, 5, 8, 12, 99):
        page.set_layout(dict(mode="capture", scope="line", cameras=arrange(n, "line")))
        QApplication.processEvents()
        page.grab()
        assert page.width() == 778
        assert len(page.canvas.regions) == n
        assert page.plus.isEnabled() == (n < 99)
        assert page.minus.isEnabled() == (n > 1)
        for marker, caption in page.canvas.regions.values():
            assert page.canvas.rect().contains(marker.toRect())
            if not caption.isEmpty():
                assert page.canvas.rect().contains(caption.toRect())


@pytest.mark.parametrize("answer,result", [("保存修改", 1), ("放弃修改", 2), ("取消", 0), ("Esc", 0)])
def test_ink_prompt_preserves_action_and_cancel_semantics(page, answer, result):
    observed = []
    text = "机位数量已更改。\n" + "a" * 240

    def respond():
        dialog = QApplication.activeModalWidget()
        try:
            body = dialog.findChild(QTextEdit)
            observed.append((dialog.accessibleName(), body.toPlainText(), body.isReadOnly(), body.verticalScrollBar().maximum()))
            if answer == "Esc":
                QTest.keyClick(dialog, Qt.Key_Escape)
            else:
                next(b for b in dialog.findChildren(QPushButton) if b.text() == answer).click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, respond)
    assert choice(page, "更改布置", text, "保存修改", "放弃修改") == result
    assert observed == [("更改布置", text, True, 0)]


def test_confirm_default_is_cancel_and_action_has_own_name(page):
    def cancel():
        QTest.keyClick(QApplication.activeModalWidget(), Qt.Key_Return)

    QTimer.singleShot(0, cancel)
    assert not confirm(page, "项目", "是否移除？")

    def accept():
        dialog = QApplication.activeModalWidget()
        try:
            next(b for b in dialog.findChildren(QPushButton) if b.text() == "移除").click()
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, accept)
    assert confirm(page, "项目", "是否移除？", "移除")


def test_text_input_single_and_multiline(page):
    enabled = []

    def respond():
        dialog = QApplication.activeModalWidget()
        try:
            field = dialog.findChild(QLineEdit)
            if field is not None:
                submit = next(b for b in dialog.findChildren(QPushButton) if b.text() == "确定")
                field.setText("  ")
                enabled.append(submit.isEnabled())
                field.setText("跑步分析")
                enabled.append(submit.isEnabled())
                submit.click()
            else:
                dialog.findChild(QPlainTextEdit).setPlainText("侧面\n补拍")
                dialog.accept()
        finally:
            if dialog.isVisible():
                dialog.reject()

    QTimer.singleShot(0, respond)
    assert text_input(page, "项目", "名称", text="跑步") == ("跑步分析", True)
    assert enabled == [False, True]
    QTimer.singleShot(0, respond)
    assert text_input(page, "项目备注", "", multiline=True) == ("侧面\n补拍", True)
