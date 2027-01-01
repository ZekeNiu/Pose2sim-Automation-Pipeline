"""Exercise the automatic suggestions and actual drag targets at desktop sizes."""

from math import hypot

import pytest

from pose2sim_pipeline_gui.camera_layout import angles, arrange, coordinates, placement, position_name

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtTest import QSignalSpy, QTest
from PySide6.QtWidgets import QApplication, QDialog, QDoubleSpinBox, QLineEdit, QPushButton

from pose2sim_pipeline_gui.lab_layout import LayoutPage


@pytest.fixture
def page():
    app = QApplication.instance() or QApplication([])
    widget = LayoutPage()
    widget.mode_tabs.setParent(None)  # In the desktop, these tabs live in the shared title row.
    widget.setAttribute(Qt.WA_DontShowOnScreen)
    widget.resize(778, 455)
    widget.show()
    app.processEvents()
    yield widget
    widget.mode_tabs.deleteLater()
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


def test_switch_to_import_never_invents_positions_or_plans(page):
    changes, proceed = QSignalSpy(page.changed), QSignalSpy(page.proceed)
    page.set_layout(None)
    assert changes.count() == 0
    assert page.value()["cameras"] == arrange(2, "static")
    page.modes[1].click()
    assert page.value() == {"mode": "import", "scope": "static", "cameras": []}
    assert not page.minus.isEnabled()
    page.continue_button.click()
    assert changes.count() == 1 and proceed.count() == 1
    page.plus.click()
    assert page.value()["cameras"] == [{"name": "机位 1", "angle": None, "distance": None}]
    page.modes[0].click()
    page.minus.click()
    assert not page.minus.isEnabled()
    assert page.continue_button.text() == "继续到视频"
    page.modes[1].click()
    assert page.value()["cameras"][0]["angle"] is None
    page.minus.click()
    assert not page.value()["cameras"]
    page.set_layout(None, ("正面", "cam02"))
    assert [camera["name"] for camera in page.value()["cameras"]] == ["正面", "cam02"]
    assert all(cam["angle"] is None for cam in page.value()["cameras"])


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
    QTest.mouseClick(page.canvas, Qt.LeftButton, pos=page.canvas.regions[1][0].center().toPoint())
    assert duplicate == [True]
    assert page.value()["cameras"][1] == {"name": "看台", "angle": 90, "distance": None}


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
