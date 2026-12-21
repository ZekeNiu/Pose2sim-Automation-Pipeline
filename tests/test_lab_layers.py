"""Atlas selection behaves the same for list, search and 3D picks."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget

from pose2sim_pipeline_gui.lab_layers import LayerOverlay, LayerPicker


RIGHT = "Rectus femoris muscle.r"
LEFT = "Rectus femoris muscle.l"
ELBOW = "Brachialis muscle.r"
ATLAS = {
    "keys": [RIGHT, LEFT, ELBOW, "tendon", "bone", "center"],
    "labels": ["右股直肌", "左股直肌", "右肱肌", "右跟腱", "右股骨", "膈肌"],
    "names_en": ["Rectus femoris muscle", "Rectus femoris muscle", "Brachialis muscle",
                 "Calcaneal tendon", "Femur", "Diaphragm"],
    "regions": ["下肢", "下肢", "上肢", "下肢", "下肢", "躯干"],
    "kinds": ["muscle", "muscle", "muscle", "tendon", "bone", "muscle"],
    "sides": ["r", "l", "r", "r", "r", ""],
    "layers": ["浅层", "浅层", "深层", "浅层", "骨骼", "中层"],
}


@pytest.fixture
def picker():
    app = QApplication.instance() or QApplication([])
    window = LayerPicker()
    window.setAttribute(Qt.WA_DontShowOnScreen)
    window.bind(ATLAS, track_keys={LEFT, RIGHT})
    window.resize(260, 450)
    window.show()
    app.processEvents()
    yield window
    window.close()
    window.deleteLater()
    app.processEvents()


def test_initial_selection_and_trial_switch(picker):
    assert picker.selected == {RIGHT, LEFT, ELBOW, "tendon", "center"}
    assert isinstance(picker.selected, frozenset)
    assert picker.bones and picker.bellies and picker.tendons
    assert not (picker.joints or picker.paths or picker.curves or picker.focus)
    changes = []
    picker.changed.connect(lambda: changes.append(picker.focus))
    picker.switches["bones"].click()
    picker.switches["joints"].click()
    assert not picker.bones and picker.joints
    assert changes == ["", ""]
    picker.pick(RIGHT)
    picker.switches["curves"].click()
    picker.bind(None)
    assert changes == ["", "", RIGHT, RIGHT, ""]
    assert not (picker.focus or picker.selected or picker.curves)
    assert picker.empty.isVisible()
    picker.pick(RIGHT)
    assert not picker.focus
    picker.bind(ATLAS)
    assert picker.bones and not picker.joints and not picker.search.text()
    assert len(picker.selected) == 5


def test_region_side_layer_and_midline(picker):
    picker.region.setCurrentText("下肢")
    picker.side.setCurrentText("右侧")
    assert picker.selected == {RIGHT, "tendon"}
    picker.layer.setCurrentText("深层")
    assert not picker.selected and picker.empty.isVisible()
    picker.region.setCurrentText("上肢")
    assert picker.selected == {ELBOW}
    picker.all_btn.click()
    picker.side.setCurrentText("中线")
    assert picker.selected == {"center"}


def test_match_selection_search_english_and_manual_visibility(picker):
    assert not picker.only_btn.isVisible()
    picker.search.setText("无此结构")
    assert not picker.only_btn.isVisible() and picker.count.text() == "找到 0"
    picker.search.setText("股直")
    assert len(picker.selected) == 5
    assert picker.only_btn.isVisible() and picker.only_btn.isEnabled()
    assert picker.only_btn.text() == "只看结果" and picker.count.text() == "找到 2"
    picker.only_btn.click()
    assert picker.selected == {LEFT, RIGHT}
    picker.search.setText("BRACHIALIS")
    QTest.keyClick(picker.search, Qt.Key_Return)
    assert picker.focus == ELBOW and picker.selected == {ELBOW, LEFT, RIGHT}
    picker.search.clear()
    assert not picker.only_btn.isVisible() and picker.count.text() == "已选 3"
    picker.clear_btn.click()
    assert not picker.focus and not picker.selected
    picker._items[LEFT].setCheckState(Qt.Checked)
    picker._items[ELBOW].setCheckState(Qt.Checked)
    assert picker.selected == {LEFT, ELBOW}


def test_grid_pick_reveals_text_and_isolation_is_reversible(picker):
    picker.region.setCurrentText("上肢")
    picker.search.setText("不存在")
    picker.pick(RIGHT)
    assert picker.list.currentItem().text() == "右股直肌"
    assert picker.focus == RIGHT and picker.readouts.isVisible()
    assert picker.search.text() == ""
    picker.switches["paths"].click()
    picker.switches["curves"].click()
    original = picker.selected
    picker.isolate.click()
    assert picker.selected == {RIGHT}
    picker.isolate.click()
    assert picker.selected == original
    picker.pick(ELBOW)
    assert not picker.readouts.isVisible() and not picker.paths and not picker.curves
    picker.pick("bone")
    assert picker.focus == ELBOW
    picker.pick("")
    assert not picker.active.isVisible()


def test_missing_tracks_can_never_be_selected_for_curves(picker):
    picker.bind(ATLAS, track_keys={LEFT})
    picker.pick(RIGHT)
    assert not picker.readouts.isVisible()
    picker.region.setCurrentText("有曲线")
    assert picker.selected == {LEFT}
    assert not picker.focus
    picker.pick(LEFT)
    assert picker.readouts.isVisible()


def test_mouse_checkbox_does_not_reenable_or_change_focus(picker):
    item = picker.list.item(0)
    rect = picker.list.visualItemRect(item)
    key = item.data(Qt.UserRole)
    for expected in (False, True, False):
        QTest.mouseClick(picker.list.viewport(), Qt.LeftButton, pos=QPoint(11, rect.center().y()))
        assert (key in picker.selected) == expected
        assert not picker.focus
    QTest.mouseClick(picker.list.viewport(), Qt.LeftButton, pos=QPoint(55, rect.center().y()))
    assert picker.focus == key and key in picker.selected


def test_layer_panel_is_limited_to_structure_selection_and_display(picker):
    for widget in [*picker.findChildren(QLabel), *picker.findChildren(QPushButton)]:
        assert "Z-Anatomy" not in widget.text() and "CC BY-SA" not in widget.text()
        assert widget.text() not in {"精细骨骼", "肩带随动"}


def test_color_mode_uses_neutral_by_default_when_available(picker):
    assert picker.muscles and picker.color_mode == "neutral"
    assert set(picker.colors) == {"neutral", "natural", "rate"}
    picker.colors["rate"].click()
    assert picker.color_mode == "rate" and not picker.colors["neutral"].isChecked()
    picker.switches["muscles"].click()
    assert not picker.muscles and not picker.switches["bellies"].isEnabled()
    picker.switches["muscles"].click()
    picker.colors["natural"].click()
    assert picker.color_mode == "natural" and not picker.colors["neutral"].isChecked()
    picker.colors["neutral"].click()
    assert picker.color_mode == "neutral" and not picker.colors["natural"].isChecked()
    picker.bind(ATLAS, track_keys=[])
    assert picker.color_mode == "natural" and not picker.colors["neutral"].isEnabled()


def test_overlay_load_once_move_close_and_reopen_without_changing_selection():
    app = QApplication.instance() or QApplication([])
    root = QWidget()
    root.setAttribute(Qt.WA_DontShowOnScreen)
    root.resize(820, 600)
    tile = QWidget(root)
    tile.setGeometry(90, 30, 460, 255)
    overlay = LayerOverlay(tile)
    requests = []
    overlay.openRequested.connect(lambda: requests.append(True))
    root.show()
    app.processEvents()
    try:
        overlay.button.click()
        assert requests == [True] and overlay.panel.isHidden()
        overlay.set_loading(True)
        overlay.button.click()
        assert not overlay.button.isEnabled() and requests == [True]
        assert overlay.geometry().right() < tile.width() - 24
        overlay.picker.bind(ATLAS)
        overlay.set_loading(False)
        assert overlay.geometry().right() < tile.width() - 24
        assert overlay.legend.isVisible()
        assert tile.rect().contains(overlay.legend.geometry())
        overlay.open_panel()
        app.processEvents()
        assert overlay.panel.isVisible()
        assert overlay.panel.geometry().right() <= tile.geometry().right()
        assert overlay.panel.geometry().bottom() > tile.geometry().bottom()
        overlay.picker.pick(RIGHT)
        overlay.picker.isolate.click()
        tile.setGeometry(80, 20, 350, 500)
        app.processEvents()
        assert overlay.panel.geometry().right() <= tile.geometry().right()
        QTest.mouseClick(tile, Qt.LeftButton, pos=QPoint(5, 40))
        assert overlay.panel.isHidden()
        assert overlay.picker.selected == {RIGHT}
        assert overlay.legend.isVisible()
        assert tile.rect().contains(overlay.legend.geometry())
        assert overlay.legend.testAttribute(Qt.WA_TransparentForMouseEvents)
        from pose2sim_pipeline_gui.lab_muscle_colors import LONG, SHORT
        assert [entry[-2:] for entry in overlay.legend.entries] == [(LONG, "较长"), (SHORT, "较短")]
        for switch in ("muscles", "bellies"):
            overlay.picker.switches[switch].click()
            assert overlay.legend.isHidden()
            overlay.picker.switches[switch].click()
            assert overlay.legend.isVisible()
        overlay.picker.colors["natural"].click()
        assert overlay.legend.isHidden()
        overlay.picker.colors["neutral"].click()
        assert overlay.legend.isVisible()
        tile.resize(250, 180)
        app.processEvents()
        assert overlay.legend.isVisible() and tile.rect().contains(overlay.legend.geometry())
        overlay.button.click()
        assert overlay.panel.isVisible() and requests == [True]
        QTest.keyClick(overlay.picker.search, Qt.Key_Escape)
        assert overlay.panel.isHidden() and overlay.picker.focus == RIGHT
        overlay.button.click()
        overlay.hide()
        assert overlay.panel.isHidden() and overlay.legend.isHidden()
    finally:
        root.close()
        root.deleteLater()
        app.processEvents()
