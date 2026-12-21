"""Keep one paused pose through edits while refreshing its dependent buffers."""
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui.lab_canvas import ModelView


@pytest.fixture
def layers():
    app = QApplication.instance() or QApplication([])
    view = ModelView()
    picker = SimpleNamespace(color_mode="neutral", focus="", bones=True, muscles=True,
                             joints=False, selected={"a", "b"}, bellies=True, tendons=True)
    skin = SimpleNamespace(pose=Mock(side_effect=lambda *a, **kw: object()),
                           indices=Mock(side_effect=lambda *args: args))
    colors = SimpleNamespace(colors=Mock(side_effect=lambda i, mode: (i, mode)), shoulder_active=False)
    try:
        yield view, picker, skin, colors
    finally:
        view.close()
        app.processEvents()


def test_paused_edits_reuse_only_unchanged_buffers(layers):
    view, picker, skin, colors = layers
    def apply():
        view.layers(skin, picker, ("a",), colors)
        return view._skin_frame()

    pose = apply()
    original = view.subsets
    picker.color_mode = "rate"
    picker.bones = False
    picker.joints = True
    assert apply() is pose and view.subsets is original
    assert view._pigment == (0, "rate") and view.draw_joints and not view.draw_bones
    picker.selected.remove("b")
    assert apply() is pose and view.subsets[0] == {"a"}
    picker.focus = "a"
    assert apply() is pose and view.subsets[-1] == "a"
    picker.tendons = False
    assert apply() is pose and view.subsets[2] is False
    picker.bellies = False
    assert apply() is pose and view.subsets[1] is False
    picker.muscles = False
    assert apply() is pose and not view.subsets
    picker.muscles = picker.bellies = True
    assert apply() is pose and view.subsets[1] is True
    assert skin.indices.call_count == 6 and skin.pose.call_count == 1 and colors.colors.call_count == 2

    colors.shoulder_active = True
    assert apply() is pose and colors.colors.call_count == 3
    colors = SimpleNamespace(colors=Mock(return_value="other"), shoulder_active=True)
    assert apply() is pose and view._pigment == "other"
    view.index = 1
    assert apply() is not pose and colors.colors.call_count == 2 and skin.indices.call_count == 6
    assert view.path_keys == ("a",)


def test_reload_and_skin_replacement_discard_old_buffers(layers):
    view, picker, skin, colors = layers
    view.layers(skin, picker, colors=colors)
    pose = view._skin_frame()
    replacement = SimpleNamespace(pose=Mock(return_value="new"), indices=Mock(return_value=("new",)))
    view.layers(replacement, picker, colors=colors)
    assert view.subsets == ("new",) and view._skin_frame() == "new"
    assert colors.colors.call_count == 2
    view.load(dict(poses=np.eye(3, 4, dtype="f4")[None, None], group=np.array([0]),
                   vertices=np.eye(3, dtype="f4")[None]))
    assert view.skin is view._posed is view._pigment is view._subset_key is None
    assert not view.subsets
    view.layers(skin, picker, colors=colors)
    assert view._skin_frame() is not pose and skin.indices.call_count == 2
