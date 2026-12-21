"""Offline display geometry and study panel invariants."""
from types import SimpleNamespace

import numpy as np
import pytest

from pose2sim_pipeline_gui.lab_material import material_coordinates
from pose2sim_pipeline_gui.lab_surface_motion import wrapped, display_lengths


def test_tendon_transition_follows_topology_not_distance():
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0],
                    [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=float) * .01
    skin = SimpleNamespace(neutral=xyz, owners=np.array([0, 0, 0, 1]),
                           faces=np.array([[0, 1, 2], [2, 1, 3], [1, 3, 4], [5, 6, 7]]),
                           tendon=np.array([True, False, False, False]))
    attrs = material_coordinates(skin)
    assert attrs.shape == (8, 4) and attrs.dtype == np.float32 and attrs.flags.c_contiguous
    np.testing.assert_array_equal(attrs[:3, 3], 1)
    np.testing.assert_array_equal(attrs[5:, 3], 0)
    assert 0 < attrs[4, 3] < 1 and 0 < attrs[3, 3] < 1
    assert np.isfinite(attrs).all()


def test_shoulder_obstacle_continuity_and_invariance():
    angles = np.linspace(0, np.pi, 301)
    a = np.tile([.1, 0., 0.], (len(angles), 1))
    b = np.column_stack([np.cos(angles), np.sin(angles), np.zeros_like(angles)]) * .02
    c = np.zeros_like(a)
    length = wrapped(a, b, c)
    assert length[0] == pytest.approx(.08)
    assert np.all(np.diff(length) >= 0)
    assert abs(np.diff(length)).max() <= .02 * np.diff(angles).max() + 1e-9
    assert length[-1] > .12
    translate = np.array([-1., 2., .1])
    rotate = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    np.testing.assert_allclose(wrapped(*(p @ rotate + translate for p in (a, b, c))), length, atol=1e-8)
    assert display_lengths({}, {}) == {}


def test_book_keeps_multiline_text_and_escapes_source():
    pytest.importorskip("PySide6")
    from pose2sim_pipeline_gui.lab_learning import Lesson
    from pose2sim_pipeline_gui.lab_study import card_html
    lesson = Lesson("肌肉", (("起点", "长头\n短头"),), (("来源", "file:///local"),), (("起点", "a<b"),))
    body = card_html("右肌肉", lesson)
    assert "长头<br>短头" in body and "file:" not in body
    assert "a&lt;b" in card_html("右肌肉", lesson, True)
