"""Projection and interaction checks. No OpenGL context or personal trials are required."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui.lab_canvas import ModelView, _surface_depth, _vertex_light, _view_matrices
from pose2sim_pipeline_gui.lab_osim import world_vertices


def test_gl_matrices_preserve_pose_and_translation_without_mutating_geometry():
    rng = np.random.default_rng(134)
    rotations = np.linalg.qr(rng.normal(size=(5, 3, 3)))[0].astype(np.float32)
    poses = np.concatenate([rotations[:4], rng.normal(size=(4, 3, 1))], axis=2).astype(np.float32)
    center = np.array([1.2, -1.5, 2.1])
    group = np.arange(15) % 4
    vertices = rng.normal(size=(len(group), 3, 3)).astype(np.float32)
    original = vertices.copy()
    model = {"vertices": vertices, "poses": poses[None], "group": group}
    gl_columns = _view_matrices(poses, rotations[-1], center)
    assert gl_columns.flags.c_contiguous and gl_columns.dtype == np.float32
    projected = np.concatenate([vertices, np.ones((*vertices.shape[:2], 1))], axis=2) @ gl_columns[group]
    expected = (world_vertices(model, 0) - center) @ rotations[-1].T
    np.testing.assert_allclose(projected[:, :, :3], expected, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(projected[:, :, 3], 1)
    np.testing.assert_array_equal(vertices, original)


def test_drag_picks_front_intersection_not_nearest_vertex():
    triangles = np.array(
        [
            [[0, 0, 0], [2, 0, 2], [0, 2, 0]],
            [[0, 0, -1], [0, 2, -1], [2, 0, -1]],
            [[0, 0, 3], [1, 1, 3], [2, 2, 3]],
        ],
        dtype=np.float32,
    )
    assert _surface_depth(triangles, np.eye(3), np.zeros(3), [0.7, 0.4, 0]) == pytest.approx(0.7)
    assert _surface_depth(triangles, np.eye(3), np.zeros(3), [2, 2, 0]) is None


def test_fallback_light_keeps_silhouettes_visible_and_does_not_mutate_normals():
    normals = np.vstack((np.eye(3), -np.eye(3))).astype(np.float32)
    original = normals.copy()
    shade = _vertex_light(normals, np.eye(3, dtype=np.float32))
    assert np.all((shade > .4) & (shade <= 1))
    assert shade[2] == pytest.approx(shade[5])
    np.testing.assert_array_equal(normals, original)


def test_joint_markers_survive_opening_layers_and_win_over_skin_on_release():
    app = QApplication.instance() or QApplication([])
    view = ModelView()
    try:
        view.model = {
            "RKnee": np.array([[0., .1, 0.]]), "RPatella": np.array([[.2, 0., 0.]]),
            "L3_L4": np.array([[-.4, .6, 0.]]), "RForearm": np.array([[.4, .6, 0.]]),
        }
        view.resize(400, 400)
        # Record GL batches without requiring a GPU on build workers.
        batches = []
        noop = lambda *args: None
        view.gl = SimpleNamespace(glEnableClientState=noop, glDisableClientState=noop,
                                  glColor3f=noop, glVertexPointer=noop,
                                  glDrawArrays=lambda mode, first, count: batches.append(count))
        picker = SimpleNamespace(color_mode="neutral", focus="", bones=True, muscles=True, joints=False,
                                 joints_touched=False, selected={"surface"}, bellies=True, tendons=True)
        skin = SimpleNamespace(indices=lambda *args: ("surface",))
        view._pick_skin = lambda point: "surface"
        picked = []
        view.picked.connect(picked.append)
        view.muscle_picked.connect(picked.append)

        def repaint():
            view.layers(skin, picker)
            batches.clear()
            if view.draw_joints:
                view._draw_joint_markers(np.eye(3), np.zeros(3), np.ones(3), 400, 400)

        def click(position):
            event = SimpleNamespace(position=lambda: position, button=lambda: Qt.LeftButton)
            view.mousePressEvent(event)
            view.mouseReleaseEvent(event)

        repaint()
        assert set(view.hits) == {"RKnee"} and len(batches) == 3
        picker.joints_touched = picker.joints = True
        repaint()
        assert set(view.hits) == set(view.model) and len(batches) == 5
        assert view.hits["RPatella"] == QPointF(240, 200)
        click(view.hits["RPatella"])
        assert picked == ["right_knee"] and view._picked_joint["right_knee"] == "RPatella"
        repaint()
        click(view.hits["RForearm"])
        click(view.hits["L3_L4"])
        click(QPointF(40, 40))
        assert picked == ["right_knee", "right_forearm", "lumbar", "surface"]
        picker.joints = False
        repaint()
        assert not view.hits and not batches
        click(QPointF(240, 200))
        assert picked[-1] == "surface"
        assert view.joints == {"right_knee"}
    finally:
        view.close()
        app.processEvents()


def test_zoom_pivot_pan_and_reset_share_logical_pixel_coordinates():
    app = QApplication.instance() or QApplication([])
    view = ModelView()
    view.resize(503, 369)
    view.load(
        {
            "vertices": np.array([[[-1, -1, 0], [1, -1, 0], [0, 1, 0]]], dtype=np.float32),
            "group": np.zeros(1, dtype=int),
            "poses": np.eye(3, 4, dtype=np.float32)[None, None],
        }
    )
    view.yaw = view.pitch = 0
    point = np.array([0.12, 0.15, 0.0])

    def project():
        x, y, _ = (view.rotation() @ (point - view._view_center())) * view._scale()
        return QPointF(view.width() / 2 + x, view.height() / 2 - y)

    cursor = project()
    wheel = SimpleNamespace(position=lambda: cursor, angleDelta=lambda: QPointF(0, 1200), accept=lambda: None)
    try:
        for _ in range(4):
            view.wheelEvent(wheel)
        assert view.zoom == 12
        assert (project() - cursor).manhattanLength() < 1e-4
        drag = SimpleNamespace(position=lambda: cursor, button=lambda: Qt.LeftButton)
        view.mousePressEvent(drag)
        drag.position = lambda: cursor + QPointF(40, 19)
        view.mouseMoveEvent(drag)
        view.mouseReleaseEvent(drag)
        assert (project() - cursor).manhattanLength() < 1e-3
        drag = SimpleNamespace(position=lambda: cursor, button=lambda: Qt.RightButton)
        view.mousePressEvent(drag)
        drag.position = lambda: cursor + QPointF(23, -41)
        view.mouseMoveEvent(drag)
        view.mouseReleaseEvent(drag)
        assert (project() - drag.position()).manhattanLength() < 1e-3
        view.mouseDoubleClickEvent(None)
        assert (view.yaw, view.pitch, view.zoom) == (0.75, -0.13, 1.0)
        np.testing.assert_array_equal(view._focus, 0)
        assert view.press is view._pan is view._pivot is None
    finally:
        view.close()
        app.processEvents()
