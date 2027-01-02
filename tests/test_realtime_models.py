from copy import deepcopy
import math
import os

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui.realtime_rig import DisplayRig, two_link
from pose2sim_pipeline_gui.realtime_surfaces import bone_matrices, bones
from pose2sim_pipeline_gui.realtime_views import Skeleton


def sample(t=0., scale=1., space="3d", group=("cam01", "cam02")):
    data = dict(Nose=[0., 1.54, .086])
    for side, z in (("L", 1.), ("R", -1.)):
        data.update({
            side+"Hip": [.085*z, .94, .0],
            side+"Knee": [.095*z, .54, .09],
            side+"Ankle": [.1*z, .13, .0],
            side+"Heel": [.1*z, .08, -.05],
            side+"BigToe": [.1*z, .07, .19],
            side+"Shoulder": [.17*z, 1.46, .0],
            side+"Elbow": [.23*z, 1.19, .06],
            side+"Wrist": [.23*z, 1., .24],
            side+"Ear": [.071*z, 1.59, .0],
        })
    points = {name: (np.array(v) * scale).tolist() for name, v in data.items()}
    return dict(space=space, time_s=t, points3d=points,
                quality=dict(group=group, vertical=space=="3d", metric_scale=True),
                metrics=dict(right_knee_deg=12.0))


def test_display_keeps_observations_and_lengths_across_camera_arrival_order():
    rig = DisplayRig()
    original = sample()
    before = deepcopy(original)
    p = rig.solve(original)
    assert p.floor and not p.missing
    assert original == before
    assert len(p.matrices) == 15
    for mat in p.matrices.values():
        axes = mat[:, :3] / np.linalg.norm(mat[:, :3], axis=0)
        np.testing.assert_allclose(axes.T @ axes, np.eye(3), atol=2e-6)
        assert np.linalg.det(axes) == pytest.approx(1., abs=2e-6)
    moved = sample(.04, scale=1.035, group=("cam02", "cam01"))
    moved["points3d"]["RWrist"] = [-.13, 1.1, .31]
    q = rig.solve(moved)
    assert not q.missing and q.size == p.size
    for a, b in (("RElbow", "RWrist"), ("RHip", "RKnee"), ("RKnee", "RAnkle")):
        assert np.linalg.norm(p.joints[a]-p.joints[b]) == pytest.approx(np.linalg.norm(q.joints[a]-q.joints[b]))
    assert not np.allclose(q.joints["RWrist"], moved["points3d"]["RWrist"])


def test_time_and_track_boundary_reset_size_and_orientation():
    rig = DisplayRig()
    first = rig.solve(sample())
    next_track = sample(.04, scale=1.1)
    next_track["quality"]["segment_changed"] = True
    second = rig.solve(next_track)
    assert second.size == pytest.approx(first.size*1.1)
    assert rig.solve(sample(.41,scale=.9)).size == pytest.approx(first.size*.9)
    assert rig.solve(sample(.01,scale=.8)).size == pytest.approx(first.size*.8)
    p = rig.solve(sample(.02,scale=1.,space="mono"))
    assert p.space == "mono" and not p.floor and p.size == pytest.approx(first.size)


def test_missing_or_degenerate_parts_never_reuse_old_observations():
    rig = DisplayRig()
    assert rig.solve(sample())
    lost = sample(.04)
    pts = lost["points3d"]
    del pts["LWrist"], pts["LBigToe"]
    pts["RElbow"][1] = float("nan")
    q = rig.solve(lost)
    assert not {"Rarm","Rforearm","Rhand","Lforearm","Lhand"}.intersection(q.matrices)
    assert "LWrist" not in q.joints and "Lforearm" not in rig.previous
    assert "Lfoot" in q.matrices and "足尖" in q.missing
    del pts["LHeel"]
    assert "Lfoot" not in rig.solve(lost).matrices
    assert rig.solve(sample(.08)).missing == ()
    assert rig.solve({"points3d":{"Hip":[0,0,0]}}) is None
    assert rig.solve(sample(.12,space="2d")) is None
    z = np.zeros(3)
    assert two_link(z,z,z,1,1,2) is None
    mid,end = two_link(z,np.array([0.,1.,0.]),np.array([.8,.2,0]),1.,1.,math.radians(110))
    assert np.linalg.norm(mid) == pytest.approx(1.)
    assert np.linalg.norm(end-mid) == pytest.approx(1.)
    assert mid @ (end-mid) >= math.cos(math.radians(110)) - 1e-7


def test_pose2sim_surface_is_cached_and_matches_the_display_frames():
    pytest.importorskip("Pose2Sim")
    pose = DisplayRig().solve(sample())
    frozen = deepcopy(pose.matrices)
    parts = bones()
    assert parts is bones()
    assert set(pose.matrices) == {item[0] for item in parts}
    assert sum(len(item[2]) for item in parts) // 3 == 62451
    for _, _, vertices, normals in parts:
        assert vertices.shape == normals.shape
        for array in (vertices, normals):
            assert array.shape[1] == 3 and np.isfinite(array).all()
            assert array.flags.c_contiguous and not array.flags.writeable
    fitted = bone_matrices(pose)
    for k in pose.matrices:
        np.testing.assert_array_equal(pose.matrices[k], frozen[k])
    shift = {k: fitted[k][:,3] - frozen[k][:,3] for k in fitted}
    assert 0 < np.linalg.norm(shift["Lshin"]) < .01
    np.testing.assert_allclose(shift["Lfoot"],shift["Lshin"],atol=1e-6)
    np.testing.assert_equal(shift["Lthigh"],np.zeros(3))


def test_unavailable_graphics_and_incomplete_data_fall_back_to_existing_sticks(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(QApplication,"platformName",lambda: "offscreen")
    widget = Skeleton()
    panel = widget.panel()
    panel.resize(360, 400)
    panel.show()
    def paper():
        canvas = widget.grab().toImage()
        assert canvas.pixelColor(2, 2).name() == "#ffffff"

    paper()
    src = sample(space="mono")
    widget.set_result(src)
    assert widget.mode == "bones" and widget.surface is None
    assert "已显示线段" in widget.model_note.text() and "单目估计" in widget.toolTip()
    paper()
    assert widget.style_picker.count() == 2
    widget.style_picker.setCurrentIndex(1)
    assert widget.mode == "lines" and widget.model_note.isHidden()
    paper()
    assert widget.points.keys() == src["points3d"].keys()
    for key, point in widget.points.items():
        np.testing.assert_equal(point, src["points3d"][key])
    assert not panel.grab().isNull()
    widget.set_mode("bones")
    widget.set_result({"points3d": {"Hip": [0, 0, 0], "LKnee": [1, None, 1], "RAnkle": [0, 0]}})
    assert widget.points == {"Hip": (0, 0, 0)}
    assert not panel.grab().isNull()
    assert "躯干观测不足" in widget.model_note.text()
    widget.points = {}
    assert widget.pose is None and not widget.points and widget.model_note.isHidden()
    panel.close()
    app.processEvents()
