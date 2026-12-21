"""Detailed bones share pose, camera and motion data with the native model."""
from importlib.util import find_spec
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from pose2sim_pipeline_gui import lab_bone_atlas as atlas
from pose2sim_pipeline_gui import lab_osim


def test_bone_pack_keeps_detailed_surfaces_and_source_identity():
    with np.load(atlas.ATLAS, allow_pickle=False) as data:
        assert str(data["license"]) == "CC BY-SA 4.0"
        assert str(data["source_sha256"]) == "294a649765cd060a62a4095da52b9c8ef2d97769aa447e196448aa5f7d596dea"
    pieces = atlas.load_bones()
    assert len(pieces) == 20
    assert sum(len(v) for v, _, _ in pieces.values()) == 49790
    assert sum(len(f) for _, f, _ in pieces.values()) == 99552
    for name, (v, f, n) in pieces.items():
        assert f.min() == 0 and f.max() == len(v) - 1
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)
        if name not in {"Sacrum", "Coccyx"}:
            assert name.endswith(".r") == (v[:, 2].mean() > 0)


@pytest.mark.parametrize("name", ["Humerus.l", "Femur.r"])
def test_length_and_width_changes_preserve_articular_caps(name):
    start, end = ((atlas.GH_CENTERS["l"], atlas._ELBOW * [1, 1, -1])
                  if name == "Humerus.l" else (atlas._HIP, atlas._KNEE))
    a, b = np.array([.11, 1.3, .07]), np.array([-.02, .88, .17])
    transform = atlas._between(start, end, a, b, width=.84)
    offsets = np.vstack([np.eye(3), -np.eye(3)]) * .016
    v = np.vstack([start + offsets, end + offsets])
    n = np.tile(offsets / .016, (2, 1))
    xyz, _, normals = atlas._fit_surface(name, (v, None, n), transform)
    for points, centre in ((xyz[:6], a), (xyz[6:], b)):
        np.testing.assert_allclose(points.mean(axis=0), centre, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(points - centre, axis=1), .016 * .84)
    np.testing.assert_allclose(normals * (.016 * .84), xyz - np.repeat([a, b], 6, axis=0), atol=1e-10)


def test_partial_or_incompatible_atlas_uses_native_geometry(tmp_path):
    assert atlas.register({}) is None
    model = {"bone_joint_centers": np.zeros((2, 3))}
    path = tmp_path / "bones.npz"
    assert atlas.register(model, path) is None
    path.write_bytes(b"damaged")
    assert atlas.register(model, path) is None
    np.savez(path, version="unsupported")
    assert atlas.register(model, path) is None
    assert atlas.register(model) is None
    assert lab_osim._chest_parts(np.zeros((9680, 3, 3))) is None


def test_condyle_fit_uses_both_sides_and_preserves_normals_through_shaft():
    hip, knee = atlas._HIP, atlas._KNEE
    v, f, n = atlas.load_bones()["Femur.r"]
    size = lab_osim._condyle_width(v, hip, knee)
    assert size is not None
    assert lab_osim._condyle_width(v[v[:, 2] > knee[2]], hip, knee) is None
    assert lab_osim._condyle_width(v[:10], hip, knee) is None
    matrix = atlas._between(hip, knee, hip, knee)
    tracks = {"rig_condyles": np.vstack([size * .89, size])}
    values, _, normals = atlas._fit_surface("Femur.r", (v, f, n), matrix, tracks)
    np.testing.assert_allclose(lab_osim._condyle_width(values, hip, knee), size * .89, atol=1e-7)
    np.testing.assert_allclose(values[v[:, 1] > hip[1]], v[v[:, 1] > hip[1]], atol=1e-8)
    tangent = np.cross(n, [0., 0., 1.])
    moved = atlas._fit_surface("Femur.r", (v + 1.e-6 * tangent, f, n), matrix, tracks)[0]
    np.testing.assert_allclose(np.sum((moved - values) * normals, axis=1), 0., atol=1.e-11)
    tracks["rig_condyles"][0] = 0.
    unchanged = atlas._fit_surface("Femur.r", (v, f, n), matrix, tracks)[0]
    np.testing.assert_allclose(unchanged, v, atol=1.e-8)


def test_replay_prepares_display_once_before_presenting_recording(tmp_path, monkeypatch):
    from pose2sim_pipeline_gui import lab_metrics, lab_replay
    path = tmp_path / "test.mot"
    path.write_text("test\nendheader\ntime tx\n0 0\n", encoding="utf-8")
    data = {"times": np.array([0.])}
    display = object()
    monkeypatch.setattr(lab_replay, "model_identity", lambda *args: ("a", "b"))
    monkeypatch.setattr(lab_replay, "_export_model", lambda *args: data)
    monkeypatch.setattr(lab_metrics, "mot_series", lambda *args: ({}, []))
    monkeypatch.setattr(atlas, "register", lambda record: display if record is data else None)
    result = lab_replay.recording(path, Event())
    assert result.model is data and data["_bone_display"] is display


def test_shoulder_switch_updates_skin_and_bones_on_paused_frame(monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from pose2sim_pipeline_gui.lab_canvas import ModelView

    app = QApplication.instance() or QApplication([])
    view = ModelView()
    poses = np.tile(np.eye(3, 4, dtype="f4"), (2, 2, 1, 1))
    poses[1, :, 0, 3] = .12
    moving = poses.copy()
    moving[1, 1, 1, 3] = .07
    vertices = np.tile(np.eye(3, dtype="f4"), (2, 1, 1))
    native = dict(poses=poses, group=np.array([0, 1]), vertices=vertices)
    detailed = {**native, "vertices": vertices * 1.1}
    native["_bone_display"] = atlas.BoneAtlas(detailed, moving, {})
    native["bone_joint_centers"] = np.zeros((2, 3))
    calls = []
    monkeypatch.setattr(atlas, "register", lambda record: pytest.fail("must reuse the worker result"))
    try:
        view.load(native)
        view.index = 1
        view.zoom = 3.
        centre = view._view_center().copy()
        view._picked_joint = {"right_knee": "RKnee"}
        view.skin = SimpleNamespace(pose=lambda frame, shoulder: calls.append((frame, shoulder)))
        for enabled, shoulder in [(True, True), (True, False), (False, True), (True, True)]:
            view.set_bone_atlas(enabled, shoulder)
            assert view.shoulder_active is (enabled and shoulder)
            assert (view._geometry is native) is (not enabled)
            assert (view._geometry["poses"] is moving) is (enabled and shoulder)
            view._cache_frame()
            np.testing.assert_allclose(view._vertices, lab_osim.world_vertices(view._geometry, 1), atol=1e-6)
            view._skin_frame()
            view._skin_frame()
            np.testing.assert_array_equal(view._view_center(), centre)
            assert view._picked_joint == {"right_knee": "RKnee"} and view.zoom == 3.
        assert calls == [(1, True), (1, False), (1, False), (1, True)]
        view.load({**native, "_bone_display": None})
        assert not view.shoulder_available and not view.shoulder_active and not view.bone_atlas_available
    finally:
        view.close()
        app.processEvents()


def test_pose2sim_template_rigid_motion_coverage_and_fallback(tmp_path, monkeypatch):
    """Use the public unscaled template and synthetic motion only."""
    monkeypatch.chdir(tmp_path)
    pytest.importorskip("opensim")
    spec = find_spec("Pose2Sim")
    if spec is None:
        pytest.skip("Pose2Sim template unavailable")
    template = Path(spec.origin).parent / "OpenSim_Setup" / "Model_Pose2Sim_muscles_flex.osim"
    if not template.is_file():
        pytest.skip("Pose2Sim muscles_flex template unavailable")
    motion = tmp_path / "test.mot"
    motion.write_text(
        "test\ninDegrees=yes\nendheader\ntime arm_flex_r arm_add_r knee_angle_r knee_angle_r_beta pro_sup_r\n"
        "0 0 0 0 0 0\n0.1 100 0 50 50 0\n", encoding="utf-8",
    )
    target = tmp_path / "test.npz"
    lab_osim.export_model(template, motion, target)
    with np.load(target, allow_pickle=False) as raw:
        model = dict(raw)
    saved = {k: v.copy() for k, v in model.items()}
    result = atlas.register(model)
    assert result is not None and set(result.mappings) == set(atlas.load_bones())
    assert model["rig_condyles"].shape == (2, 2) and np.all(model["rig_condyles"] > 0)
    assert len(model["rig_chest"]) == 4891 and len(model["rig_ribs"]) == 2767
    pos = list(model["bone_mesh_names"]).index("hat_ribs_scap.vtp")
    i, j = model["bone_mesh_bounds"][pos]
    cage = model["vertices"][i:j]
    mask = lab_osim._chest_parts(cage)
    assert len(np.unique(cage[mask].reshape(-1, 3), axis=0)) == 2 * (798 + 264)
    g = result.geometry
    assert len(g["vertices"]) == 50819 + 99552
    np.testing.assert_allclose(np.linalg.norm(g["normals"], axis=2), 1, atol=1e-6)
    assert np.all(np.sum(lab_osim._face_normals(g["vertices"]) * g["normals"], axis=2) >= 0)
    np.testing.assert_array_equal(g["poses"][:, :model["poses"].shape[1]], model["poses"])
    assert result.shoulder_poses is not None
    np.testing.assert_array_equal(result.shoulder_poses[:, :-4], g["poses"][:, :-4])
    assert not np.allclose(result.shoulder_poses[1, -4:], g["poses"][1, -4:])
    centres = dict(zip(model["bone_joint_names"], model["bone_joint_centers"]))
    ids = {k: i for i, k in enumerate(model["rig_names"])}
    ankle = atlas._ankle_reference(model, ids, "l", centres["LAnkle"])
    assert ankle[2] < 0
    for key, centre, joint in [("Femur.r", atlas._HIP, "RHip"), ("Tibia.r", atlas._KNEE, "RKnee"),
                               ("Tibia.l", ankle, "LAnkle"),
                               ("Humerus.l", atlas.GH_CENTERS["l"], "LShoulder"),
                               ("Radius.l", atlas._WRIST * [1, 1, -1], "LWrist")]:
        owner, transform = result.mappings[key]
        neutral = transform @ np.r_[centre, 1.]
        motions = model["rig_moves"][:, list(model["rig_names"]).index(owner)]
        np.testing.assert_allclose(motions @ np.r_[neutral, 1.], model[joint], atol=5e-7)
    for key in saved:
        np.testing.assert_array_equal(saved[key], model[key])
    changed = model["bone_mesh_names"].copy()
    changed[pos] = "other.vtp"
    partial = atlas.register({**model, "bone_mesh_names": changed})
    assert len(partial.mappings) == 16 and partial.shoulder_poses is None
    changed[list(changed).index("femur_r.vtp")] = "other.vtp"
    assert atlas.register({**model, "bone_mesh_names": changed}) is None
