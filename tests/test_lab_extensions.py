"""Synthetic tests for optional elbow replay and offline reference audits."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pose2sim_pipeline_gui.lab_extensions import (
    ARM26_HASH, ULNA_HASH, Candidate, Cylinder, ElbowRegistration, _basis, _elbow_consistent,
    _elbow_tracks, _merge_elbows, append_elbows, load_auxiliary, register_elbow, register_transversus,
    world_path,
)
from pose2sim_pipeline_gui.mot import MotData
from scripts.audit_muscle_extensions import (
    actuators, crossings, radial_clearance, replay, sample_trial, sliding_terms, trunk_variants,
)


def test_axial_vector_under_mirroring():
    reflection = np.diag([1, 1, -1])
    axis = np.array([0.2, 0.03, 1])
    shoulder = np.array([-0.01, 0.30, 0.02])
    right = _basis(shoulder, axis, "r")
    left = _basis(reflection @ shoulder, -reflection @ axis, "l")
    np.testing.assert_allclose(left, reflection @ right)
    np.testing.assert_allclose(right.T @ right, np.eye(3), atol=1e-14)
    assert np.linalg.det(left) == pytest.approx(-1)
    with pytest.raises(ValueError):
        _basis(axis, axis, "r")


def test_unknown_reference_version_never_registered(tmp_path):
    path = tmp_path / "unknown.osim"
    path.write_text("unverified")
    with pytest.raises(ValueError, match="版本不匹配"):
        register_elbow(path, path, "r", tmp_path)
    with pytest.raises(ValueError, match="版本不匹配"):
        register_transversus(path, path, "l")
    with pytest.raises(ValueError, match="侧别"):
        register_transversus(path, path, "both")


def test_missing_or_unrelated_exports_are_unchanged(tmp_path):
    for arrays in ({}, {"anatomy_keys": np.array(["recfem_l"])}):
        before = arrays.copy()
        append_elbows(arrays, tmp_path / "missing.osim", [], {"time": 0}, np.array([[1.]]))
        assert arrays == before


def test_elbow_changes_sorted_by_flexion_with_neutral_and_repeated_angles():
    angles = [1., .5, .5]
    assert _elbow_consistent(angles, [185., 190., 190.], 200., -1, 25.)
    assert _elbow_consistent(angles, [215., 210., 210.], 200., 1, 25.)
    # Reversed muscle action, unequal repeats, implausible travel and missing values.
    for bad in ([201., 190., 190.], [185., 190., 191.], [120., 190., 190.], [185., 190., np.nan]):
        assert not _elbow_consistent(angles, bad, 200., -1, 25.)
    assert not _elbow_consistent(angles, [185., 190., 190.], 180., -1, 25.)


def test_trunk_challenges_both_endpoints_without_changing_base_geometry():
    wrap = Cylinder("lumbar2", np.zeros(3), np.eye(3), .05, .1, "x")
    points = np.array([[.06, .0, .0], [.08, .02, .0]])
    path = Candidate("ext_TR2_r", ("lumbar2", "Abdomen"), points.copy(), wrap)
    variants = {v.name.removeprefix(path.name + "_"): v for v in trunk_variants(path)}
    center = variants["radius_plus_center_plus"]
    insertion = variants["radius_plus_insertion_minus"]
    assert center.wrap.radius == insertion.wrap.radius == pytest.approx(.0525)
    assert radial_clearance(center) == pytest.approx(5.5)
    np.testing.assert_array_equal(center.points, points)
    np.testing.assert_allclose(insertion.points[-1], [.078, .02, 0])
    np.testing.assert_array_equal(insertion.wrap.center, np.zeros(3))
    np.testing.assert_array_equal(path.points, points)
    assert radial_clearance(path) == pytest.approx(10)


def test_contacts_explain_difference_from_endpoint_only_moment():
    # A circular arc in xy joined to straight lines inclined out of the plane.
    # Both contacts slide parallel to the cylinder axis as q changes.
    points = np.array([[1, -2, -1], [1, 0, 0], [0, 1, 0], [-1, 1, 2]], float)
    velocities = np.array([[0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 3]], float)
    terms = sliding_terms(points, velocities, np.zeros(3), np.array([0., 0., 1.]), 1)

    def length(q):
        a, b, c, d = points + q * velocities
        return np.linalg.norm(b - a) + np.hypot(np.pi / 2, c[2] - b[2]) + np.linalg.norm(d - c)

    h = 1e-5
    moment = -1000 * (length(h) - length(-h)) / (2 * h)
    assert terms["contact_mm"][0] == pytest.approx(1000 / np.sqrt(5))
    assert terms["contact_mm"][1] == pytest.approx(-2000 / np.sqrt(5))
    assert terms["endpoint_mm"] - sum(terms["contact_mm"]) == pytest.approx(moment)
    assert terms["reconstructed_mm"] == pytest.approx(1000 * length(0))


def test_shared_tendon_only_binds_nearby_heads_on_the_correct_side():
    from pose2sim_pipeline_gui.lab_atlas import _attachment_weights

    keys = np.array(["Long head of biceps brachii.r", "Short head of biceps brachii.r",
                     "Long head of biceps brachii.l", "Radius.r"])
    atlas = {
        "keys": keys, "vertex_bounds": np.array([[0, 1], [1, 2], [2, 3], [3, 6]]),
        "attachment_keys": ["Biceps brachii muscle.er"], "attachment_bones": ["Radius.r"],
        "attachment_centers": [[0., 0., 0.]],
    }
    points = np.array([[0., 0., 0.], [0., .065, 0.], [0., 0., 0.]])
    weights = np.tile([1., 0.], (3, 1))
    _attachment_weights(atlas, np.arange(3), weights, points, ["humerus_r", "radius_r"],
                        np.ones_like(weights, bool), shared_insertions=True)
    np.testing.assert_allclose(weights, [[0., 1.], [1., 0.], [1., 0.]])


def test_shoulder_blend_monotonic_and_preserves_forearm_weight():
    from pose2sim_pipeline_gui.lab_atlas import _attachment_weights

    points = np.array([[0., h, 0.] for h in (.3, .2, .1, .0)])
    atlas = {
        "keys": np.array(["Long head of triceps brachii.r", "Humerus.r"]),
        "vertex_bounds": np.array([[0, 4], [4, 8]]), "vertices": np.tile(points, (2, 1)),
        "attachment_keys": [], "attachment_bones": [], "attachment_centers": [],
    }
    weights = np.array([[.5, .5, 0], [.1, .9, 0], [.6, .3, .1], [0., .1, .9]])
    _attachment_weights(atlas, np.arange(1), weights, points, ["torso", "humerus_r", "ulna_r"],
                        np.ones_like(weights, bool), shared_insertions=True)
    assert (np.diff(weights[:, 0]) < 0).all()
    np.testing.assert_allclose(weights[:, 2], [0., 0., .1, .9])
    np.testing.assert_allclose(weights.sum(axis=1), 1)


def test_intersection_distance_measured_along_path_from_nearer_end():
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
    pts = np.array([[0.2, 0.2, -3], [0.2, 0.2, 1], [2.2, 0.2, 1], [2.2, 0.2, -1]])
    assert crossings(pts, tri) == pytest.approx([3])
    assert crossings(pts[::-1], tri) == pytest.approx([3])
    assert crossings(pts + 3, tri).size == 0


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    osim = pytest.importorskip("opensim")
    model = osim.Model()
    zero = osim.Vec3(0)
    upper = osim.Body("upper", 1.0, zero, osim.Inertia(1, 1, 1))
    lower = osim.Body("lower", 1.0, zero, osim.Inertia(1, 1, 1))
    shoulder = osim.WeldJoint("base", model.getGround(), osim.Vec3(.1, .8, .3), zero, upper, zero, zero)
    joint = osim.PinJoint("elbow", upper, osim.Vec3(0, -.3, 0), zero, lower, zero, zero)
    joint.updCoordinate().setName("flex")
    for body in (upper, lower):
        model.addBody(body)
    for j in (shoulder, joint):
        model.addJoint(j)
    model.addForce(osim.CoordinateActuator("flex"))
    model.finalizeConnections()
    model_path = tmp_path / "test.osim"
    model.printToXML(str(model_path))
    wrap = Cylinder("upper", np.array([0, -.3, 0]), np.eye(3), .016, .05, "x")
    path = Candidate("ext_test_r", ("upper", "lower"), np.array([[.002, -.15, 0], [.001, -.03, 0]]), wrap)
    return model_path, path


def test_isolated_model_uses_arc_and_leaves_source_unchanged(trial):
    file, path = trial
    before = file.read_bytes()
    model = load_auxiliary(file, (path,))
    state = model.initSystem()
    q = model.getCoordinateSet().get("flex")
    act, = actuators(model, (path,))
    assert not act.get_appliesForce()
    assert model.getForceSet().getSize() == 1
    model.realizePosition(state)
    pts = world_path(act, state)
    assert len(pts) >= 4
    np.testing.assert_allclose(pts[0], [.102, .65, .3])
    np.testing.assert_allclose(pts[-1], [.101, .47, .3])
    np.testing.assert_allclose(np.linalg.norm(pts[1:-1, :2] - [.1, .5], axis=1), .016)
    assert act.computeMomentArm(state, q) == pytest.approx(.016)
    assert act.getLength(state) > np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
    q.setValue(state, np.deg2rad(90.), False)
    model.realizePosition(state)
    assert len(world_path(act, state)) == 2
    assert file.read_bytes() == before


def test_motion_worker_preserves_original_ragged_paths_and_neutral_offsets(trial, monkeypatch):
    from pose2sim_pipeline_gui import lab_anatomy as anatomy

    file, path = trial
    file.write_text(file.read_text().replace("flex", "elbow_flex_r"))
    before = file.read_bytes()
    path = replace(path, name="ext_BRA_r")
    registration = ElbowRegistration((path,), np.array([0., 0., 1.]), np.zeros(3), 1., 1., 0., 0., 0.)
    fields = {"time": 0, "elbow_flex_r": 1}
    values = np.array([[2., 0.], [2.2, np.pi / 2]])
    # A real trial must match the supported model before a reference is offered.
    assert not _elbow_tracks(file, {"r": registration}, fields, values)
    # Supply the known neutral pose only for this small synthetic hinge fixture.
    def hinge_rest(model, state, osim):
        pose = osim.State(state)
        model.realizePosition(pose)
        return pose

    monkeypatch.setattr(anatomy, "neutral_state", hinge_rest)
    extra = _elbow_tracks(file, {"r": registration}, fields, values)
    assert file.read_bytes() == before
    np.testing.assert_allclose(extra["anatomy_length_mm"], [[184.512776, 151.608047]])
    np.testing.assert_allclose(extra["anatomy_neutral_length_mm"], [184.512776])
    original = np.eye(3, dtype=np.float32)
    arrays = anatomy._pack_paths(
        [("recfem_l", None, None, [200., 210.], [original, original[:2]])],
        {"recfem_l": 0.}, {"recfem_l": (220., original[:2])}, ["version", "model", "motion"],
    )
    _merge_elbows(arrays, extra)
    assert list(arrays["anatomy_source"]) == ["version", "model", "motion"]
    assert list(arrays["anatomy_elbow_source"]) == [ARM26_HASH, ULNA_HASH]
    assert arrays["anatomy_bounds"][1, 0, 0] == 5
    assert arrays["anatomy_neutral_bounds"][1, 0] == 2
    assert arrays["anatomy_bounds"][-1, -1, 1] == len(arrays["anatomy_points"])
    assert arrays["anatomy_neutral_bounds"][-1, 1] == len(arrays["anatomy_neutral_points"])
    np.testing.assert_array_equal(anatomy.path_points(arrays, "recfem_l", 1), original[:2])
    np.testing.assert_array_equal(anatomy.path_points(arrays, "ext_BRA_r", 0), extra["anatomy_neutral_points"])
    assert len(anatomy.path_points(arrays, "ext_BRA_r", 1)) == 2
    assert [unit.key for unit in anatomy.available(arrays)] == ["recfem_l", "ext_BRA_r"]


def test_invalid_surface_rejected_before_opensim(trial):
    file, path = trial
    with pytest.raises(ValueError, match="互不重复"):
        load_auxiliary(file, (path, path))
    for radius in (float("nan"), -1, 0):
        invalid = replace(path, wrap=replace(path.wrap, radius=radius))
        with pytest.raises(ValueError, match="无效"):
            load_auxiliary(file, (invalid,))
    assert radial_clearance(path) > 0
    assert radial_clearance(replace(path, wrap=replace(path.wrap, radius=.18))) < 0


@pytest.mark.parametrize("in_degrees", [True, False])
def test_archive_keeps_world_points_native_lengths_and_real_times(trial, in_degrees):
    file, path = trial
    mot = file.with_suffix(".mot")
    mot.write_text("test-input")
    samples = [0, 90 if in_degrees else np.pi / 2]
    data = MotData(mot, in_degrees, pd.DataFrame({"time": [3, 3.2], "flex": samples}))
    sample_trial(file, mot, data, (path,), file.parent)
    with np.load(file.with_suffix(".extensions.npz"), allow_pickle=False) as archive:
        np.testing.assert_allclose(archive["times"], [3, 3.2])
        np.testing.assert_allclose(archive[path.name + "_mm"], [184.512776, 151.608047])
        assert np.isnan(archive[path.name][1, 2:]).all()
        assert archive["research_only"].item()
    model = load_auxiliary(file, (path,))
    data.frame["time"] = [3., 3.]
    with pytest.raises(ValueError, match="无效运动数据"):
        list(replay(model, model.initSystem(), data))
