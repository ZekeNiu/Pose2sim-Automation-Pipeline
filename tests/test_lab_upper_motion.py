"""Display-only shoulder and posterior sheet constraints."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_atlas import (
    ATLAS, _Girdle, _ShoulderMotion, _shoulder_weights, _source_bones, _thigh_weights,
)
from pose2sim_pipeline_gui.lab_shoulder import shoulder_motion


def test_deltoid_arc_keeps_radius_and_crosses_half_turn_continuously():
    # Check the correction in a moving arm frame, including a crossing of
    # the +/-180 degree quaternion branch and a stationary first pose.
    angles = np.array([0., 90., 179., 180., 181.])
    arm = Rotation.from_euler("y", angles * .3, degrees=True).as_matrix()
    parent = arm @ Rotation.from_euler("z", angles, degrees=True).as_matrix()
    turn = _Girdle._turn(arm, parent)
    radius = np.tile([.05, 0., 0.], (3, 1))
    w = np.array([[0.], [.5], [1.]])
    girdle = _Girdle({}, (), {}, ((slice(None), radius, w, turn),))
    for i, angle in enumerate(angles):
        points = (1 - w) * (radius @ arm[i].T) + w * (radius @ parent[i].T)
        girdle.apply(i, radius, points)
        expected = Rotation.from_euler("z", w[:, 0] * angle, degrees=True).apply(radius)
        np.testing.assert_allclose(points, expected @ arm[i].T, atol=1.e-7)


def test_back_relief_is_local_bounded_and_preserves_attachments():
    ribs = np.array([[x, y, z] for x in (-.1, .1) for y in (1., 1.3) for z in (-.1, .1)])
    original = np.array([[-.093, 1.1, 0.], [-.135, 1.1, 0.], [-.097, 1.1, 0.]])
    points = original.copy()
    sheets = [(slice(None), np.array([1., 1., 0.]))]
    for missing in (None, np.zeros((5, 3))):
        _Girdle._back_relief(missing, points, sheets)
        np.testing.assert_array_equal(points, original)
    _Girdle._back_relief(ribs, points, sheets)
    assert 0. < original[0, 0] - points[0, 0] <= .007
    np.testing.assert_array_equal(points[1:], original[1:])
    np.testing.assert_array_equal(points[:, 1:], original[:, 1:])


@pytest.mark.parametrize("side", ("r", "l"))
@pytest.mark.parametrize("head,parent", (("Scapular spinal", "Scapula"), ("Acromial", "Scapula"),
                                         ("Clavicular", "Clavicle")))
def test_deltoid_origin_is_a_patch_not_a_point(side, head, parent):
    with np.load(ATLAS, allow_pickle=False) as archive:
        atlas = dict(archive)
    key = head + " part of deltoid muscle." + side
    i = list(atlas["keys"]).index(key)
    j = list(atlas["keys"]).index(parent + "." + side)
    first, last = atlas["vertex_bounds"][i]
    xyz = atlas["vertices"][first:last]
    faces = atlas["faces"][slice(*atlas["face_bounds"][i])] - first
    surface = atlas["vertices"][slice(*atlas["vertex_bounds"][j])]
    near = cKDTree(surface).query(xyz)[0] <= .005
    assert near.sum() > (30 if head == "Scapular spinal" else 10)
    bones = ["torso", "humerus_" + side]
    weights = np.zeros((len(xyz), 2), np.float32)
    weights[:, 0] = 1.
    rows = _shoulder_weights(atlas, {key: i}, np.full(len(xyz), i), weights, xyz, bones,
                             np.ones_like(weights, bool))
    assert len(rows) == 1
    np.testing.assert_allclose(weights[near, 0], 1.)
    sign = 1 if side == "r" else -1
    neutral = np.tile(np.eye(3, 4), (2, 1, 1))
    gh = neutral[1, :, 3] = np.array([-.05, 1.38, sign * .16])
    bounds = np.array([[[-.16, 1.10, -.15], [.02, 1.42, .15]],
                       [gh - [.03, .30, .03], gh + [.03, .02, .03]]])
    moves = neutral[None].copy()
    rot = Rotation.from_euler("z", 140., degrees=True).as_matrix()
    moves[0, 1] = np.column_stack((rot, gh - rot @ gh))
    tracks = dict(rig_names=bones, rig_neutral=neutral, rig_bounds=bounds, rig_moves=moves)
    fitted = xyz.copy()
    girdle = _Girdle.prepare(tracks, atlas, np.array([i]), xyz, fitted, weights, rows)
    patch = _ShoulderMotion.prepare(rows, weights, fitted, faces, girdle)
    motion, quality = shoulder_motion(tracks)
    assert quality[side]["usable"]
    expected = motion[parent.lower() + "_" + side][0]
    arm = fitted @ rot.T + moves[0, 1, :, 3]
    for enabled in (True, False):
        posed = arm.copy()
        if enabled:
            girdle.apply(0, fitted, posed)
        patch.apply(moves[0], posed, np.zeros_like(posed))
        target = fitted @ expected[:, :3].T + expected[:, 3] if enabled else fitted
        np.testing.assert_allclose(posed[near], target[near], atol=2.e-6)
        np.testing.assert_allclose(posed[xyz[:, 1].argmin()], arm[xyz[:, 1].argmin()], atol=2.e-6)


def test_gluteus_maximus_keeps_medial_border_on_pelvis_and_lateral_insertion_on_thigh():
    with np.load(ATLAS, allow_pickle=False) as archive:
        atlas = dict(archive)
    src = _source_bones(atlas)
    bones = list(src)
    sacrum = cKDTree(np.vstack([atlas["vertices"][slice(*atlas["vertex_bounds"][list(atlas["keys"]).index(key)])]
                               for key in ("Sacrum", "Coccyx")]))
    for side in ("r", "l"):
        i = list(atlas["keys"]).index("Gluteus maximus muscle." + side)
        xyz = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
        femur = "femur_" + side
        weights = np.zeros((len(xyz), len(src)), np.float32)
        _thigh_weights(atlas, np.asarray([i]), weights, xyz, bones, src)
        inner = sacrum.query(xyz)[0] <= .005
        outer = cKDTree(src[femur]).query(xyz)[0] <= .005
        assert inner.sum() >= 20 and outer.sum() >= 5
        assert weights[inner, bones.index("pelvis")].min() > .85
        assert weights[outer, bones.index(femur)].min() > .90
        np.testing.assert_allclose(weights.sum(axis=1), 1.)
