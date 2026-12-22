"""Exercise both the footprint and the proximal transition at a flexed knee."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_atlas import (
    ATLAS, _calf_anchors, _knee_anchors, _ShoulderMotion, _source_bones, _thigh_motion, _thigh_weights,
)
from pose2sim_pipeline_gui.lab_bone_atlas import load_bones
from pose2sim_pipeline_gui.lab_femur import _field, FemurRelief


@pytest.mark.parametrize("side", ["r", "l"])
@pytest.mark.parametrize("name", ["Plantaris muscle", "Medial head of gastrocnemius",
                                  "Lateral head of gastrocnemius"])
def test_posterior_origin_uses_fitted_femur_and_free_calf_follows_shin(side, name):
    with np.load(ATLAS, allow_pickle=False) as archive:
        atlas = dict(archive)
    i = list(atlas["keys"]).index(f"{name}.{side}")
    lo, hi = atlas["vertex_bounds"][i]
    xyz = atlas["vertices"][lo:hi]
    faces = atlas["faces"][slice(*atlas["face_bounds"][i])] - lo
    bones = ["pelvis", "femur_" + side, "tibia_" + side]
    weights = np.zeros((len(xyz), len(bones)), np.float32)
    rows = _thigh_weights(atlas, np.array([i]), weights, xyz, bones, _source_bones(atlas))
    fixed, free = weights[:, 1] == 1., weights[:, 1] == 0.
    assert fixed.sum() > 2 and free.any()
    # A constant vector field isolates the static registration from rotation.
    field = np.zeros((3, 6, 6, 6), np.float32)
    field[0] = -.003
    support = FemurRelief(1, np.arange(len(xyz)), np.ones((len(xyz), 1), "f4"),
                          np.full(3, -1.), .5, field)
    fitted = xyz.copy()
    anchors = _calf_anchors(rows, bones, fitted, weights, (support,))
    np.testing.assert_allclose(fitted[fixed, 0] - xyz[fixed, 0], -.003, atol=1e-7)
    np.testing.assert_array_equal(fitted[free], xyz[free])
    motion = _ShoulderMotion.prepare(rows, weights, fitted, faces, anchors=anchors, supports=(support,))
    transforms = np.tile(np.eye(3, 4), (3, 1, 1))
    rot = Rotation.from_euler("zy", [131., 15.], degrees=True).as_matrix()
    center = fitted[fixed].mean(axis=0)
    transforms[1] = np.column_stack((rot, center - rot @ center))
    moved = fitted.copy()
    motion.apply(transforms, moved, np.zeros_like(moved))
    expected = (fitted[fixed] - center) @ rot.T + center
    np.testing.assert_allclose(moved[fixed], expected, atol=2e-6)
    # The field is expressed in femur coordinates. Only its rotated
    # displacement, never the rotation of the origin, reaches free points.
    np.testing.assert_allclose(moved[free], fitted[free] - .003 * rot[:, 0], atol=1e-7)


@pytest.mark.parametrize("side", ["r", "l"])
@pytest.mark.parametrize("name", ["Rectus femoris muscle", "Iliotibial tract"])
def test_distal_footprint_rotates_with_tibia(side, name):
    with np.load(ATLAS, allow_pickle=False) as archive:
        atlas = dict(archive)
    index = list(atlas["keys"]).index(f"{name}.{side}")
    start, stop = atlas["vertex_bounds"][index]
    faces = atlas["faces"][slice(*atlas["face_bounds"][index])] - start
    xyz = atlas["vertices"][start:stop].copy()
    bones = ["pelvis", "femur_" + side, "tibia_" + side, "patella_" + side]
    weights = np.zeros((len(xyz), len(bones)), np.float32)
    rows = _thigh_weights(atlas, np.array([index]), weights, xyz, bones, _source_bones(atlas))
    distal = weights[:, 2] > .99999
    assert distal.sum() >= 4
    fitted = xyz * np.array([1.05, .89, .97], np.float32)
    original = fitted.copy()
    anchors = _knee_anchors(rows, bones, fitted)
    motion = _ShoulderMotion.prepare(rows, weights, fitted, faces, anchors=anchors)
    assert motion is not None
    transforms = np.tile(np.eye(3, 4), (4, 1, 1))
    center = fitted[distal].mean(0) + [0., .065, 0.]
    for target, angle in [(2, 135.), (3, 63.)]:
        rot = Rotation.from_euler("z", angle, degrees=True).as_matrix()
        transforms[target] = np.column_stack((rot, center - rot @ center))
    moved, normals = fitted.copy(), np.zeros_like(fitted)
    motion.apply(transforms, moved, normals)
    expected = fitted[distal] @ transforms[2, :, :3].T + transforms[2, :, 3]
    np.testing.assert_allclose(moved[distal], expected, atol=2e-6)
    above = fitted[:, 1] > center[1] + .22
    assert above.any() and np.isfinite(normals).all()
    np.testing.assert_array_equal(moved[above], fitted[above])
    np.testing.assert_array_equal(fitted, original)
    transforms[:] = transforms[2]
    rigid = fitted.copy()
    motion.apply(transforms, rigid, normals)
    np.testing.assert_array_equal(rigid, fitted)


@pytest.mark.parametrize("side", ["r", "l"])
def test_femur_support_rotates_with_fitted_bone_and_preserves_fixed_vertices(side):
    vertices, faces, _ = load_bones()["Femur." + side]
    vertices = vertices * [1.1, .88, 1.03]
    origin, step, field = _field(vertices, faces)
    assert np.isfinite(field).all()
    # Exercise a point in the interior and a protected duplicate at the
    # exact same location, plus an outside point and an unrelated sheet.
    size = np.linalg.norm(field, axis=0)
    index = np.unravel_index(size.argmax(), size.shape)
    ref = origin + step * np.array(index)
    p = np.array([ref, ref, vertices.min(0) - .1, ref])
    support = FemurRelief(1, np.arange(3), np.array([[1], [0], [1]]), origin, step, field)
    moves = np.tile(np.eye(3, 4), (2, 1, 1))
    moved = p.copy()
    support.apply(moves, moved)
    assert .001 < np.linalg.norm(moved[0] - p[0]) < .035
    np.testing.assert_array_equal(moved[1:], p[1:])
    rot = Rotation.from_euler("xyz", [125., 41., -18.], degrees=True).as_matrix()
    translation = [.7, -.38, .52]
    moves[1] = np.column_stack((rot, translation))
    world = p @ rot.T + translation
    support.apply(moves, world)
    np.testing.assert_allclose(world, moved @ rot.T + translation, atol=1.e-7)
    assert _field(np.zeros_like(vertices), faces) is None


def test_thigh_motion_only_redistributes_partial_weights_after_fitting():
    with np.load(ATLAS, allow_pickle=False) as archive:
        atlas = dict(archive)
    src = _source_bones(atlas)
    bones = list(src)
    keys = ["Gluteus maximus muscle.l", "Long head of biceps femoris.r",
            "Tensor fasciae latae.r", "Iliotibial tract.l"]
    ids = np.array([list(atlas["keys"]).index(key) for key in keys])
    pieces = [atlas["vertices"][slice(*atlas["vertex_bounds"][i])] for i in ids]
    xyz = np.concatenate(pieces)
    weights = np.zeros((len(xyz), len(bones)), np.float32)
    rows = _thigh_weights(atlas, ids, weights, xyz, bones, src)
    original = weights.copy()
    offsets = _thigh_motion(atlas, ids, bones, weights)
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=2.e-7)
    assert np.all(weights >= 0)
    rigid = original.max(axis=1) == 1
    assert rigid.any()
    np.testing.assert_array_equal(weights[rigid], original[rigid])
    assert len(offsets) == 2
    for part, carrier, target, anchor in rows:
        delta = offsets[part.start, target]
        w = weights[part, target]
        assert np.all((delta >= 0) & (delta <= w)) and np.any((delta > 0) & (delta < w))
        np.testing.assert_array_equal(delta[w == 1], w[w == 1])
