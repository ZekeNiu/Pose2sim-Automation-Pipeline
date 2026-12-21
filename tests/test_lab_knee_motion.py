"""Exercise both the footprint and the proximal transition at a flexed knee."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_atlas import ATLAS, _knee_anchors, _ShoulderMotion, _source_bones, _thigh_weights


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
