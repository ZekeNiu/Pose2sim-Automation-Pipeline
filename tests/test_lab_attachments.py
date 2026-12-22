"""Material patches in the distributed atlas, exercised without a saved motion."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_atlas import (
    ATLAS, _ShoulderMotion, _forearm_motion, _forearm_weights, _operators,
    _pose, _quaternions, _source_bones, _thigh_weights,
)
from pose2sim_pipeline_gui.lab_tissue import limb_patches


@pytest.fixture(scope="module")
def atlas():
    with np.load(ATLAS, allow_pickle=False) as package:
        return dict(package)


@pytest.mark.parametrize("side", ["r", "l"])
@pytest.mark.parametrize("name", [
    "Brachioradialis muscle", "Extensor carpi radialis longus",
    "Extensor carpi radialis brevis", "Extensor digitorum", "Flexor carpi radialis",
])
def test_rotating_forearm_cannot_lift_an_epicondylar_footprint(atlas, side, name):
    i = list(atlas["keys"]).index(name + "." + side)
    ids = np.array([i])
    lo, hi = atlas["vertex_bounds"][i]
    q = atlas["vertices"][lo:hi]
    faces = atlas["faces"][slice(*atlas["face_bounds"][i])] - lo
    bones = [body + "_" + side for body in ("humerus", "radius", "hand")]
    w = np.zeros((len(q), len(bones)), np.float32)
    rows = _forearm_weights(atlas, ids, w, q, bones, _source_bones(atlas))
    before = w.copy()
    patches = limb_patches(atlas, ids, q, w, bones)
    role, parent, core = patches[i][0]
    assert role == "o" and parent == "Humerus." + side and len(core) >= 3
    tip = q[:, 1].argmax()
    assert tip in core
    np.testing.assert_array_equal(w[core, 0], 1.)
    distal = q[:, 1] < q[:, 1].min()+.035
    np.testing.assert_array_equal(w[distal], before[distal])
    np.testing.assert_allclose(w.sum(axis=1), 1., atol=1.e-6)
    assert np.any((w[:, 0] > .1) & (w[:, 0] < .9))

    x = q * np.array([.87, 1.11, .96], np.float32)
    motion = _ShoulderMotion.prepare(rows, w, x, faces, offsets=_forearm_motion(rows, w))
    operators = _operators(w)
    poses = np.tile(np.eye(3, 4), (3, len(bones), 1, 1))
    poses[:, :, :, :3] = Rotation.from_euler("xyz", [.2, -.6, .3]).as_matrix()
    poses[:, :, :, 3] = [.31, -.11, 1.21]
    for sample, angle in zip(poses[1:], (1.4, -1.35)):
        turn = Rotation.from_euler("zy", [1.8, angle]).as_matrix()
        sample[1:, :, :3] = sample[0, :, :3] @ turn
        sample[1:, :, 3] += (sample[0, :, :3] - sample[1, :, :3]) @ x[tip]
    for transform, pose in zip(_quaternions(poses, bones), poses):
        p, normals = _pose(operators @ transform, x, np.zeros_like(x))
        motion.apply(pose, p, normals)
        np.testing.assert_allclose(p[core], x[core] @ pose[0, :, :3].T + pose[0, :, 3], atol=2.e-6)
        np.testing.assert_allclose(p[distal], x[distal] @ pose[1, :, :3].T + pose[1, :, 3], atol=2.e-6)


@pytest.mark.parametrize("side", ["r", "l"])
def test_long_humeral_origin_preserves_distal_triceps_on_ulna(atlas, side):
    i = list(atlas["keys"]).index("Medial head of triceps brachii." + side)
    ids = np.array([i])
    x = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
    bones = ["humerus_" + side, "ulna_" + side]
    w = np.zeros((len(x), len(bones)), np.float32)
    w[:, 1] = 1.
    _forearm_weights(atlas, ids, w, x, bones, _source_bones(atlas))
    before = w.copy()
    patches = limb_patches(atlas, ids, x, w, bones)
    role, parent, core = patches[i][0]
    assert role == "o" and parent == "Humerus." + side
    assert len(core) > 1 and np.all(before[core, 0] > .99)
    label = list(atlas["attachment_keys"]).index("Triceps brachii muscle.e" + side)
    near = np.linalg.norm(x-atlas["attachment_centers"][label], axis=1) < .008
    assert near.any() and np.all(before[near, 1] > .95)
    np.testing.assert_array_equal(w[near], before[near])


@pytest.mark.parametrize("side", ["r", "l"])
def test_adductor_anchors_along_the_femur_without_pinning_its_centroid(atlas, side):
    i = list(atlas["keys"]).index("Adductor magnus." + side)
    ids = np.array([i])
    q = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
    bones = ["pelvis", "femur_" + side, "tibia_" + side]
    weights = np.zeros((len(q), len(bones)), np.float32)
    _thigh_weights(atlas, ids, weights, q, bones, _source_bones(atlas))
    patches = limb_patches(atlas, ids, q, weights, bones)
    role, parent, core = patches[i][0]
    assert role == "e" and parent == "Femur." + side
    assert np.ptp(q[core, 1]) > .25
    np.testing.assert_array_equal(weights[core, 1], 1.)
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1.e-6)
    for code in ("o", "e"):
        label = list(atlas["attachment_keys"]).index("Adductor magnus." + code + side)
        point = atlas["attachment_centers"][label]
        closest = np.argmin(np.linalg.norm(q-point, axis=1))
        assert closest not in core
        if code == "o":
            assert weights[closest, 0] == 1.
