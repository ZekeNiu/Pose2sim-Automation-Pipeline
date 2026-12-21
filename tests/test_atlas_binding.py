"""Shoulder motion uses each muscle's attachment and the frame of its belly."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_atlas import (
    ATLAS, _ShoulderMotion, _candidates, _operators, _pose, _pose_block, _quaternions, _shoulder_weights,
)


def _patch(name, points, faces, side="r", origin=None):
    """Synthetic shoulder at zero, a 300 mm shaft along the negative Y axis."""
    points = np.asarray(points, np.float32)
    shaft = np.zeros((31, 3), np.float32)
    shaft[:, 1] = np.linspace(0, -.30, 31)
    bones = ["torso", "humerus_r", "humerus_l"]
    atlas = dict(
        keys=np.array(["Humerus." + side]), vertices=shaft, vertex_bounds=[[0, len(shaft)]],
        attachment_keys=[name + ".o" + side] if origin is not None else [],
        attachment_centers=[origin] if origin is not None else [],
    )
    # Deliberately uninformative and inconsistent initial proximity weights.
    j = bones.index("humerus_" + side)
    weights = np.zeros((len(points), len(bones)), np.float32)
    weights[:, 0] = np.arange(len(points)) % 2
    weights[:, j] = 1 - weights[:, 0]
    rows = _shoulder_weights(atlas, {name + "." + side: 0}, np.zeros(len(points), int), weights,
                             points, bones, np.ones_like(weights, bool))
    assert len(rows) == 1
    np.testing.assert_allclose(weights.sum(1), 1)
    patch = _ShoulderMotion.prepare(rows, weights, points, np.asarray(faces, int))
    operator = _operators(weights)
    directions = np.tile(np.array([0., 0., 1.], np.float32), (len(points), 1))

    def pose(degrees, offset=(0, 0, 0)):
        moves = np.zeros((len(bones), 3, 4), np.float32)
        moves[:, :, :3] = np.eye(3)
        moves[:, :, 3] = offset
        moves[j, :, :3] = Rotation.from_euler("z", degrees, degrees=True).as_matrix()
        # An unrelated contralateral movement must have no influence.
        moves[3 - j, :, 3] += 2.
        q = _quaternions(moves[None], bones)[0]
        xyz, normals = _pose(operator @ q, points, directions)
        patch.apply(moves, xyz, normals)
        np.testing.assert_allclose(np.linalg.norm(normals, axis=1), 1, atol=2e-6)
        return xyz, moves[j]

    return pose


@pytest.mark.parametrize("side", ["l", "r"])
def test_overhead_elbow_extensor_origin_follows_torso_belly_stays_with_humerus(side):
    p = np.array([[-.02, -.02, 0], [-.04, -.08, 0], [-.03, -.16, 0], [-.02, -.24, 0]])
    pose = _patch("Long head of triceps brachii", p, [[0, 1, 2], [1, 2, 3]], side, p[0])
    offset = [.4, 1.2, .1]
    for angle in (0., 75., 125., 165., 180., -100.):
        xyz, motion = pose(angle, offset)
        np.testing.assert_allclose(xyz[0], p[0] + offset, atol=2e-7)
        np.testing.assert_allclose(xyz[2:], p[2:] @ motion[:, :3].T + offset, atol=2e-7)
    np.testing.assert_allclose(pose(0.)[0], p, atol=1e-7)


def test_latissimus_insertion_follows_arm_across_disconnected_sheets_without_pulling_back():
    # Two neighbouring sheets share the same attachment zone and have
    # deliberately opposite initial nearest-bone assignments.
    p = np.array([[0., -.06, 0.], [-.06, -.11, .01], [-.09, -.27, 0.]])
    p = np.vstack((p, p))
    pose = _patch("Latissimus dorsi muscle", p, [[0, 1, 2], [3, 4, 5]])
    for angle in (0., 80., 145., 179.):
        xyz, motion = pose(angle)
        np.testing.assert_allclose(xyz[0], motion[:, :3] @ p[0], atol=2e-7)
        np.testing.assert_allclose(xyz[2], p[2], atol=2e-7)
        np.testing.assert_allclose(xyz[:3], xyz[3:], atol=2e-7)
    # Seeking and changing the common frame translation cannot change the shape.
    np.testing.assert_allclose(pose(145., (1., .3, .5))[0], pose(145.)[0] + [1., .3, .5], atol=3e-7)


def test_packaged_atlas_resolves_ipsilateral_shoulder_attachments():
    with np.load(ATLAS, allow_pickle=False) as data:
        atlas = dict(data)
    bones = ["torso", "humerus_r", "humerus_l"]
    ids = np.flatnonzero(atlas["kinds"] != "bone")
    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    starts = np.repeat(ids, counts)
    xyz = np.concatenate([atlas["vertices"][slice(*atlas["vertex_bounds"][i])] for i in ids])
    candidates = [_candidates(*(atlas[k][i] for k in ("names_en", "regions", "sides"))) for i in ids]
    allowed = np.repeat([[b in chain for b in bones] for chain in candidates], counts, axis=0)
    weights = np.zeros_like(allowed, dtype=np.float32)
    weights[:, 0] = 1.
    names = {atlas["keys"][i]: i for i in ids}
    rows = _shoulder_weights(atlas, names, starts, weights, xyz, bones, allowed)
    bound = set()
    for part, carrier, target, anchor in rows:
        i = starts[anchor]
        bound.add(atlas["keys"][i])
        assert np.all(starts[part] == i)
        assert set((bones[carrier], bones[target])) == {"torso", "humerus_" + atlas["sides"][i]}
        assert weights[anchor, target] == pytest.approx(1.)
        assert weights[part, carrier].max() > .95
        np.testing.assert_allclose(weights[part].sum(1), 1., atol=1e-6)
    expected = {atlas["keys"][i] for i, chain in zip(ids, candidates)
                if "torso" in chain and any(b.startswith("humerus_") for b in chain)}
    assert bound == expected
    assert all(name + "." + side in bound for side in "rl" for name in (
        "Latissimus dorsi muscle", "Long head of triceps brachii", "Scapular spinal part of deltoid muscle",
    ))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_tiled_rotation_preserves_precision_and_gl_layout(dtype):
    rng = np.random.default_rng(792)
    q = rng.normal(size=(2 * 8192 + 19, 8)).astype(dtype)
    xyz = np.asfortranarray(rng.normal(size=(len(q), 3)), dtype=dtype)
    normals = rng.normal(size=xyz.shape).astype(dtype)
    for actual, expected in zip(_pose(q, xyz, normals), _pose_block(q, xyz, normals), strict=True):
        assert actual.flags.c_contiguous and actual.dtype == dtype
        np.testing.assert_array_equal(actual, expected)
