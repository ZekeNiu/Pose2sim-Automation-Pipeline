"""A broad deltoid origin must stay on the scapula over the full ridge."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_atlas import (
    ATLAS, _Girdle, _ShoulderMotion, _shoulder_weights, _source_bones, _thigh_weights,
)
from pose2sim_pipeline_gui.lab_shoulder import shoulder_motion


@pytest.mark.parametrize("side", ("r", "l"))
def test_deltoid_origin_is_a_patch_not_a_point(side):
    with np.load(ATLAS, allow_pickle=False) as archive:
        atlas = dict(archive)
    key = "Scapular spinal part of deltoid muscle." + side
    i = list(atlas["keys"]).index(key)
    j = list(atlas["keys"]).index("Scapula." + side)
    first, last = atlas["vertex_bounds"][i]
    xyz = atlas["vertices"][first:last]
    faces = atlas["faces"][slice(*atlas["face_bounds"][i])] - first
    scapula = atlas["vertices"][slice(*atlas["vertex_bounds"][j])]
    near = cKDTree(scapula).query(xyz)[0] <= .005
    assert near.sum() > 30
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
    expected = motion["scapula_" + side][0]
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
