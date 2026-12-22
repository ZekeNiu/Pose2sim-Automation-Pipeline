"""Rigid closure, common-frame invariance and soft-tissue attachment tests."""
from itertools import product

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_atlas import (
    ATLAS, _Girdle, _forearm_weights, _markers, _source_bones, _thigh_weights, make_fitter,
)
from pose2sim_pipeline_gui.lab_shoulder import (
    GH_CENTERS, _AC, _SC, _mirror, shoulder_motion, shoulder_neutral,
)


def _trial(angles):
    names = ["torso", "humerus_r", "humerus_l"]
    base = np.tile(np.eye(3, 4), (3, 1, 1))
    base[1:, :, 3] = [[-.08, 1.38, .15], [-.08, 1.38, -.15]]
    bounds = np.array([[[-.16, 1.10, -.15], [.02, 1.42, .15]],
                       [[-.11, 1.08, .12], [-.05, 1.40, .18]],
                       [[-.11, 1.08, -.18], [-.05, 1.40, -.12]]])
    moves = np.tile(np.eye(3, 4), (len(angles), 3, 1, 1))
    for i in (1, 2):
        rot = Rotation.from_euler("z", angles, degrees=True).as_matrix()
        gh = base[i, :, 3]
        moves[:, i, :, :3] = rot
        moves[:, i, :, 3] = gh - rot @ gh
    return dict(rig_names=names, rig_neutral=base, rig_bounds=bounds, rig_moves=moves)


def _apply(pose, point):
    return pose @ np.append(point, 1.)


def test_closure_symmetric_continuous_and_active_above_120_degrees():
    tracks = _trial(np.arange(-45., 181.))
    rest = shoulder_neutral(tracks)
    original = tracks["rig_moves"].copy()
    tracks["rig_moves"].flags.writeable = False
    motion, checks = shoulder_motion(tracks)
    np.testing.assert_array_equal(tracks["rig_moves"], original)
    for side in "rl":
        assert checks[side]["usable"]
        a, b = "scapula_" + side, "clavicle_" + side
        mirror = _mirror(side)
        ac = _apply(rest[a], _AC * mirror)
        gh = _apply(rest[a], GH_CENTERS[side])
        sc = _apply(rest[b], _SC * mirror)
        np.testing.assert_allclose(ac, _apply(rest[b], _AC * mirror), atol=1.e-12)
        np.testing.assert_allclose(_apply(motion[a], ac), _apply(motion[b], ac), atol=1.e-12)
        np.testing.assert_allclose(_apply(motion[a], gh) - gh, 0., atol=1.e-12)
        np.testing.assert_allclose(_apply(motion[b], sc) - sc, 0., atol=1.e-12)
        for group in (a, b):
            matrix = motion[group][:, :, :3]
            np.testing.assert_allclose(np.linalg.det(matrix), 1., atol=1.e-12)
            np.testing.assert_allclose(matrix[:46] - np.eye(3), 0., atol=1.e-12)
            assert np.linalg.norm(matrix[165] - matrix[195]) > .01
            assert np.linalg.norm(matrix[195] - matrix[-1]) > .001
            assert np.max(np.abs(np.diff(matrix, axis=0))) < .02
            assert np.max(np.abs(matrix[-1] - np.eye(3))) > .1
    for key in ("scapula_", "clavicle_"):
        left = motion[key + "l"][:, :, :3]
        flip = _mirror("l")
        right = motion[key + "r"][:, :, :3] * flip[:, None] * flip[None, :]
        np.testing.assert_allclose(left, right, atol=.001)


def test_world_motion_and_twist_do_not_drive_girdle():
    tracks = _trial([0., 30., 80., 120.])
    a, _ = shoulder_motion(tracks)
    world = Rotation.from_euler("YXZ", [.92, -.3, .12]).as_matrix()
    moves = tracks["rig_moves"]
    moves[:] = world @ moves
    moves[:, :, :, 3] += [.5, -.1, 1.]
    b, _ = shoulder_motion(tracks)
    for key in a:
        expected = world @ a[key]
        expected[:, :, 3] += [.5, -.1, 1.]
        np.testing.assert_allclose(b[key], expected, atol=1.e-11)
    tracks = _trial([0., 0.])
    gh = tracks["rig_neutral"][1, :, 3]
    spin = Rotation.from_euler("y", 100., degrees=True).as_matrix()
    tracks["rig_moves"][1, 1] = np.column_stack((spin, gh - spin @ gh))
    m, _ = shoulder_motion(tracks)
    np.testing.assert_allclose(m["scapula_r"], tracks["rig_moves"][:, 0], atol=1.e-12)


def test_whole_side_fallback_on_drift_or_bad_chest():
    tracks = _trial([0., 70., 120.])
    tracks["rig_moves"][1, 1, 2, 3] += .002
    m, q = shoulder_motion(tracks)
    assert not q["r"]["usable"] and q["l"]["usable"]
    for name in ("scapula_r", "clavicle_r"):
        np.testing.assert_array_equal(m[name], tracks["rig_moves"][:, 0])
    for ribs in (np.zeros((6, 3)), np.asarray(list(product([-2., 2.], repeat=3)))):
        tracks["rig_ribs"] = ribs
        m, q = shoulder_motion(tracks)
        assert not any(side["usable"] for side in q.values())
        for move in m.values():
            np.testing.assert_array_equal(move, tracks["rig_moves"][:, 0])


@pytest.fixture(scope="module")
def atlas():
    with np.load(ATLAS, allow_pickle=False) as archive:
        return dict(archive)


def test_attachment_mapping_and_neutral_ground_consistency(atlas):
    tracks = _trial([0., 110.])
    fit = make_fitter(tracks, atlas)
    marks = _markers(atlas)
    for i, side in enumerate("rl", 1):
        key = "Scapula." + side
        glenoid = GH_CENTERS[side]
        np.testing.assert_allclose(fit(key, glenoid), tracks["rig_neutral"][i, :, 3])
        assert marks["Short head of biceps brachii.o" + side][2] * _mirror(side)[2] > 0.
        batch = np.stack((glenoid, _AC * _mirror(side)))
        np.testing.assert_allclose(fit(key, batch), np.array([fit(key, p) for p in batch]))
        np.testing.assert_allclose(fit(key, batch[1]), fit("Clavicle." + side, batch[1]))
    with pytest.raises(KeyError):
        fit("Unknown.r", np.ones(3))


def test_girdle_changes_only_attached_vertices_and_retains_source(atlas):
    tracks = _trial([0., 120.])
    ids = np.flatnonzero(np.isin(atlas["keys"], ("Rhomboid minor muscle.r", "Rectus femoris muscle.l")))
    xyz = np.concatenate([atlas["vertices"][slice(*atlas["vertex_bounds"][i])] for i in ids])
    fitted = xyz.copy()
    patch = _Girdle.prepare(tracks, atlas, ids, xyz, fitted, np.zeros((len(xyz), 3)), [])
    assert len(patch.bindings) == 1
    part, key, weight = patch.bindings[0]
    p = fitted.copy()
    patch.apply(1, fitted, p)
    j = np.argmax(weight) + part.start
    m, _ = shoulder_motion(tracks)
    np.testing.assert_allclose(p[j], _apply(m[key][1], fitted[j]), atol=2.e-7)
    assert np.linalg.norm(p[j] - fitted[j]) > .001
    mask = np.ones(len(p), bool)
    mask[part] = False
    np.testing.assert_array_equal(p[mask], fitted[mask])


def test_lower_and_forearm_attachments_resolve_without_opposite_side(atlas):
    src = _source_bones(atlas)
    bones = list(src)
    ids = np.flatnonzero(atlas["kinds"] != "bone")
    owners = np.repeat(ids, np.diff(atlas["vertex_bounds"][ids]).ravel())
    xyz = np.concatenate([atlas["vertices"][slice(*atlas["vertex_bounds"][i])] for i in ids])
    weights = np.zeros((len(xyz), len(bones)), np.float32)
    # Mimic the normalized input field. The ankle and the triceps retain
    # pre-existing support from the foot and the shoulder respectively.
    weights[:, bones.index("torso")] = 1.
    for side in "rl":
        mask = (atlas["sides"][owners] == side) & (atlas["regions"][owners] == "下肢")
        weights[mask, bones.index("torso")] = 0.
        weights[mask, bones.index("calcn_" + side)] = 1.
    rows = _thigh_weights(atlas, ids, weights, xyz, bones, src)
    rows += _forearm_weights(atlas, ids, weights, xyz, bones, src)
    active = weights.sum(axis=1) > 0
    assert np.all(weights >= 0.)
    np.testing.assert_allclose(weights[active].sum(axis=1), 1., atol=1.e-6)
    for part, carrier, target, index in rows:
        side = atlas["sides"][owners[index]]
        assert part.start <= index < part.stop
        assert set(owners[part]) == {owners[index]}
        assert all(bones[i] == "pelvis" or bones[i].endswith("_" + side) for i in (target, carrier))
    for side in "rl":
        i = np.flatnonzero(atlas["keys"] == "Semimembranosus muscle." + side)[0]
        indices = owners == i
        patch = weights[indices]
        assert patch[:, bones.index("pelvis")].max() > .99
        assert patch[:, bones.index("tibia_" + side)].max() > .99
        assert patch[:, bones.index("femur_" + side)].max() > .99
