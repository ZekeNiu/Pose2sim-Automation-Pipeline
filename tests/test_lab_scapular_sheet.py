"""A spinal sheet can follow the scapula without moving the opposite end."""

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_atlas import ATLAS, _Girdle
from pose2sim_pipeline_gui.lab_shoulder import shoulder_motion, shoulder_neutral


@pytest.fixture(scope="module")
def atlas():
    with np.load(ATLAS, allow_pickle=False) as archive:
        return dict(archive)


@pytest.mark.parametrize("side,scale", (("r", .88), ("l", 1.13)))
def test_both_ends_of_back_sheets_keep_their_own_motion(atlas, side, scale):
    sign = 1 if side == "r" else -1
    neutral = np.tile(np.eye(3, 4), (2, 1, 1))
    gh = neutral[1, :, 3] = np.array([-.08, 1.38, sign * .15])
    bounds = np.array([[[-.16, 1.10, -.15], [.02, 1.42, .15]],
                       [gh - [.03, .30*scale, .03], gh + [.03, .02*scale, .03]]])
    moves = np.tile(np.eye(3, 4), (3, 2, 1, 1))
    pose = Rotation.from_euler("z", [0., 72., 141.], degrees=True).as_matrix()
    moves[:, 1, :, :3] = pose
    moves[:, 1, :, 3] = gh - pose @ gh
    tracks = dict(rig_names=["torso", "humerus_" + side], rig_neutral=neutral,
                  rig_bounds=bounds, rig_moves=moves)
    names = ("Transverse part of trapezius muscle", "Descending part of trapezius muscle",
             "Rhomboid major muscle", "Rhomboid minor muscle")
    keys = list(atlas["keys"])
    ids = np.array([keys.index(name + "." + side) for name in names])
    xyz = np.concatenate([atlas["vertices"][slice(*atlas["vertex_bounds"][i])] for i in ids])
    xyz.flags.writeable = False
    torso = xyz + [-.06, -.005, 0.]
    fitted = torso.copy()
    girdle = _Girdle.prepare(tracks, atlas, ids, xyz, fitted, np.zeros((len(xyz), 2)), [])
    assert len(girdle.bindings) == len(names)
    parent = "scapula_" + side
    fit = shoulder_neutral(tracks)[parent]
    blade = atlas["vertices"][slice(*atlas["vertex_bounds"][keys.index("Scapula." + side)])]
    tree = cKDTree(blade)
    m = shoulder_motion(tracks)[0][parent]
    for section, key, gain in girdle.bindings:
        assert key == parent
        source = xyz[section]
        medial = np.abs(source[:, 2]) <= .005
        assert medial.sum() >= 10 and np.all(gain[medial] == 0.)
        np.testing.assert_array_equal(fitted[section][medial], torso[section][medial])
        attached = (gain[:, 0] == 1.) & (tree.query(source)[0] <= .004)
        assert attached.sum() >= 3 and np.any((gain > 0.) & (gain < 1.))
        reference = source[attached] @ fit[:, :3].T + fit[:, 3]
        np.testing.assert_allclose(fitted[section][attached], reference, atol=1.e-7)
        for frame in (2, 0, 1):
            p = fitted.copy()
            girdle.apply(frame, fitted, p)
            np.testing.assert_array_equal(p[section][medial], torso[section][medial])
            expected = reference @ m[frame, :, :3].T + m[frame, :, 3]
            np.testing.assert_allclose(p[section][attached], expected, atol=2.e-7)


def test_blade_proximity_alone_does_not_authorize_a_spinal_sheet(atlas):
    origin = list(atlas["attachment_keys"]).index("Rhomboid major muscle.er")
    bounds = atlas["attachment_bounds"][origin]
    i = list(atlas["keys"]).index("Rhomboid major muscle.r")
    points = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
    field = _Girdle._spinal_sheet
    assert field(atlas, points, "clavicle_r", bounds, {}) is None
    assert field(atlas, points, "scapula_r", None, {}) is None
    assert field(atlas, points, "scapula_r", bounds + .2, {}) is None
    assert field(atlas, points[points[:, 2] > .01], "scapula_r", bounds, {}) is None
    # A detached label and a single coincident point are not a patch.
    loose = points.copy()
    loose[1:, 0] += .2
    assert field(atlas, loose, "scapula_r", bounds, {}) is None
