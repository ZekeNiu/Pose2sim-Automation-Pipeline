"""Neck sheet registration and shoulder motion without any recorded trial."""
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from pose2sim_pipeline_gui import lab_neck
from pose2sim_pipeline_gui.lab_atlas import ATLAS, _Girdle


@pytest.fixture(scope="module")
def atlas():
    with np.load(ATLAS, allow_pickle=False) as package:
        return dict(package)


class Fit:
    fits = {"torso": (np.eye(3), np.zeros(3))}
    shoulder = {"clavicle_r": True, "clavicle_l": True}

    def __call__(self, bone, p):
        if bone == "Mandible":
            return p + [.003, .006, 0.]
        assert bone in ("Clavicle.r", "Clavicle.l")
        return p + [-.004, .003, 0.]

    def segment(self, body, p, normal):
        assert body == "torso"
        # Deliberately project a rib support well into the neck.
        return p + [.025, 0., 0.], normal


@pytest.fixture(params=["r", "l"])
def case(atlas, request):
    side = request.param
    names = list(atlas["keys"])
    ids = np.array([names.index(n + "." + side) for n in ("Sternocleidomastoid muscle", "Platysma")])
    a, b = [atlas["vertices"][slice(*atlas["vertex_bounds"][i])] for i in ids]
    xyz = np.vstack((a, b))
    part = slice(len(a), len(xyz))
    t = np.clip((xyz[:, 1] - b[:, 1].min()) / np.ptp(b[:, 1]), 0., 1.)
    weights = np.column_stack((t, 1. - t))
    fit = Fit()
    rib = fit.segment("torso", xyz, None)[0]
    fitted = rib + t[:, None] * (fit("Mandible", xyz) - rib)
    key = "clavicle_" + side
    delta = np.zeros((1, 3, 4), dtype="f4")
    delta[0, 1, 3] = .010
    girdle = _Girdle({key: delta}, (), {})
    args = (fit, atlas, ids, xyz, fitted, weights, ["head", "torso"], girdle)
    return SimpleNamespace(args=args, side=side, part=part, girdle=girdle, key=key, xyz=xyz, fitted=fitted,
                           weights=weights, before=fitted.copy(), original=weights.copy())


def test_neck_follows_both_ends_without_rigid_attachment(atlas, case):
    c = case
    lab_neck.register(*c.args)
    assert len(c.girdle.bindings) == 1
    part, key, follow = c.girdle.bindings[0]
    assert part == c.part and key == c.key
    # An adjacent muscle with real atlas markers must retain its own fit.
    np.testing.assert_array_equal(c.fitted[:part.start], c.before[:part.start])
    np.testing.assert_array_equal(c.weights[:part.start], c.original[:part.start])
    x, new = c.xyz[part], c.fitted[part]
    w = c.weights[part]
    np.testing.assert_allclose(w.sum(axis=1), 1., atol=1.e-6)
    assert np.all((w >= 0) & (w <= 1))
    assert follow.shape == (len(x), 1) and follow.dtype == np.float32
    assert np.all((follow >= 0.) & (follow <= w[:, 1:] + 1.e-6))
    assert follow.max() < .99999
    moved = c.fitted.copy()
    c.girdle.apply(0, c.fitted, moved)
    delta = moved[part] - new
    collar = "Clavicle." + c.side
    for bone, j in (("Mandible", 0), (collar, 1)):
        i = list(atlas["keys"]).index(bone)
        vertices = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
        near = cKDTree(vertices).query(x)[0] < .008
        assert near.sum() > 5
        assert np.median(w[near, j]) > .9
        target = c.args[0](bone, x[near])
        assert np.median(np.linalg.norm(new[near] - target, axis=1)) < .005
        if j == 0:
            assert np.max(np.abs(delta[near])) < .0001
        else:
            assert np.median(delta[near, 1]) > .005
    # The thin sheet's two faces must receive a continuous rotation field.
    i = c.args[2][-1]
    f = atlas["faces"][slice(*atlas["face_bounds"][i])] - atlas["vertex_bounds"][i, 0]
    u, v = f.ravel(), np.roll(f, 1, axis=1).ravel()
    assert np.all(np.abs(w[u, 0] - w[v, 0]) <= 25. * np.linalg.norm(new[u] - new[v], axis=1) + 1.e-6)


@pytest.mark.parametrize("missing", ["shoulder", "jaw", "patch", "torso", "label"])
def test_neck_does_not_infer_unsupported_bindings(case, missing):
    c = case
    fit, atlas, ids, xyz, fitted, weights, bones, girdle = c.args
    if missing == "shoulder":
        girdle.deltas.clear()
    elif missing == "jaw":
        atlas = {**atlas, "keys": np.where(atlas["keys"] == "Mandible", "", atlas["keys"])}
    elif missing == "patch":
        xyz[c.part] += [.1, .2, 0.]
    elif missing == "torso":
        weights[c.part] = [1., 0.]
    else:
        markers = np.append(atlas["attachment_keys"], "Platysma.o" + c.side)
        atlas = {**atlas, "attachment_keys": markers}
    before = weights.copy()
    lab_neck.register(fit, atlas, ids, xyz, fitted, weights, bones, girdle)
    assert not girdle.bindings
    np.testing.assert_array_equal(fitted, c.before)
    np.testing.assert_array_equal(weights, before)
