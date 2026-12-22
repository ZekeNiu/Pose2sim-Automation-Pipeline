"""Neutral contact fitting, independent of a recorded action or file names."""

from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from pose2sim_pipeline_gui import lab_bone_atlas, lab_bone_contact as contact


def _box(center, size):
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                       [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4],
                      [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return np.array(center)+(points-.5)*size, faces


def _bone():
    return _box((0, 0, 0), (.024, .24, .028))


def _area(x, f):
    a, b, c = x[f.T]
    return np.cross(b-a, c-a)


def test_surface_reduction_keeps_strongest_then_first_on_ties(monkeypatch):
    points = np.zeros((3, 3), dtype="f4")
    surfaces = [(np.array([0, 1]), 1, None), (np.array([1, 2]), -1, None),
                (np.array([2]), 2, None)]
    calls = []

    def sample(sign, faces, rows):
        calls.append(sign)
        return np.arange(len(rows)), np.tile([sign, 0, 0], (len(rows), 1))

    monkeypatch.setattr(contact, "_inside", sample)
    for cpus in (1, 16):
        monkeypatch.setattr(contact.os, "cpu_count", lambda: cpus)
        result = contact._targets(points, surfaces, Event())
        np.testing.assert_array_equal(result, [[1, 0, 0], [1, 0, 0], [2, 0, 0]])
        assert not points.any()
    assert len(calls) == 6
    cancelled = Event()
    cancelled.set()
    assert not contact._targets(points, surfaces, cancelled).any()
    assert len(calls) == 6


@pytest.mark.parametrize("scale", [.67, 1., 1.32])
def test_inside_both_sides_and_exterior(scale):
    bone, faces = _bone()
    samples = np.array([[.007, .021, -.002], [-.007, .021, -.002],
                        [.018, .021, -.002], [0., .5, 0.]])
    ids, push = contact._inside(bone*scale, faces, samples*scale)
    np.testing.assert_array_equal(ids, [0, 1])
    assert push[0, 0] > .002*scale and push[1, 0] < -.002*scale
    assert np.all(np.linalg.norm(push, axis=1) < .009*scale)
    assert contact._inside(bone*scale, faces[:-1], samples*scale) is None
    assert contact._inside(bone*scale, faces, samples[2:]*scale) is None


def test_neutral_fit_protects_fixed_points_and_other_parts(monkeypatch):
    bone, faces = _bone()
    x, f = _box((.015, .013, .0007), (.016, .037, .009))
    x = np.tile(x, (2, 1)).astype("f4")
    original = x.copy()
    skin = SimpleNamespace(neutral=x, directions=np.zeros_like(x), faces=np.vstack((f, f+8)),
                           owners=np.repeat([1, 3], len(f)),
                           tracks={"bone_joint_centers": (), "bone_joint_names": ()})
    tissues = {1: SimpleNamespace(anchors=(("e", "Radius.r", np.array([0])),)),
               3: SimpleNamespace(anchors=())}
    fixed = np.zeros(len(x), bool)
    fixed[[0, 4]] = True
    owner = np.repeat([1, 3], 8)
    requests = []

    def registered(tracks, key):
        requests.append(key)
        return bone, faces, None

    monkeypatch.setattr(lab_bone_atlas, "neutral_surface", registered)
    cancel = Event()
    cancel.set()
    contact.relieve(skin, tissues, owner, fixed, cancel)
    np.testing.assert_array_equal(x, original)
    contact.relieve(skin, tissues, owner, fixed, Event())
    assert requests == ["Radius.r"]
    np.testing.assert_array_equal(x[fixed], original[fixed])
    np.testing.assert_array_equal(x[8:], original[8:])
    assert np.all(x[[3, 7], 0] > original[[3, 7], 0])
    area = _area(x, f)
    assert np.all((_area(original, f)*area).sum(axis=1) > 0)
    normals = np.zeros_like(x)
    for col in f.T:
        np.add.at(normals, col, area)
    expected = normals[:8]/np.linalg.norm(normals[:8], axis=1, keepdims=True)
    np.testing.assert_allclose(skin.directions[:8], expected, atol=1.e-6)
    gradient = contact._volume_gradient(original, skin.faces, skin.owners, [1])
    assert abs(float(((x-original)*gradient).sum())) < 1.e-11
    # A labelled seam on an open sheet has no signed-volume constraint.
    assert not np.any(contact._volume_gradient(original, f[:-1], skin.owners[:len(f)-1], [1]))


def test_gradient_bound_preserves_a_thin_triangle():
    x = np.array([[0., 0., 0.], [.01, 0., 0.], [.005, .00008, 0.]], "f4")
    f = np.array([[0, 1, 2]])
    skin = SimpleNamespace(neutral=x, faces=f, owners=np.array([0]), directions=np.zeros_like(x))
    target = np.zeros_like(x)
    target[2, 1] = -.002
    fixed = np.array([True, True, False])
    ids, shift = contact._relax(skin, np.zeros(3, int), fixed, target, 1.e-7)
    contact._apply(skin, ids, shift)
    assert .000039 < x[2, 1] < .00008
    np.testing.assert_allclose(skin.directions[:, 2], 1., atol=1.e-6)


def _sheet(pins, *, side="r", scale=1., label="Hip bone", detached=False):
    from pose2sim_pipeline_gui.lab_atlas import _broad_anchors
    points = np.array([[.012*u, .04*v, .08 if side == "r" else -.08]
                       for v in range(7) for u in (0, 1)], dtype="f4")*scale
    faces = np.array([tri for i in range(0, 12, 2) if not detached or i != 2
                      for tri in ((i, i+1, i+2), (i+2, i+1, i+3))])
    bones = ["femur_"+side, "pelvis"]
    part = slice(0, len(points))
    rows = [(part, 0, 1, 0)]
    atlas = dict(keys=["Test fan."+side], names_en=["Test fan"], sides=[side],
                 vertex_bounds=np.array([[0, len(points)]]),
                 attachment_keys=["Test fan.o"+side] if label else [],
                 attachment_bones=[label+"."+side] if label else [],
                 attachment_centers=[points[0]] if label else [])
    pieces = {0: [("e", "Femur."+side, np.array(pins))]} if pins else {}
    anchors = _broad_anchors(rows, bones, points, pieces, atlas, np.array([0]),
                             faces, np.zeros(len(faces), int))
    return points, faces, rows, anchors


@pytest.mark.parametrize("side,scale", [("r", .78), ("l", 1.24)])
def test_broad_attachment_uses_local_parent_motion_and_keeps_blend(side, scale):
    from pose2sim_pipeline_gui.lab_atlas import _ShoulderMotion
    points, faces, rows, anchors = _sheet([2, 4, 6, 8, 10, 12], side=side, scale=scale)
    np.testing.assert_array_equal(anchors[0, 1], points)
    slide = np.linspace(1., 0., len(points), dtype="f4")[:, None]
    weights = np.hstack((1.-slide, slide))
    motion = _ShoulderMotion.prepare(rows, weights, points, faces, anchors=anchors)
    frames = np.tile(np.eye(3, 4, dtype="f4"), (2, 1, 1))
    frames[1, :, :3] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    frames[1, :, 3] = [.012, .018, -.009]
    target = points @ frames[1, :, :3].T+frames[1, :, 3]
    moved = points.copy()
    motion.apply(frames, moved, np.zeros_like(moved), rebuild=False)
    np.testing.assert_allclose(moved, points+slide*(target-points), atol=1.e-7)


@pytest.mark.parametrize("pins,options", [
    ([], {}), ([6, 8, 10], {}), ([0, 2, 10, 12], {}),
    ([4, 6, 8, 10, 12], {"detached": True}),
    ([2, 4, 6, 8, 10, 12], {"label": ""}),
    ([2, 4, 6, 8, 10, 12], {"label": "Tibia"}),
])
def test_no_fan_from_short_disconnected_or_unlabelled_patches(pins, options):
    assert not _sheet(pins, **options)[-1]
