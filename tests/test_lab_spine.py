"""A controlled posterior displacement of a rotated display torso."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui import lab_spine as spine
from pose2sim_pipeline_gui.lab_atlas import ATLAS


@pytest.fixture(scope="module")
def atlas():
    with np.load(ATLAS, allow_pickle=False) as a:
        return dict(a)


def rig(atlas, shift=(-.012, .008, 0.)):
    # Use the original surfaces with repeated triangles so the known answer
    # is independent of any experimental trial, subject scale or rest pose.
    meshes = []
    for key, _, size in spine._LEVELS:
        i, = np.flatnonzero(atlas["keys"] == key)
        f = atlas["faces"][slice(*atlas["face_bounds"][i])]
        assert len(f) <= size
        meshes.append(atlas["vertices"][f[np.arange(size) % len(f)]])
    counts = np.array(list(map(len, meshes)))
    motion = np.eye(3, 4)
    motion[:, :3] = Rotation.from_euler("xyz", [-.4, .81, .29]).as_matrix()
    motion[:, 3] = [-1.3, .05, .3]
    poses = np.tile(motion, (1, len(meshes), 1, 1))
    poses[0, :, :, 3] += motion[:, :3] @ shift
    points = np.concatenate(meshes)
    return dict(vertices=points, group=np.repeat(np.arange(len(counts)), counts),
                bone_mesh_bounds=np.c_[counts.cumsum()-counts, counts.cumsum()],
                bone_mesh_bodies=np.array(["torso"]*len(counts)),
                bone_mesh_names=np.array([mesh for _, mesh, _ in spine._LEVELS]),
                poses=poses, rig_names=np.array(["torso"]), rig_moves=motion[None, None],
                rig_neutral=np.eye(3, 4)[None], times=np.array([1.]),
                rig_bounds=np.array([[points.min((0, 1)), points.max((0, 1))]]) + shift)


def register(atlas, data, tracks):
    ids = np.flatnonzero(atlas["kinds"] != "bone")
    vert = np.concatenate([np.arange(a, b) for a, b in atlas["vertex_bounds"][ids]])
    inv = np.full(len(atlas["vertices"]), -1, np.int32)
    inv[vert] = np.arange(len(vert))
    faces = inv[np.concatenate([atlas["faces"][slice(a, b)] for a, b in atlas["face_bounds"][ids]])]
    owners = np.repeat(ids, np.diff(atlas["face_bounds"][ids]).ravel())
    names = np.repeat(atlas["keys"][ids], np.diff(atlas["vertex_bounds"][ids]).ravel())
    xyz = atlas["vertices"][vert]
    out = xyz.copy()
    normals = atlas["normals"][vert].copy()
    spine.register_spine(data, tracks, atlas, ids, xyz, out, normals, faces, owners)
    return names, xyz, out, normals, faces


def test_rotated_display_and_signed_offsets(atlas):
    data = rig(atlas)
    src, dst = spine._profiles(data, data, atlas)
    np.testing.assert_allclose(dst[0]-src[0], .008, atol=1.e-6)
    np.testing.assert_allclose(dst[1]-src[1], -.012, atol=1.e-6)
    names, x, p, n, f = register(atlas, data, data)
    # Both sheets are displaced as a unit near their medial attachments.
    # No lateral pull is prescribed, even at a small native opening.
    for side in "rl":
        mid = (names == "Transverse part of trapezius muscle."+side) & (abs(x[:, 2]) < .008)
        assert mid.any()
        np.testing.assert_allclose(np.median(p[mid]-x[mid], axis=0), [-.012, .008, 0.], atol=.003)
    outside = ((abs(x[:, 2]) > .08) | (x[:, 1] < 1.07) | (x[:, 0] > .02)
               | np.isin(names, ["Platysma.r", "Platysma.l", "Infraspinatus muscle.r"]))
    np.testing.assert_array_equal(p[outside], x[outside])
    moved = np.any(x != p, axis=1)
    np.testing.assert_allclose(np.linalg.norm(n[moved], axis=1), 1., atol=1.e-5)
    changed = f[moved[f].any(axis=1)]

    def area(v):
        a, b, c = v[changed.T]
        return np.cross(b-a, c-a)

    assert (np.einsum("ij,ij->i", area(p), area(x)) > 0).all()


def test_already_aligned_profile(atlas):
    data = rig(atlas, (0., 0., 0.))
    _, x, p, _, _ = register(atlas, data, data)
    np.testing.assert_allclose(p, x, atol=1.e-6)


def test_nonspinal_attachment_boxes_are_fixed():
    atlas = dict(keys=np.array(["Example.l"]), attachment_keys=["Example.ol", "Example.el"],
                 attachment_bones=["Vertebra T7", "Scapula.l"],
                 attachment_bounds=[np.zeros((2, 3)), np.array([[0., .03, 0.], [0., .04, 0.]])])
    xyz = np.array([[0., 0., 0.], [0., .03, 0.]])
    fixed = np.zeros(2, bool)
    spine._protect(atlas, [0], xyz, [2], fixed)
    assert fixed.tolist() == [False, True]


def test_sheet_head_blend_preserves_other_controls_and_attached_vertices():
    # A short high-gradient interval, a fixed upper endpoint, and a
    # neighbouring material with a different carrier at the same location.
    y = np.array([1.405, 1.508, 1.509, 1.51, 1.511, 1.54, 1.57])
    sheet = np.column_stack((np.zeros(len(y)), y, np.zeros(len(y))))
    xyz = np.tile(sheet, (3, 1))
    v = np.tile([0., .25, .43, .22, .32, .8, 1.], 3)
    weights = np.column_stack((1.-v, v, np.zeros(len(v)))).astype("f4")
    weights[-7:, 2] = .25
    weights[-7:, :2] *= .75
    fixed = np.zeros(len(xyz), bool)
    fixed[4] = True
    before = weights.copy()
    sy = np.linspace(1.12, 1.54, 19)
    spine._head_blend(dict(layers=["浅层", "中层", "浅层"]), ["torso", "head", "arm"],
                      [0, 1, 2], [7, 7, 7], xyz, xyz, weights, fixed, sy, .07, .006)
    assert np.ptp(weights[1:4, 1]) < np.ptp(before[1:4, 1]) / 2
    np.testing.assert_array_equal(weights[[0, 4, 6]], before[[0, 4, 6]])
    np.testing.assert_array_equal(weights[7:], before[7:])
    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1.e-7)


def test_unsupported_or_inconsistent_mesh_keeps_original_registration(atlas):
    data = rig(atlas)
    malformed = []
    for key, index, value in (("bone_mesh_bodies", 0, "head"), ("group", 3, 2),
                              ("vertices", 0, np.nan), ("poses", (0, 0, 1, 2), 3.),
                              ("rig_moves", (0, 0, 0, 3), .05),
                              ("bone_mesh_names", 1, data["bone_mesh_names"][0])):
        changed = data[key].copy()
        changed[index] = value
        malformed.append({**data, key: changed})
    # The new profile is optional. It must not alter either output before
    # all checks succeed, even with an older rig lacking per-mesh records.
    for other in [None, {}, *malformed]:
        points = np.ones((1, 3))
        directions = np.zeros((1, 3))
        spine.register_spine(other, data, atlas, [], points.copy(), points, directions, [], [])
        np.testing.assert_array_equal(points, 1.)
        np.testing.assert_array_equal(directions, 0.)
