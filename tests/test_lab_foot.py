"""Foot registration checks independent of any saved trial."""
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui import lab_foot as foot
from pose2sim_pipeline_gui.lab_atlas import ATLAS, _frame
from pose2sim_pipeline_gui.lab_osim import _mesh


@pytest.fixture(scope="module")
def atlas():
    with np.load(ATLAS, allow_pickle=False) as a:
        return dict(a)


@pytest.fixture(params=["r", "l"])
def rig(request):
    spec = find_spec("Pose2Sim")
    if not spec or not spec.origin:
        pytest.skip("Requires the bundled Pose2Sim foot meshes")
    root = Path(spec.origin).parent / "OpenSim_Setup" / "Geometry"
    side = request.param
    prefix = "" if side == "r" else "l_"
    names = np.array([body+"_"+side for body in ("calcn", "toes", "talus")])
    files = [prefix+"foot.vtp", prefix+"bofoot.vtp", f"talus_{side}v.vtp"]
    pieces = [_mesh(root/file, np.array([.92, 1.03, .98]))[0] for file in files]
    lengths = np.array(list(map(len, pieces)))
    groups = np.repeat(np.arange(3), lengths)
    # Synthetic translations place each mesh at its own origin. The first
    # pose is rotated and translated, rather than a copy of neutral.
    sign = 1 if side == "r" else -1
    neutral = np.array([[-.100, .01, .100*sign], [.064, .008, .101*sign], [-.054, .053, .092*sign]])
    bounds = np.array([[v.min((0, 1))+p, v.max((0, 1))+p] for v, p in zip(pieces, neutral)])
    motion = np.tile(np.eye(3, 4), (1, 3, 1, 1))
    motion[0, :, :, :3] = Rotation.from_euler("xyz", [.23, -.61, .74]).as_matrix()
    motion[0, :, :, 3] = [.35, .27, -.81]
    poses = motion.copy()
    poses[0, :, :, 3] += np.einsum("nij,nj->ni", motion[0, :, :, :3], neutral)
    return side, dict(rig_names=names, rig_bounds=bounds, rig_moves=motion,
                      bone_mesh_bodies=names, bone_mesh_bounds=np.c_[lengths.cumsum()-lengths, lengths.cumsum()],
                      vertices=np.concatenate(pieces), group=groups, poses=poses)


def test_metatarsal_belongs_to_foot_not_phalanges():
    for side in "rl":
        for ray in foot._RAYS:
            assert _frame(f"{ray.title()} metatarsal bone", side) == "calcn_"+side
            assert _frame(f"Distal phalanx of {ray} finger of foot", side) == "toes_"+side
        assert _frame("First metacarpal bone", side) == "hand_"+side


def test_recover_actual_mesh_and_each_digital_slip(atlas, rig):
    side, data = rig
    surfaces, _ = foot._surfaces(data, data, side)
    assert len(surfaces) == 26
    for j, names in enumerate((foot._FOOT, foot._TOES, ("Talus",))):
        v = np.vstack([surfaces[n+"."+side] for n in names])
        np.testing.assert_allclose([v.min((0, 1)), v.max((0, 1))], data["rig_bounds"][j], atol=1.e-7)
    names = ["Flexor digitorum brevis", "Flexor digitorum longus", "Calcaneal tendon",
             "Tendon of extensor digitorum longus", "Fibularis brevis muscle"]
    ids = np.array([list(atlas["keys"]).index(n+"."+side) for n in names])
    xyz = np.vstack([atlas["vertices"][slice(*atlas["vertex_bounds"][i])] for i in ids])
    fitted = xyz.copy()
    patches = {}
    weights = np.full((len(xyz), 3), 1/3, dtype="f4")
    foot.register_feet(data, data, atlas, ids, xyz, fitted, weights, list(data["rig_names"]), patches)
    np.testing.assert_allclose(weights.sum(1), 1., atol=2.e-7)
    assert np.all(np.isfinite(fitted))
    # The short flexor has an unlabelled intermediate slip. The long
    # extensor and triceps surae have separately modelled distal tendons.
    assert len(patches[ids[0]]) == 1
    assert len(patches[ids[2]]) == 1
    assert len(patches[ids[3]]) >= 4
    for entries in patches.values():
        for _, parent, vertices in entries:
            assert len(vertices) < 12
            distances = [np.linalg.norm(p-foot._closest(p, surfaces[parent])) for p in fitted[vertices]]
            assert min(distances) < .002
    proximal = xyz[:, 1] > .18
    assert proximal.any()
    np.testing.assert_array_equal(fitted[proximal], xyz[proximal])


def test_shank_influence_limits_spline_extrapolation_above_ankle(rig, atlas):
    side, data = rig
    bones = [*data["rig_names"], "tibia_"+side]
    i = list(atlas["keys"]).index("Flexor hallucis longus."+side)
    start, end = atlas["vertex_bounds"][i]
    # Coincident probes above the ankle isolate the effect of shank weight.
    p = [-.05, .11, .10 if side == "r" else -.10]
    xyz = np.tile(p, (end-start, 1))
    fitted = xyz.copy()
    weights = np.zeros((len(xyz), len(bones)), dtype="f4")
    weights[:4, -1] = [0., .25, 1., np.nextafter(np.float32(1), np.float32(2))]
    weights[:, 0] = np.maximum(0., 1-weights[:, -1])
    foot.register_feet(data, data, atlas, np.array([i]), xyz, fitted, weights, bones, {})
    shift = fitted-xyz
    assert np.linalg.norm(shift[0]) > 1.e-5
    np.testing.assert_allclose(shift[1], .75*shift[0], atol=1.e-10)
    np.testing.assert_array_equal(shift[2:4], 0.)


@pytest.mark.parametrize("error", ("missing", "displaced", "wrong_topology", "moved"))
def test_incomplete_or_unrelated_rig_never_repositions_material(rig, atlas, error):
    side, data = rig
    invalid = {key: value.copy() for key, value in data.items()}
    if error == "missing":
        del invalid["group"]
    elif error == "displaced":
        invalid["poses"][0, 0, 0, 3] += .01
    elif error == "wrong_topology":
        invalid["bone_mesh_bounds"][1, 1] -= 1
    else:
        invalid["rig_moves"][0, 1, 0, 3] += .05
    i = list(atlas["keys"]).index("Flexor digitorum longus."+side)
    xyz = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
    result, patches = xyz.copy(), {}
    weights = np.full((len(xyz), 3), .25, dtype="f4")
    foot.register_feet(invalid, data, atlas, np.array([i]), xyz, result, weights, list(data["rig_names"]), patches)
    assert not patches
    np.testing.assert_array_equal(result, xyz)
    np.testing.assert_array_equal(weights, .25)


@pytest.mark.parametrize("side", ["r", "l"])
def test_drive_preserves_arch_and_uses_individual_metatarsal_heads(side):
    sign = 1 if side == "r" else -1
    ref = {f"{ray.title()} metatarsal bone.{side}":
           np.array([[.10-i*.01, .02, (.06+i*.02)*sign]]) for i, ray in enumerate(foot._RAYS)}
    ref["Talus."+side] = np.array([[0., .05, .10*sign]])
    # The same longitudinal coordinate can be proximal on one ray and
    # distal on another. Keep proximal leg weights intact on both sides.
    p = np.array([[.01, .02, .09], [.08, .02, .06], [.08, .02, .14],
                  [.14, .02, .07], [.06, .12, .08], [.02, .02, .09]]) * [1., 1., sign]
    w = np.tile([.1, .1, .8], (len(p), 1))
    foot._drive(ref, side, .20, p, np.arange(5), w, ["calcn_"+side, "toes_"+side, "tibia_"+side])
    np.testing.assert_allclose(w.sum(axis=1), 1.)
    np.testing.assert_allclose(w[0], [1., 0., 0.])
    np.testing.assert_allclose(w[3], [0., 1., 0.])
    assert 0 < w[1, 1] < .5 < w[2, 1] < 1
    np.testing.assert_array_equal(w[4:], [[.1, .1, .8]]*2)


def test_only_an_internal_gap_between_matching_slips_can_be_interpolated():
    keys = [f"Middle phalanx of {r} finger of foot.r" for r in foot._RAYS]
    ref = {k: np.array([[0., 0., j], [1., 1., j+1]]) for j, k in enumerate(keys)}
    markers = {"Tissue.er": (keys[1], np.array([.2, .1, 1.2])),
               "Tissue.e1r": (keys[3], np.array([.4, .1, 3.6]))}
    guesses = [v for v in foot._bindings(markers, ref, "r") if v[-1]]
    assert len(guesses) == 1 and guesses[0][2] == keys[2]
    np.testing.assert_allclose(guesses[0][3], [.3, .1, 2.4])
    markers["Other.e1r"] = markers.pop("Tissue.e1r")
    assert not any(v[-1] for v in foot._bindings(markers, ref, "r"))


def test_surface_projection_includes_edges_and_degenerate_faces():
    tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], np.zeros((3, 3))])
    np.testing.assert_allclose(foot._closest(np.array([.2, .3, 1.]), tri), [.2, .3, 0.])
    np.testing.assert_allclose(foot._closest(np.array([1., 1., 0.]), tri), [.5, .5, 0.])


@pytest.mark.parametrize("dtype", ["f4", "f8"])
def test_batched_projection_keeps_scalar_ties_and_degenerate_edges(dtype):
    # At the origin the first triangle's interior and the collapsed second
    # triangle are equidistant. The original search visits all edges first.
    tri = np.array([[[-2, -2, 1], [2, -2, 1], [0, 2, 1]], [[0, 0, -1]]*3], dtype=dtype)
    p = np.array([[0, 0, 0], [0, 0, 2], [3, -3, 1], [0, -3, 1]], dtype=dtype)
    expected = np.array([[0, 0, -1], [0, 0, 1], [2, -2, 1], [0, -2, 1]], dtype=dtype)
    result = foot._closest(p, tri)
    assert result.dtype == p.dtype and result.shape == p.shape
    np.testing.assert_array_equal(result, expected)
    for point, answer in zip(p, expected):
        np.testing.assert_array_equal(foot._closest(point, tri), answer)
    assert foot._closest(p[:0], tri).shape == (0, 3)


def test_clearance_across_point_batches():
    vertices = np.array([[0., 0., 0.], [.1, 0., 0.], [0., .1, 0.], [0., 0., .1]])
    tri = vertices[[[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]]
    # Mostly outside the tetrahedron, but within its bounding box.
    points = np.tile([.08, .08, .08], (4100, 1))
    points[[0, -1]] = [[.01, .02, .03], [.05, .015, .01]]
    adjusted = foot._clearance(points.copy(), {"bone": tri})
    np.testing.assert_allclose(adjusted[[0, -1]], [[.002, .02, .03], [.05, .015, .002]])
    np.testing.assert_array_equal(adjusted[1:-1], points[1:-1])
