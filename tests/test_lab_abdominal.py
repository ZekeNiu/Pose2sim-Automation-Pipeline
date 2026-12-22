"""Display-only abdominal wall, using only the bundled atlas."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui import lab_abdominal, lab_anatomy
from pose2sim_pipeline_gui.lab_atlas import ATLAS, Skin, _binding_markers, tracks_for
from pose2sim_pipeline_gui.lab_muscle_colors import MuscleColors


LINE = "Linea alba"
PARTS = ("Rectus abdominis muscle.l", "Rectus abdominis muscle.r", LINE)


@pytest.fixture
def skin():
    with np.load(ATLAS, allow_pickle=False) as package:
        atlas = dict(package)
    ids = np.array([list(atlas["keys"]).index(k) for k in PARTS])
    owners = np.repeat(ids, np.diff(atlas["face_bounds"][ids]).ravel())
    rows = np.concatenate([np.arange(*atlas["face_bounds"][i]) for i in ids])
    vertices, faces = np.unique(atlas["faces"][rows], return_inverse=True)
    tracks = dict(anatomy_version=lab_anatomy._VERSION, anatomy_keys=np.array(["glmed1_r"]),
                  anatomy_length_mm=np.array([[83., 91.]]), anatomy_wrap_disagreement_m=np.zeros(1))
    return Skin(atlas, tracks, None, None, atlas["normals"][vertices], atlas["vertices"][vertices],
                owners, faces.reshape(-1, 3), atlas["face_tendon"][rows])


def test_linea_alba_is_a_selectable_tendon_layer_without_a_muscle_measurement(skin):
    atlas = skin.atlas
    i = list(atlas["keys"]).index(LINE)
    assert atlas["labels"][i] == "腹白线" and atlas["regions"][i] == "躯干"
    assert atlas["sides"][i] == "" and atlas["kinds"][i] == "tendon"
    assert not skin.indices([LINE], True, False)
    ((tendon, active, faces, owner),) = skin.indices([LINE], False, True, LINE)
    assert tendon and active and np.all(owner == i)
    assert len(faces) == 338 and len(np.unique(faces)) == 171
    assert not tracks_for(skin.tracks, LINE)
    colors = MuscleColors(skin)
    assert all(colors.unit_at(v) is None for v in np.unique(faces))


def _segments(points, faces, y):
    tri = points[faces]
    mask = tri[:, :, 1] < y
    t, k = np.where(mask != np.roll(mask, 1, axis=1))
    p, q = tri[t, k], tri[t, k - 1]
    fraction = (y - p[:, 1]) / (q[:, 1] - p[:, 1])
    cut = p + fraction[:, None] * (q - p)
    return cut[:, [0, 2]].reshape(-1, 2, 2)


def _touches(muscle, line):
    def cross(u, v):
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    a, b = muscle.transpose(1, 0, 2)[:, :, None]
    c, d = line.transpose(1, 0, 2)
    return np.any((cross(b - a, c - a) * cross(b - a, d - a) < 0)
                  & (cross(d - c, a - c) * cross(d - c, b - c) < 0))


def test_linea_alba_contacts_both_rectus_surfaces_without_moving_either(skin):
    before = skin.neutral.copy()
    wall = lab_abdominal.prepare(skin)
    other = np.ones(len(before), bool)
    other[wall.ids] = False
    np.testing.assert_array_equal(before[other], skin.neutral[other])
    assert np.max(np.linalg.norm(before - skin.neutral, axis=1)) < .0025
    faces = [skin.faces[skin.owners == list(skin.atlas["keys"]).index(k)] for k in PARTS]
    # Test actual contour intersections, not only projected widths.
    for y in [*np.linspace(.865, 1.227, 61), 1.19125]:
        left, right, line = [_segments(skin.neutral.astype(float), f, y) for f in faces]
        assert _touches(left, line) and _touches(right, line), y


def test_pose_is_driven_by_both_final_surfaces_without_frame_history(skin):
    wall = lab_abdominal.prepare(skin)
    rot = Rotation.from_euler("xyz", [37., 113., -41.], degrees=True).as_matrix()
    for stretch in (1.1, .9, 1.1):
        transform = rot @ np.diag([1., 1., stretch])
        points = skin.neutral @ transform.T + [.3, -.7, 1.2]
        expected = points.copy()
        points[wall.ids] = np.nan
        normals = np.zeros_like(points)
        wall.apply(points, normals)
        np.testing.assert_allclose(points, expected, atol=2.e-6)
        np.testing.assert_allclose(np.linalg.norm(normals[wall.ids], axis=1), 1., atol=1.e-6)
        first = points.copy()
        wall.apply(points, normals)
        np.testing.assert_array_equal(points, first)


@pytest.mark.parametrize("missing", PARTS)
def test_atlas_without_complete_wall_skips_binding(skin, missing):
    skin.atlas["keys"][skin.atlas["keys"] == missing] = ""
    before = skin.neutral.copy()
    assert lab_abdominal.prepare(skin) is None
    np.testing.assert_array_equal(before, skin.neutral)


def test_rectus_origin_uses_verified_left_coordinates_and_keeps_the_source_label(skin):
    atlas = skin.atlas
    left = "Rectus abdominis muscle.ol"
    i = list(atlas["attachment_keys"]).index(left)
    bone, center = _binding_markers(atlas)[left]
    assert bone == "Costal cartilage of fifth rib.l" and center[2] < 0
    assert atlas["attachment_bones"][i] == "Costal cartilage of fifth rib.r"
    # A conflicting label without independent geometric agreement is ignored.
    atlas["attachment_centers"][i, 0] -= .01
    assert left not in _binding_markers(atlas)


def test_rectus_pubic_patch_follows_pelvis_without_immobilising_long_seam(skin):
    from pose2sim_pipeline_gui.lab_tissue import Footprints, describe

    atlas = skin.atlas
    owners = np.unique(skin.owners)
    bones = ["pelvis", "torso"]
    skin.tracks["rig_names"] = np.array(bones)
    weights = np.full((len(skin.neutral), 2), .5)
    tissues, tendon, fixed = describe(skin, owners, skin.neutral, weights, bones, None, None)
    binding = Footprints.prepare(skin, tissues)
    pose = np.repeat(np.eye(4)[None, :3], 2, axis=0)
    pose[0, :, 3] = [.007, -.015, .004]
    points = skin.neutral.copy()
    binding.apply(pose, points)
    for key in PARTS[:2]:
        tissue = tissues[list(atlas["keys"]).index(key)]
        y = skin.neutral[tissue.vertices, 1]
        pubis = np.arange(tissue.vertices.start, tissue.vertices.stop)[y < y.min() + .005]
        assert len(pubis) > 2 and tendon[pubis].all() and fixed[pubis].all()
        np.testing.assert_allclose(points[pubis], skin.neutral[pubis] + pose[0, :, 3], atol=1.e-6)
        assert not fixed[tissue.vertices][np.abs(y - np.mean([y.min(), y.max()])) < .05].any()


@pytest.mark.parametrize("scale, shift", [(.82, -.020), (1.08, .016)])
def test_wall_follows_actual_anterior_surface_with_either_sign_and_preserves_pubis(skin, scale, shift):
    atlas = skin.atlas
    assert atlas["costal_reference"].shape == (8106, 3)
    parts = [atlas["costal_reference"]]
    for i, name in enumerate(atlas["names_en"]):
        if name.endswith(("rib", "sternum", "Xiphoid process")):
            parts.append(atlas["vertices"][slice(*atlas["vertex_bounds"][i])])
    matrix = np.diag([scale, .93 * scale, 1.05 * scale])
    offset = np.array([-.042, .071, .025])
    target = np.vstack(parts) @ matrix.T + offset + [shift, 0., 0.]
    xyz = skin.neutral
    names = np.array(["Rectus abdominis muscle"] * len(xyz))
    coarse = xyz @ matrix.T + offset
    pelvis = coarse + [.025, -.009, .002]
    blend = np.clip((xyz[:, 1:2] - .95) / .2, 0, 1)
    fit = lab_abdominal.costal_fit(atlas, target, (matrix, offset), names, xyz, pelvis, blend, coarse)
    for key in PARTS:
        rows = np.unique(skin.faces[skin.owners == list(atlas["keys"]).index(key)])
        upper = rows[xyz[rows, 1] >= xyz[rows, 1].max() - .012]
        lower = rows[xyz[rows, 1] <= xyz[rows, 1].min() + .012]
        np.testing.assert_array_equal(fit[lower], pelvis[lower])
        err = fit[upper] - coarse[upper] - [shift, 0., 0.]
        assert np.median(np.linalg.norm(err, axis=1)) < .002


def test_lateral_fit_uses_rib_neighbours_and_ignores_hip_markers(skin):
    atlas = skin.atlas
    name = "Internal abdominal oblique muscle"
    idx = list(atlas["keys"]).index(name + ".r")
    xyz = atlas["vertices"][slice(*atlas["vertex_bounds"][idx])]
    names = np.full(len(xyz), name)
    cage = [atlas["costal_reference"]]
    for i, label in enumerate(atlas["names_en"]):
        if label.endswith("rib"):
            cage.append(atlas["vertices"][slice(*atlas["vertex_bounds"][i])])
    lower_ribs = np.vstack(cage)
    pelvis = xyz + [.015, .005, .015]
    blend = np.clip((xyz[:, 1:2] - .95) / .2, 0, 1)
    args = ((np.eye(3), np.zeros(3)), names, xyz, pelvis, blend, xyz)
    assert lab_abdominal.costal_fit(atlas, np.empty((0, 3)), *args) is None
    fitted = lab_abdominal.costal_fit(atlas, lower_ribs, *args)
    for suffix in ("or", "o2r", "o4r"):
        marker = list(atlas["attachment_keys"]).index(name + "." + suffix)
        d = np.linalg.norm(xyz - atlas["attachment_centers"][marker], axis=1)
        center = fitted[d < d.min() + .004].mean(0)
        assert np.linalg.norm(lower_ribs - center, axis=1).min() < .003
    np.testing.assert_array_equal(fitted[xyz[:, 1] < .95], pelvis[xyz[:, 1] < .95])


def test_outer_oblique_keeps_lateral_rib_cover_when_inner_layers_move_inward(skin):
    atlas = skin.atlas
    name = "External abdominal oblique muscle"
    idx = list(atlas["keys"]).index(name + ".r")
    xyz = atlas["vertices"][slice(*atlas["vertex_bounds"][idx])].astype(float)
    names = np.full(len(xyz), name)
    torso = xyz + [0., 0., .013]
    ribs = atlas["costal_reference"] + [-.008, 0., -.005]
    blend = np.clip((xyz[:, 1:2] - .95) / .2, 0, 1)
    fit = lab_abdominal.costal_fit(atlas, ribs, (np.eye(3), np.zeros(3)), names, xyz, xyz, blend, torso)
    flank = xyz[:, 2] > .09
    assert flank.any()
    np.testing.assert_allclose(fit[flank], (xyz + blend * (torso - xyz))[flank], atol=1.e-8)
