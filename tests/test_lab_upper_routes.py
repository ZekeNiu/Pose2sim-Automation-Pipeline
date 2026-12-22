"""Independent guide checks, using only the shipped atlas and synthetic motion."""
from threading import Event

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_atlas import ATLAS, _binding_markers
from pose2sim_pipeline_gui.lab_shoulder import GH_CENTERS, _mirror, _phase
from pose2sim_pipeline_gui.lab_upper_routes import _back_guides, _long_head, _sheet


def _rotate(angles, centre, axis="z"):
    r = Rotation.from_euler(axis, angles, degrees=True).as_matrix()
    return np.concatenate((r, (centre - r @ centre)[:, :, None]), axis=2)


def test_plane_and_axial_rotation_modulate_elevation_without_driving_it():
    neutral = np.zeros(3)
    torso = _rotate(np.zeros(361), neutral)
    clavicle = np.array([-.060, .015, .135])
    spin = _rotate(np.arange(-180, 181), neutral, "y")
    np.testing.assert_array_equal(_phase(torso, spin, _mirror("r"), clavicle), 0.)
    lift = _rotate(np.full(len(spin), 95.), neutral)
    flexion = _phase(torso, lift, _mirror("r"), clavicle)
    lateral = _rotate(np.full(len(spin), -95.), neutral, "x")
    abduction = _phase(torso, lateral, _mirror("r"), clavicle)
    assert .001 < abs(flexion[0] - abduction[0]) < .08
    twisted = lift[:, :, :3] @ spin
    phase = _phase(torso, twisted, _mirror("r"), clavicle)
    assert .01 < np.ptp(phase) <= .05
    assert np.max(np.abs(np.diff(phase))) < .001
    # At/near the antipode, the phase must stay finite and independent
    # of a discontinuous choice of swing axis.
    extreme = _rotate(np.linspace(179., 181., len(spin)), neutral)[:, :, :3] @ spin
    top = _phase(torso, extreme, _mirror("r"), clavicle)
    assert np.all((top > .999) & (top <= 1.))
    np.testing.assert_allclose(top[180], 1., atol=1.e-12)


@pytest.mark.parametrize("side", ("r", "l"))
def test_long_head_slides_with_the_shaft_while_origin_stays_on_the_blade(side):
    with np.load(ATLAS, allow_pickle=False) as data:
        atlas = dict(data)
    keys = list(atlas["keys"])
    start = _binding_markers(atlas)["Long head of biceps brachii.o" + side][1]
    i = keys.index("Long head of biceps brachii." + side)
    lo, hi = atlas["vertex_bounds"][i]
    source = atlas["vertices"][lo:hi]
    faces = atlas["faces"][slice(*atlas["face_bounds"][i])] - lo
    j = keys.index("Humerus." + side)
    tree = cKDTree(atlas["vertices"][slice(*atlas["vertex_bounds"][j])])
    centre = GH_CENTERS[side]
    angles = np.linspace(0., 165., 24)
    arm = _rotate(angles, centre)
    blade = _rotate(.15 * angles, centre)

    def guide(arm, blade, stop=None):
        return _long_head(side, slice(0, len(source)), faces, source, source, start,
                          lambda bone, p: p, centre, arm, blade, stop or Event())

    route = guide(arm, blade)
    assert route is not None
    near = tree.query(source[route.part])[0] < .005
    assert near.sum() > 10
    local = (route.samples - arm[:, None, :, 3]) @ arm[:, :, :3]
    assert tree.query(local[:, near])[0].max() < .014
    tip = np.linalg.norm(source[route.part] - start, axis=1).argmin()
    assert route.mobility[tip] == 0.
    assert np.all((route.mobility >= 0.) & (route.mobility <= 1.))
    assert np.any(route.mobility[near] > 0.)
    target = blade @ np.append(source[route.part[tip]], 1.)
    np.testing.assert_allclose(route.samples[:, tip], target, atol=2.e-7)
    assert np.linalg.norm(np.diff(route.samples, axis=0), axis=2).max() < .025
    # Rigid placement in a different laboratory must produce the same guide.
    r = Rotation.from_euler("yx", [.61, -.29]).as_matrix()
    shift = np.array([.43, .56, -.37])
    def place(poses):
        placed = r @ poses
        placed[:, :, 3] += shift
        return placed
    other = guide(place(arm), place(blade))
    np.testing.assert_allclose(other.samples, route.samples @ r.T + shift, atol=3.e-7)
    cancel = Event()
    cancel.set()
    assert guide(arm, blade, cancel) is None


@pytest.mark.parametrize("reverse", (True, False))
def test_ld_orients_variable_point_counts_and_rejects_a_moving_insertion(reverse):
    centre = np.array([0., 1.4, .15])
    arm = _rotate([0., 90.], centre)
    torso = _rotate([0., 0.], centre)
    tip = centre + [0., -.03, 0.]
    anchor = centre + [-.08, -.25, -.15]
    guide = centre + [-.06, -.11, -.07]
    rest = np.array([tip, anchor])
    raised = np.array([arm[1] @ np.append(tip, 1.), guide, anchor])
    if reverse:
        rest, raised = rest[::-1], raised[::-1]
    tracks = dict(anatomy_keys=["LD_L2_r"], anatomy_neutral_points=rest,
                  anatomy_neutral_bounds=np.array([[0, 2]]), anatomy_points=np.vstack((rest, raised)),
                  anatomy_bounds=np.array([[[0, 2], [2, 5]]]), anatomy_length_mm=np.array([[254., 300.]]))
    for value in tracks.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    def sample():
        return _back_guides(tracks, "r", centre, arm, torso, Event())
    reference, motion = sample()
    np.testing.assert_allclose(reference[0], tip, atol=1.e-7)
    np.testing.assert_allclose(reference[-1], anchor, atol=1.e-7)
    np.testing.assert_allclose(motion[0], 0., atol=1.e-7)
    np.testing.assert_allclose(motion[1, 0], [.03, .03, 0.], atol=1.e-7)
    np.testing.assert_allclose(motion[:, -1], 0., atol=1.e-7)
    assert _back_guides(tracks, "l", centre, arm, torso, Event()) is None
    tracks["anatomy_points"] = tracks["anatomy_points"].copy()
    tracks["anatomy_points"][4 if reverse else 2, 0] += .02
    assert sample() is None


def test_sheet_filters_displacement_without_moving_either_footprint():
    neutral = np.array([[0., 0., 0.], [-.04, -.04, 0.], [-.09, -.11, .01], [-.1, -.13, 0.]])
    faces = np.array([[0, 1, 2], [1, 2, 3]])
    traction = np.array([[1.], [.7], [.1], [0.]])
    arm = _rotate([0., 70.], [.01, .04, 0.])
    torso = _rotate([0., 0.], [0., 0., 0.])
    blade = _rotate([0., 15.], [0., 0., 0.])
    anchors = np.column_stack((neutral, np.ones(4)))
    guides = neutral, np.zeros((2, len(neutral), 3))
    route = _sheet(slice(0, 4), faces, neutral, np.arange(4) == 0, np.arange(4) == 3,
                   anchors, traction, 1 - traction, guides, arm, blade, torso)
    points = neutral.copy()
    route.apply(0, points)
    np.testing.assert_allclose(points, neutral, atol=1.e-7)
    route.apply(1, points)
    np.testing.assert_allclose(points[[0, 3]], neutral[[0, 3]], atol=1.e-7)
    assert np.linalg.norm(points[1:3] - neutral[1:3]) > .001
