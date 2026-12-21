"""Surface correspondence and colour semantics, without project data or OpenGL."""
from types import SimpleNamespace

import numpy as np
import pytest

from pose2sim_pipeline_gui import lab_anatomy as anatomy
from pose2sim_pipeline_gui.lab_muscle_colors import LONG, NATURAL, NATURAL_RGB, SHORT, MuscleColors


def _rgb(hex_code):
    return np.array(list(bytes.fromhex(hex_code[1:]))) / 255


@pytest.mark.parametrize("mode", ["rate", "neutral"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_both_directions_deepen_continuously_to_the_fixed_limit(mode, sign):
    colors = MuscleColors(_skin())
    samples = []
    for amount in (0, .049, .1, .25, .5, 1., 3., 6., 10., 20.):
        if mode == "rate":
            colors._rate[:, 0] = sign * amount * colors._lengths[:, 0] / 10
        else:
            colors._change[:, 0] = sign * amount
        samples.append(colors.colors(0, mode)[0])
    rgb = np.array(samples)
    np.testing.assert_allclose(rgb[:2], [NATURAL_RGB] * 2)
    contrast = rgb[:, 0] - rgb[:, 1] if sign < 0 else rgb[:, 2] - rgb[:, 0]
    assert np.all(np.diff(contrast[1:-1]) > 0)
    assert contrast[3] > .3
    assert np.all(np.diff(rgb[3:-1, 1]) < 0)
    np.testing.assert_allclose(rgb[-2:], [_rgb(SHORT if sign < 0 else LONG)] * 2)


def test_surface_pigments_never_modify_original_or_reported_measurements():
    skin = _skin()
    skin.atlas["keys"] = np.array(["Gluteus medius muscle.r", "Pectoralis minor muscle.l"])
    skin.tracks["times"] = np.array([0., .01])
    snapshot = {k: v.copy() for k, v in skin.tracks.items() if isinstance(v, np.ndarray)}
    display = {name: (True, np.array([100., 120., 90.])) for name in skin.atlas["keys"]}
    colors = MuscleColors(skin, display=display)
    baseline = colors.colors(0)
    np.testing.assert_allclose(baseline[9], NATURAL_RGB)
    colors.shoulder_active = True
    np.testing.assert_allclose(colors.colors(0)[9], _rgb(LONG))
    np.testing.assert_allclose(colors.colors(0, "rate")[9], _rgb(SHORT))
    np.testing.assert_allclose(colors.colors(0)[:9], baseline[:9])
    np.testing.assert_allclose(colors.colors(0)[12:], np.broadcast_to(NATURAL_RGB, (3, 3)))
    with pytest.raises(KeyError):
        colors.series("Pectoralis minor muscle.l")
    for name, value in snapshot.items():
        np.testing.assert_array_equal(skin.tracks[name], value)


def _skin():
    # Intentionally store the posterior path before the other two.
    paths = [np.array([[x, 1., 0.], [x, 0., 0.]]) for x in (-1, 1, 0)]
    model = dict(
        anatomy_version=anatomy._VERSION,
        anatomy_keys=np.array(["glmed3_r", "glmed1_r", "glmed2_r", "ext_BRA_l"]),
        anatomy_wrap_disagreement_m=np.zeros(4),
        anatomy_length_mm=np.array([[120., 98.], [85., 98.], [100., 98.], [105., 98.]]),
        anatomy_neutral_length_mm=np.full(4, 100.),
        anatomy_neutral_points=np.concatenate(paths),
        anatomy_neutral_bounds=np.array([[0, 2], [2, 4], [4, 6], [6, 6]]),
    )
    xyz = np.array([[x, y, z] for x in (1, 0, -1, 2, 3) for y, z in ((.5, 0.), (.6, .1), (.5, .1))])
    return SimpleNamespace(
        neutral=xyz, tracks=model, faces=np.arange(15).reshape(5, 3), owners=np.array([0, 0, 0, 1, 1]),
        tendon=np.array([False, False, False, False, True]),
        atlas=dict(keys=np.array(["Gluteus medius muscle.r", "Brachialis muscle.l"])),
    )


def test_length_and_motion_have_independent_signs_and_do_not_bridge_gaps():
    from pose2sim_pipeline_gui.lab_muscle_colors import length_velocity
    skin = _skin()
    skin.tracks["times"] = np.array([.1, .11])
    c = MuscleColors(skin)
    assert c.series("glmed1_r", "neutral")[0] < 0 < c.series("glmed1_r", "rate")[0]
    assert c.colors(0, "rate")[0, 2] > c.colors(0, "rate")[0, 0]
    assert c.colors(0, "neutral")[0, 2] < c.colors(0, "neutral")[0, 0]
    t = np.array([0., .01, .03, .8, .81, .83, 1.9])
    raw = np.array([100 + t*t, 200 - 10*t])
    raw[1, 1] = np.nan
    v = length_velocity(t, raw)
    assert v[0, 1] == pytest.approx(.02)
    np.testing.assert_allclose(v[0, [2, 3]], [.04, 1.61])
    assert np.isnan(v[1, :3]).all() and np.isnan(v[:, -1]).all()
    np.testing.assert_allclose(v[1, 3:6], -10.)


def test_velocity_plot_leaves_gap_between_valid_one_sided_slopes():
    from pose2sim_pipeline_gui.lab_anatomy_view import AnatomyView
    from pose2sim_pipeline_gui.lab_muscle_colors import length_velocity

    times = np.array([0., .2, .5, .7])
    values = length_velocity(times, np.array([[10., 11., 13., 15.]]))[0]
    np.testing.assert_allclose(values, [5., 5., 10., 10.])
    graph = SimpleNamespace(update=lambda: None)
    view = SimpleNamespace(
        studio=SimpleNamespace(muscle_graph=graph, record=SimpleNamespace(times=times), index=0),
        curves=[SimpleNamespace(key="test", label="test")],
        unit=SimpleNamespace(currentData=lambda: "rate"),
        colors=SimpleNamespace(series=lambda key, mode: values),
        title=SimpleNamespace(setText=lambda title: None),
        legend=SimpleNamespace(set_entries=lambda *args: None),
    )
    AnatomyView.plot(view, 0, 4)
    assert graph.samples[2] == (.5, None)
    assert len(graph.samples) == 5


def test_regional_color_uses_each_path_and_preserves_the_raw_series():
    skin = _skin()
    colors = MuscleColors(skin)
    assert colors.colors(0, "natural") is None
    np.testing.assert_array_equal(colors.series("glmed1_r", "natural"), [85., 98.])
    np.testing.assert_array_equal(colors.series("glmed1_r", "neutral"), [-15., -2.])
    np.testing.assert_array_equal(colors.series("glmed3_r", "neutral"), [20., -2.])
    rgb = colors.colors(0, "neutral")
    assert rgb.dtype == np.float32 and rgb.flags.c_contiguous and rgb.shape == (15, 3)
    np.testing.assert_allclose(rgb[[0, 3, 6, 12]], list(map(_rgb, (SHORT, NATURAL, LONG, NATURAL))), atol=1e-7)
    assert rgb[9, 2] > rgb[9, 0] and rgb[9, 0] > _rgb(LONG)[0]
    assert [colors.unit_at(i) for i in (0, 3, 6, 9, 12)] == ["glmed1_r", "glmed2_r", "glmed3_r", "ext_BRA_l", None]
    assert colors.series("glmed3_r")[0] == 20.0  # only the RGB mapping saturates


@pytest.mark.parametrize("bad_geometry", ["reversed", "missing", "collapsed"])
def test_never_average_away_opposed_bundles_when_no_supported_partition(bad_geometry):
    skin = _skin()
    if bad_geometry == "reversed":
        skin.tracks["anatomy_neutral_points"][:, 0] *= -1
    elif bad_geometry == "collapsed":
        skin.neutral[:, 0] = 0.
    else:
        del skin.tracks["anatomy_neutral_points"]
    colors = MuscleColors(skin)
    assert colors.unit_at(0) is None
    np.testing.assert_allclose(colors.colors(0)[0], NATURAL_RGB, atol=1e-7)
    assert colors.colors(1)[0, 0] > NATURAL_RGB[0]


def test_missing_and_untrusted_data_never_use_a_different_reference():
    skin = _skin()
    skin.tracks["anatomy_neutral_length_mm"][0] = 0
    skin.tracks["anatomy_length_mm"][1, 0] = np.nan
    colors = MuscleColors(skin)
    assert np.isnan(colors.series("glmed3_r")).all()
    assert np.isnan(colors.series("glmed1_r")[0])
    np.testing.assert_allclose(colors.colors(0)[[0, 6]], [NATURAL_RGB] * 2, atol=1e-7)
    skin.tracks["anatomy_wrap_disagreement_m"][0] = .002
    colors = MuscleColors(skin)
    assert colors.unit_at(0) is None
    np.testing.assert_allclose(colors.colors(1)[0], NATURAL_RGB, atol=1e-7)
    del skin.tracks["anatomy_neutral_length_mm"]
    assert np.isnan(MuscleColors(skin).series("ext_BRA_l")).all()


@pytest.mark.parametrize("sign", [-1, 1])
def test_sub_display_changes_do_not_flip_a_whole_surface_or_modify_the_curves(sign):
    skin = _skin()
    del skin.tracks["anatomy_neutral_points"]
    rgb = []
    for opposite in (0., .001, .049, .051, .275, .5, 2.):
        skin.tracks["anatomy_length_mm"][:3, 0] = 100 + sign * np.array([8., 4., -opposite])
        colors = MuscleColors(skin)
        rgb.append(colors.colors(0)[0])
        assert colors.series("glmed2_r")[0] == pytest.approx(-sign * opposite)
    np.testing.assert_allclose(rgb[0], rgb[1], atol=1e-7)
    np.testing.assert_allclose(rgb[0], rgb[2], atol=1e-7)
    assert np.linalg.norm(rgb[2] - NATURAL_RGB) > .2
    np.testing.assert_allclose(rgb[3:], [NATURAL_RGB] * 4, atol=1e-7)


def test_near_neutral_and_an_untracked_belly_share_the_natural_material():
    skin = _skin()
    skin.tracks["anatomy_length_mm"][:3, 0] = [99.951, 100., 100.049]
    skin.atlas["keys"][1] = "Unmapped muscle.l"
    colors = MuscleColors(skin)
    np.testing.assert_allclose(colors.colors(0), [NATURAL_RGB] * 15, atol=1e-7)
    np.testing.assert_allclose(colors.series("glmed3_r"), [-.049, -2.])


def test_quadriceps_bellies_follow_position_even_when_lengthening_or_shortening():
    skin = _skin()
    skin.atlas["keys"] = np.array(["Rectus femoris muscle.r", "Vastus lateralis muscle.r",
                                   "Vastus intermedius muscle.r", "Vastus medialis muscle.r"])
    skin.owners = np.array([0, 1, 2, 3, 3])
    skin.tracks["anatomy_keys"] = np.array(["vasmed_r", "vasint_r", "vaslat_r", "recfem_r"])
    # Rectus femoris is still shorter than neutral while lengthening, and
    # all three vasti are still longer than neutral while shortening.
    skin.tracks["anatomy_length_mm"] = np.array([[116., 111.], [112., 108.], [108., 102.], [96., 97.]])
    colors = MuscleColors(skin)
    assert [colors.unit_at(i) for i in (0, 3, 6, 9)] == ["recfem_r", "vaslat_r", "vasint_r", "vasmed_r"]
    for frame in range(2):
        rgb = colors.colors(frame)
        assert rgb[0, 0] > NATURAL_RGB[0] and rgb[0, 2] < NATURAL_RGB[2]
        assert (rgb[3:12, 2] > rgb[3:12, 0]).all()
        np.testing.assert_allclose(rgb[12:], [NATURAL_RGB] * 3, atol=1e-7)
