import numpy as np
import pytest

from pose2sim_pipeline_gui.live_geometry import Camera, triangulate
from scripts.async_geometry import Observations, reconstruct, static
from scripts.audit_async_reconstruction import angles, evaluate
from scripts.audit_motion_chain import MARKERS, leg


def make_view(x, t, motion):
    camera = Camera.from_table(dict(size=[1280, 720], rotation=[.03, -.04, .01],
                                    matrix=[[800., 0., 640.], [0., 810., 360.], [0., 0., 1.]],
                                    distortions=[-.01, .002, 0., 0.], translation=[-x, 0., 0.]))
    import cv2
    uv = cv2.projectPoints(motion(t), np.array([.03, -.04, .01]), np.array([-x, 0., 0.]),
                           camera.matrix, camera.distortion)[0]
    return Observations(camera, t, uv, 1/60)


def moving(t):
    return np.column_stack((t-.25, .1*t, 4.+.3*t))


def test_same_triangulation_in_xyz_and_export_axes():
    t = np.arange(20)/60
    a, b = (make_view(x, t, moving) for x in (-1., 1.))
    pa, pb = a.rectify(), b.rectify()
    x = static(a, b, pa, pb)
    assert np.allclose(x[:, 0], moving(t))
    for i in (0, 7, 19):
        real, _ = triangulate({"a": a.camera, "b": b.camera},
                              {"a": {"LHip": a.uv[i, 0]}, "b": {"LHip": b.uv[i, 0]}}, 15.)
        np.testing.assert_allclose(x[i, 0, [1, 2, 0]], real["LHip"], atol=1e-9)
    assert np.isnan(static(a, a, pa, pa)).all()
    pb[5, 0, 1] += 200
    assert np.isnan(static(a, b, pa, pb)[5]).all()


def test_actual_sample_times_and_analytic_angle():
    t = np.arange(60)/60
    xyz, theta = leg(t, 1.8)
    np.testing.assert_allclose(angles(xyz, MARKERS)[:, 0], theta, atol=1e-9)
    def accelerated(t):
        return moving(t) + np.column_stack((.25*t*t, -.2*t*t, .3*t*t))
    for method, motion in (("velocity", moving), ("quadratic", accelerated)):
        a = make_view(-1., t, motion)
        b = make_view(1., t + .007 + .00025*np.sin(13*t), motion)
        pred, _ = reconstruct(a, b, np.arange(4, len(t)-4))
        np.testing.assert_allclose(pred[method][:, 0], motion(t[4:-4]), atol=1e-7)


def test_absent_observations_missing_ticks_and_bounds():
    t = np.arange(24)/60
    a = make_view(-1., t, moving)
    b = make_view(1., np.delete(t, 7) + .008, moving)
    b.uv[12] = np.nan
    b.uv[17] = [1281, 50]
    pred, _ = reconstruct(a, b, np.arange(len(t)))
    for name, xyz in pred.items():
        assert np.isnan(xyz[0]).all()
        if name != "nearest":
            assert np.isnan(xyz[[7, 13, 18]]).all()
            assert np.isfinite(xyz[4]).all()
    with pytest.raises(ValueError):
        make_view(1., np.array([0., .033, .033]), moving)


def test_no_sample_leaks_from_other_views_and_no_extrapolation():
    t = np.arange(40)/60
    first, second = make_view(-1., t, moving), make_view(1., t, moving)
    keep = np.arange(0, len(t), 2)
    def fit():
        b = Observations(second.camera, t[keep], second.uv[keep], 1/30)
        return reconstruct(first, b, np.arange(1, len(t), 2))[0]
    x = fit()
    second.uv[1::2] = np.nan
    y = fit()
    for name in x:
        np.testing.assert_allclose(x[name], y[name], equal_nan=True)
        assert np.isnan(x[name][-1]).all()
        assert np.isfinite(x[name][4]).all()


def test_exclusions_stay_in_denominator_and_peak_comparison_uses_same_support():
    target = np.array([[1.], [7.], [3.], [2.]])
    drop = np.array([[1.], [np.nan], [3.], [2.]])
    methods = {"nearest": target+1., "other": drop}
    report = evaluate([(target, methods, dict(nearest=.1, other=.2), np.arange(4)/30)])
    assert report["other"]["eligible"] == 4
    assert report["other"]["available"] == 3
    assert report["nearest"]["common"]["n"] == 3
    assert report["other"]["peak"]["mae"] == 0
    assert report["nearest"]["peak"]["mae"] == pytest.approx(1.)
    assert report["other"]["peak_window"]["n"] == 1
    assert report["other"]["fallback"]["n"] == 4
    assert report["other"]["fallback"]["mae"] == pytest.approx(.25)
