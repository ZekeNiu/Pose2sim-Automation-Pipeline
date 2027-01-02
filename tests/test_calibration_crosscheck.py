"""Synthetic controls for calibration diagnostics. No device or project input."""

import json

import cv2
import numpy as np
import pytest
from test_realtime_calibration import project, rig
from test_realtime_board import placements
from test_realtime_calibration_flow import flow, wait  # noqa: F401

from pose2sim_pipeline_gui import realtime_calibration_fit as fit
from pose2sim_pipeline_gui.realtime_calibration_core import candidate, profiles
from pose2sim_pipeline_gui.realtime_calibration_checks import (
    _holdout_error, _radial_check, lens_crosscheck, lens_geometry, lens_summary,
)


def lens_data():
    c = rig()["cam01"]
    xyz = np.column_stack((np.mgrid[1:8, 1:5].T.reshape(-1, 2) * [.035, -.035], np.zeros(28)))
    rows = []
    for i in range(12):
        r = cv2.Rodrigues(np.array([.13 * (i % 4), -.18 * (i % 3), .03 * i]))[0]
        world = xyz @ r.T + [.135 * (i % 4 - 1.5), .12 * (i % 3 - 1), .01 * i]
        rows.append(fit.Detection(xyz, project(c, world)))
    return c, rows


def test_exact_intrinsics_are_unchanged_and_all_views_are_held_once():
    c, observations = lens_data()
    _, k, d, *_ = fit._lens_fit(c.size, observations)
    labels = [i * 2 for i in range(1, 13)]
    solved, report = fit.fit_intrinsics(c.size, observations, view_ids=labels)
    np.testing.assert_array_equal(k, solved.matrix)
    np.testing.assert_array_equal(d.ravel(), solved.distortion)
    check = report["crosscheck"]
    assert [row["view"] for row in report["per_view"]] == labels
    assert [row["view"] for row in check["per_view"]] == labels
    assert check["count"] == 12 * 14 and check["p95_px"] < .001
    assert check["review_views"] == [] and not check["unavailable"]
    assert "12/12" in lens_summary(report)
    json.dumps(report, allow_nan=False)


def test_held_pixel_cannot_move_the_pose_and_sparse_data_stays_eligible():
    c, observations = lens_data()
    example = observations[0]
    previous = _holdout_error(example, c.matrix, c.distortion)
    # First corner is on the top row of a Y-up board and has odd parity.
    example.uv[0, 0] += 8
    after = _holdout_error(example, c.matrix, c.distortion)
    assert after[0] == pytest.approx(8.)
    np.testing.assert_array_equal(after[1:], previous[1:])
    ids = [0, 1, 2, 10, 21, 27]
    sparse = fit.Detection(example.xyz[ids], example.uv[ids])
    assert len(_holdout_error(sparse, c.matrix, c.distortion)) == 2


def test_missing_crosscheck_is_explicit_and_never_fabricates_error():
    c, samples = lens_data()
    check = lens_crosscheck(c.size, samples, list(range(1, 13)),
                            lambda *_: (_ for _ in ()).throw(ValueError("no pose")))
    assert len(check["unavailable"]) == 12
    assert not check["count"] and "p95_px" not in check
    assert "未完成" in lens_summary({"crosscheck": check})
    assert not lens_summary({"rms_px": .8})


def test_view_outlier_locates_the_original_capture_without_trimming():
    c, observations = lens_data()
    observations[2].uv[1::2, 0] += 5
    saved = observations[2].uv.copy()
    report = lens_crosscheck(c.size, observations, list(range(10, 22)), fit._lens_fit)
    assert 12 in report["review_views"]
    assert len(report["per_view"]) == 12 and "12" in lens_summary({"crosscheck": report})
    np.testing.assert_array_equal(saved, observations[2].uv)
    observations[2].uv[1::2, 0] += 90
    with pytest.raises(ValueError):
        fit.fit_intrinsics(c.size, observations)


def test_bad_geometry_is_rejected_even_if_mean_error_is_small():
    c, observations = lens_data()
    observations[0].uv[2] = observations[0].uv[0]
    with pytest.raises(ValueError, match="板位 1"):
        fit.fit_intrinsics(c.size, observations)
    # Radial derivative is positive at zero and at the endpoint but folds in between.
    with pytest.raises(ValueError, match="折返"):
        _radial_check(np.array([-2., 1., 0., 0., 0.]), 1.5)
    assert _radial_check(np.array([-2., 1., 0., 0., 0.]), .05) > 0
    # A frontal plane seen only from the same viewpoint cannot separate focal
    # length from depth. Check the Jacobian directly, bypassing coverage guards.
    with pytest.raises(ValueError, match="无法分别"):
        lens_geometry(c.matrix, c.distortion, observations, [np.zeros(3)] * 12,
                      [np.array([0., 0., 1.])] * 12, list(range(12)))


def test_joint_static_constraints_resolve_ambiguous_origin_and_keep_its_axes(monkeypatch):
    cams = rig()
    rows = list(placements(cams))
    original = fit._planar_pose
    expected, _ = fit.fit_board(cams, rows, origin=1)

    def ambiguous(camera, obs):
        if obs is rows[1]["cam02"]:
            raise fit._AmbiguousPose("双解")
        return original(camera, obs)

    monkeypatch.setattr(fit, "_planar_pose", ambiguous)
    with pytest.raises(ValueError, match="两个接近"):
        fit.fit_board(cams, [rows[1]])
    with pytest.raises(ValueError, match="两个接近"):
        fit.fit_board(cams, [rows[0], rows[0], rows[1]])
    solved, quality = fit.fit_board(cams, rows, origin=1)
    assert quality["resolved_placements"] == [2]
    assert set(quality["placement_fit"]) == {"1", "2", "3"}
    for k in expected:
        np.testing.assert_allclose(solved[k].extrinsic, expected[k].extrinsic, atol=1e-6)
    rows[1]["cam02"].uv[:, 1] += 100
    with pytest.raises(ValueError, match="板位 2"):
        fit.fit_board(cams, rows, origin=1)


def test_noisy_ambiguous_board_requires_distinct_support_and_passes_independent_points():
    from scripts.audit_scene_constraints import boards
    from scripts.audit_wand_calibration import synthetic
    from pose2sim_pipeline_gui.live_geometry import Camera

    lenses, truth, _, _, _, check, check_uv = synthetic(115, 0)
    cameras = {str(i): Camera(size, *lens, np.eye(3, 4), np.zeros(3))
               for i, (size, lens) in enumerate(zip(((1080, 1920), (1280, 720)), lenses))}
    rows = boards(lenses, truth, 115, 1.)
    fitted, report = fit.fit_board(cameras, rows)
    assert report["resolved_placements"]
    from scripts.audit_joint_calibration import triangulate
    from scipy.spatial.distance import pdist

    points, valid = triangulate(lenses, np.array([fit._pose(v) for v in fitted.values()]), check_uv)
    assert valid.all()
    assert np.percentile(np.abs(pdist(points) - pdist(check)), 95) < .01


def test_scene_reject_reports_original_number_around_hidden_points():
    cams = rig()
    xyz = np.array(fit.reference_layout([.18, .15, .09], frame=True))
    pixels = {k: project(v, xyz).tolist() for k, v in cams.items()}
    pixels["cam01"][0] = None
    pixels["cam01"][7][0] += 40.
    with pytest.raises(ValueError, match="第 8 点"):
        fit.fit_scene(cams, pixels, xyz * 1000, allow_hidden=True)


def test_copied_corners_do_not_cross_the_holdout_boundary():
    c, samples = lens_data()
    duplicate = fit.Detection(samples[0].xyz[::-1], samples[0].uv[::-1])
    with pytest.raises(ValueError, match="重复"):
        fit.fit_intrinsics(c.size, [*samples, duplicate])


def test_each_fold_excludes_all_its_own_observations():
    c, samples = lens_data()
    train_ids = []
    indices = {id(v): i for i, v in enumerate(samples)}

    def solve(size, train):
        train_ids.append({indices[id(v)] for v in train})
        return fit._lens_fit(size, train)

    result = lens_crosscheck(c.size, samples, list(range(12)), solve)
    assert not result["unavailable"]
    assert train_ids == [set(range(12)) - set(range(i, i + 4)) for i in (0, 4, 8)]


def test_no_stale_board_confirmation_or_write_on_capture_edit(flow):
    d, _, views, applied, _, _ = flow
    d._use_lens(rig(), profiles(views), {})
    d.show_method("board")
    d.next_btn.click()
    wait(d)
    d.next_btn.click()
    wait(d)
    assert d.proposal and not d.proposal[1]["scale"] and not applied
    d.confirmed.click()
    d.show_method("board")
    assert not d.confirmed.isChecked()
    d.drop_board.click()
    assert not d.proposal and not applied


def test_lens_edits_require_refit_without_changing_active_calibration(flow):
    d, _, views, applied, _, _ = flow
    cams = rig()
    active = candidate(cams, profiles(views), "既有镜头", {}, scale=True, vertical=True)
    d.set_active(*active)
    d.show_method("board")
    d.stage.setCurrentIndex(0)
    d._append_board(fit.Target(), profiles(views), next(placements(cams)))
    d._use_lens(cams, profiles(views), {}, from_board=True)
    d.stage.setCurrentIndex(0)
    d.drop_board.click()
    assert not d.intrinsics and not d.stage.model().item(1).isEnabled()
    assert not applied and d.current[0] is cams and d.current[1] is active[1]


def test_ambiguous_view_cannot_enter_the_reference_solution(monkeypatch):
    cams = rig()
    rows = list(placements(cams))
    single, solve = fit._planar_pose, fit.fit_board
    references = []

    def ambiguous(cam, observation):
        if observation is rows[2]["cam02"]:
            raise fit._AmbiguousPose("双解")
        return single(cam, observation)

    def tracked(cameras, captures, **kwargs):
        references.append(captures)
        return solve(cameras, captures, **kwargs)

    monkeypatch.setattr(fit, "_planar_pose", ambiguous)
    monkeypatch.setattr(fit, "fit_board", tracked)
    solve(cams, rows, origin=2)
    assert len(references) == 1 and len(references[0]) == 2
    assert all(r is rows[i] for i, r in enumerate(references[0]))
