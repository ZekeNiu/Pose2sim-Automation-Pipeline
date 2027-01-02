"""Independent synthetic tests of the offline calibration study."""

import numpy as np
import pytest

from scripts import audit_rig_refinement as study


def test_vector_loss_and_analytic_derivative():
    rng = np.random.default_rng(45)
    residual = np.array([[0., 0.], [.5, -3.], [14., 8.]])
    jac = rng.standard_normal((6, 5))
    values, derived = study.robust_blocks(residual, jac)
    np.testing.assert_allclose(
        np.sum(values.reshape(-1, 2) ** 2, axis=1),
        8 * (np.sqrt(1 + np.sum(residual ** 2, axis=1) / 4) - 1),
    )
    for column in range(jac.shape[1]):
        step = jac[:, column].reshape(-1, 2) * 1e-6
        plus = study.robust_blocks(residual + step, jac)[0]
        minus = study.robust_blocks(residual - step, jac)[0]
        np.testing.assert_allclose((plus - minus) / 2e-6, derived[:, column], atol=1e-8)


def test_training_corruption_cannot_touch_holdouts():
    lenses, *_ = study.synthetic(301, 0)
    good = study.synthetic_board(301, 0, lenses[0], False)
    bad = study.synthetic_board(301, 0, lenses[0], True)
    changed = [i for i, (x, y) in enumerate(zip(good, bad)) if not np.array_equal(x.uv, y.uv)]
    assert changed == [0, 4, 8]
    for x, y in zip(good, bad):
        np.testing.assert_array_equal(x.xyz, y.xyz)


def test_split_and_joint_use_the_same_control_points_and_distinct_lens_constraints():
    lenses, _, xyz, pixels, *_ = study.synthetic(401, 0)
    data = study.synthetic_board(401, 0, lenses[0], False)[:12]
    clean = study.Detection(xyz.copy(), pixels[0].copy())
    biased = study.Detection(xyz.copy(), pixels[0].copy())
    biased.uv[0] += [8, 3]
    first, issues = study.solve_camera(study.SIZES[0], data, clean)
    second, more = study.solve_camera(study.SIZES[0], data, biased)
    assert not issues and not more
    for name in ("pnp", "fixed_robust", "split_robust"):
        np.testing.assert_array_equal(first[name]["lens"][0], second[name]["lens"][0])
        np.testing.assert_array_equal(first[name]["lens"][1], second[name]["lens"][1])
    assert first["fixed_robust"]["focal_change_pct"] == 0
    assert not np.allclose(first["joint_robust"]["lens"][0], second["joint_robust"]["lens"][0])
    np.testing.assert_array_equal(clean.uv, pixels[0])


def test_trial_reports_held_segments_and_joint_common_support():
    result = study.simulate(405, "clean")
    assert "failed" not in result
    for label in ("0.6", "1.8"):
        counts = {m[label]["common"] for m in result["methods"].values()}
        assert len(counts) == 1 and min(counts) > 0
        for method in result["methods"].values():
            row = method[label]
            assert row["common"] <= row["valid"] <= row["total"] == 90
            assert np.isfinite(row["mae_deg"])
            assert len(method["length_mm"]) == 36 and len(method["position_mm"]) == 72
            assert len(method["corner_px"]) == 2 * 6 * 14


def test_bad_observations_do_not_turn_into_successes():
    lenses, _, xyz, pixels, *_ = study.synthetic(301, 0)
    board = study.synthetic_board(301, 0, lenses[0], False)[:12]
    with pytest.raises(ValueError, match="重复"):
        study.solve_camera(study.SIZES[0], [board[0]] * 12, study.Detection(xyz, pixels[0]))
    with pytest.raises(ValueError, match="共线"):
        study.solve_camera(study.SIZES[0], board, study.Detection(xyz, np.ones_like(pixels[0])))
    failed = study.compare([board[:2], board[:2]], [], xyz, pixels, xyz, pixels, {}, study.SIZES)
    assert set(failed) == {"failed"}
    assert study.summarize([failed]) == dict(total=1, paired=0, failures=[failed], methods={})


def test_summary_never_counts_dropped_methods_as_passes():
    trial = study.simulate(302, "corner_error")
    summary = study.summarize([trial, {"failed": {"joint_robust": "no convergence"}}])
    assert summary["total"] == 2 and summary["paired"] == 1
    for name in study.METHODS:
        assert summary["methods"][name]["1.8"]["total"] == 90
        assert summary["methods"][name]["0.6"]["mae_deg"] == pytest.approx(
            trial["methods"][name]["0.6"]["mae_deg"])
