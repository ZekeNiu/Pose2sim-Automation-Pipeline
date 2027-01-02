"""Controlled target comparisons require no project data or external devices."""

import numpy as np
import pytest

from scripts.audit_calibration_targets import fit_target, reference, score, static_targets, synthetic


def test_frame_and_floor_have_equal_counts_and_equal_ground_extents():
    floor, frame = static_targets().values()
    assert len(floor) == len(frame) == 12
    assert np.array_equal(np.ptp(floor[:, :2], axis=0), np.ptp(frame[:, :2], axis=0))
    assert np.linalg.matrix_rank(floor - floor.mean(0)) == 2
    assert np.linalg.matrix_rank(frame - frame.mean(0)) == 3


@pytest.mark.parametrize("key", [
    "floor", "frame", "board", "small_board", "tilted_small_board", "wand",
    "floor_wand", "floor_board", "floor_small_board",
])
def test_no_target_sees_holdout_and_all_recover_ideal_geometry(key):
    lenses, truth, *_ = synthetic(301, 0.)
    fitted = fit_target(lenses, truth, 301, key, 0.)
    held = reference(lenses, truth, 301)
    result = score(lenses, fitted, held)
    assert result["exact_mm"]["p95"] < 1.e-3
    assert result["angle_deg"]["p95"] < 1.e-4
    assert result["length_mm"]["p95"] > 0. and result["noisy_angle_deg"]["p95"] > 0.


def test_wrong_length_is_invisible_to_internal_angles_but_not_an_independent_ruler():
    lenses, truth, *_ = synthetic(301, 0.)
    fitted = fit_target(lenses, truth, 301, "wand", 0., scale=1.01)
    held = reference(lenses, truth, 301)
    result = score(lenses, fitted, held)
    spans = np.linalg.norm(held[0][1::2] - held[0][::2], axis=1)
    assert result["exact_mm"]["mae"] == pytest.approx(10 * spans.mean(), abs=1e-4)
    assert result["angle_deg"]["p95"] < 1.e-4


def test_wand_lag_changes_calibration_while_static_targets_are_unaffected():
    lenses, truth, *_ = synthetic(301, 0.)
    held = reference(lenses, truth, 301)
    static = fit_target(lenses, truth, 301, "frame", .25)
    assert np.allclose(static, fit_target(lenses, truth, 301, "frame", .25, lag_ms=20))
    lagged = fit_target(lenses, truth, 301, "wand", 0., lag_ms=20)
    assert score(lenses, lagged, held)["angle_deg"]["p95"] > .1
