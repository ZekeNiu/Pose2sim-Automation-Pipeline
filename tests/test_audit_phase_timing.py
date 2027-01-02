"""Synthetic invariants for the read-only timing study."""

import numpy as np
import pytest

from pose2sim_pipeline_gui.live_geometry import Camera
from scripts.audit_phase_timing import (
    displaced,
    downsample,
    essential,
    geometry_costs,
    knee,
    simulated_clock,
    velocity_costs,
)


def views():
    def camera(dx):
        return Camera.from_table(
            {
                "size": [640, 480],
                "matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
                "rotation": [0.0, 0.0, 0.0],
                "translation": [dx, 0.0, 3.0],
                "distortions": [0.0] * 5,
            }
        )

    x = np.zeros((80, 26, 2))
    x[:, :, 0] = 320 + np.arange(26)
    x[:, :, 1] = 240 + np.arange(80)[:, None] * 1.5
    y = x.copy()
    y[:, :, 0] -= 500 / 3
    return camera(0), camera(-1), x, y


def test_offsets_are_non_circular_and_independent_of_held_out_legs():
    a, b, x, y = views()
    steps = (-9, 0, 7)
    assert np.isnan(displaced(y, 7)[:7]).all()
    assert np.isnan(displaced(y, -9)[-9:]).all()
    y[:, 13:17, :] = np.nan
    answer = geometry_costs(a, b, x, displaced(y, 2), steps)
    assert answer == {d: d + 2 for d in steps}
    signal = np.random.default_rng(12).normal(size=80)
    assert velocity_costs(signal, signal, steps) == {d: d for d in steps}


def test_no_geometry_support_cannot_approve_zero_offset():
    a, b, x, y = views()
    with pytest.raises(ValueError):
        essential(a, a)
    assert geometry_costs(a, b, x * float("nan"), y, [0])[0] is None
    assert geometry_costs(a, b, x[:1].repeat(80, axis=0), y[:1].repeat(80, axis=0), [0])[0] is None


def test_knee_angle_only_from_two_observations():
    a, b, x, y = views()
    y[20, 11] = np.nan
    theta = knee(a, b, x, y, 0)
    assert np.isnan(theta[20])
    assert np.nanmax(abs(theta)) < 1e-5
    assert np.isfinite(theta).sum() == 79


def test_held_odd_samples_are_not_used_in_interpolation():
    _, _, x, _ = views()
    x[:, 15, 1] += 20
    x[10, 13] = np.nan
    sample = downsample(x[:, [11, 13, 15]], 60, lambda s: {"perfect": s})
    assert len(sample) == 2
    for row in sample:
        assert row["n"] == 37  # 39 interior samples, two adjacent to the missing knee
    assert sample[0]["mae_deg"] < 1e-5


def test_permanent_asymmetry_can_bias_both_rate_models():
    seconds = np.arange(60.0)
    first = simulated_clock("asymmetric", 1)(seconds)
    second = simulated_clock("asymmetric", 1)(seconds)
    for method in ("current", "affine"):
        np.testing.assert_allclose(first[method], second[method])
        assert np.median(abs(first[method] - seconds)) > 0.004
