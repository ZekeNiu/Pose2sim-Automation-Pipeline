"""Checks for the synthetic moving-wand comparison, with no physical cameras."""

import numpy as np
import pytest

from scripts import audit_wand_calibration as wand


def test_wand_never_changes_marker_spacing_and_recovers_known_geometry():
    path = wand.trajectory(np.arange(40) / 8).reshape(-1, 3, 3)
    np.testing.assert_allclose(np.linalg.norm(path[:, 1] - path[:, 0], axis=1), .19)
    np.testing.assert_allclose(np.linalg.norm(path[:, 2] - path[:, 0], axis=1), .50)
    cases = wand.run_case(10, 0, noisy=False)["results"]
    for name in ("scene", "wand", "joint"):
        result = cases[name]
        assert result["length_abs_mm"]["count"] == 36
        assert result["position_mm"]["count"] == 72
        assert result["length_abs_mm"]["p95"] < 1e-5
        assert result["position_mm"]["p95"] < 1e-5
        assert abs(result["baseline_error_mm"]) < 1e-5


def test_time_shift_only_touches_second_moving_view():
    first = wand.synthetic(10, 0)
    shifted = wand.synthetic(10, 20)
    for i in (1, 2, 3, 5, 6):
        np.testing.assert_array_equal(first[i], shifted[i])
    np.testing.assert_array_equal(first[4][0], shifted[4][0])
    assert np.max(np.abs(first[4][1] - shifted[4][1])) > 1
    a = wand.run_case(10, 0)["results"]
    b = wand.run_case(10, 20)["results"]
    assert a["scene"] == b["scene"]
    assert b["wand"]["position_mm"]["p95"] > a["wand"]["position_mm"]["p95"]


def test_wand_world_registration_cannot_rescale_and_held_out_lengths_do_not_affect_fit():
    lenses, truth, xyz, uv, tracks, check, check_uv = wand.synthetic(11, 0)
    local = wand.fit(lenses, tracks)
    aligned = wand.align_rigid(lenses, wand.scene_only(lenses, xyz, uv), local, xyz, uv)
    def baseline(poses):
        return np.linalg.norm(np.diff(wand.centers(poses), axis=0))

    assert baseline(local) == pytest.approx(baseline(aligned))
    saved = aligned.copy()
    before = wand.score(lenses, truth, aligned, check, check_uv)
    after = wand.score(lenses, truth, aligned, check * 1.2, check_uv)
    assert before["length_abs_mm"]["median"] < after["length_abs_mm"]["median"]
    np.testing.assert_array_equal(saved, aligned)


def test_degenerate_or_partial_motion_cannot_supply_rig():
    lenses, _, _, _, tracks, _, _ = wand.synthetic(11, 0)
    with pytest.raises(ValueError, match="三点"):
        wand.fit(lenses, tracks[:, :-1])
    with pytest.raises(ValueError, match="退化"):
        wand.fit(lenses, np.tile(tracks[:, :3], (1, 36, 1)))


def test_static_and_body_controls_use_same_measured_points_and_offsets():
    from scripts import audit_scene_constraints as controls

    results = controls.run_case(10)
    assert all(r["length_abs_mm"]["count"] == 36 and r["position_mm"]["count"] == 72
               for r in results.values())
    lenses, truth, *_ = wand.synthetic(10, 0)
    a, b = (controls.boards(lenses, truth, 10, scale) for scale in (1, 29 / 28))
    for first, second in zip(a, b):
        for k in first:
            np.testing.assert_array_equal(first[k].uv, second[k].uv)
            np.testing.assert_allclose(first[k].xyz * 29 / 28, second[k].xyz)
