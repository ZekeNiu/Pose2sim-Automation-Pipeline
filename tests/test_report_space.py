import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pose2sim_pipeline_gui.lab_metrics import mot_series
from pose2sim_pipeline_gui.mot import MotData
from pose2sim_pipeline_gui.report_space import origin_series


def movement(t, x, y=1.0, z=0.0):
    frame = pd.DataFrame({"time": t, "pelvis_tx": x, "pelvis_ty": y, "pelvis_tz": z})
    return MotData(Path("origin.mot"), False, frame)


def test_absolute_coordinates_and_irregular_sample_times():
    mot = movement([5, 5.5, 6.5], [-2, -0.5, 2.5], z=[-7, -5, -1])
    data = origin_series(mot)
    assert data["x"] == [-2, -0.5, 2.5] and data["z"] == [-7, -5, -1]
    assert data["speed"] == pytest.approx([5, 5, 5])
    assert data["displacement"] == pytest.approx([0, 2.5, 7.5])
    assert data["far"] == 2
    assert data["count"] == 3 and data["starts"] == [0] and data["segments"] == 1
    assert json.loads(json.dumps(data, allow_nan=False)) == data


def test_stationary_is_a_valid_measurement():
    data = origin_series(movement([0, 1, 2], -3))
    assert data["speed"] == data["displacement"] == [0, 0, 0]
    assert data["peak"] == data["far"] == 0


def test_missing_axis_and_time_gap_reset_distance_and_break_velocity():
    mot = movement(
        [0, 1, 2, 3, 4, 5, 6, 17, 18, 19],
        [10, 11, 12, 13, 100, 102, 104, 900, 900, 903],
        [1, 1, 1, np.inf, 1, 1, 1, 1, 1, 1],
    )
    original = mot.frame.copy()
    data = origin_series(mot)
    pd.testing.assert_frame_equal(mot.frame, original)
    assert data["starts"] == [0, 4, 7] and data["segments"] == 3 and data["count"] == 9
    assert all(data[axis][3] is None for axis in "xyz")
    assert data["speed"] == [1, 1, None, None, None, 2, None, None, 1.5, 3]
    assert data["displacement"] == [0, 1, 2, None, 0, 2, 4, 0, 0, 3]
    assert data["peak"] == 9 and data["far"] == 6
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    _, history = mot_series(mot, {"rotational": []})
    assert [v.get("origin_speed_m_s") for _, v, _ in history] == data["speed"]
    distances = [v.get("origin_displacement_m") for _, v, _ in history]
    assert distances == data["displacement"]
    # Independent X velocity stays available even when Y is missing.
    assert history[3][1]["origin_vx_m_s"] == (100 - 12) / 2


def test_two_valid_neighbours_can_have_displacement_without_velocity():
    mot = movement(range(6), [np.nan, 5, np.nan, 10, 7, np.nan])
    data = origin_series(mot)
    assert data["starts"] == [1, 3] and data["segments"] == 2 and data["count"] == 3
    assert data["speed"] == [None] * 6 and data["peak"] is None
    assert data["displacement"] == [None, 0, None, 0, 3, None] and data["far"] == 4
    assert json.loads(json.dumps(data, allow_nan=False)) == data


@pytest.mark.parametrize("t", [[], [1], [1, 1], [1, 0], [1, np.nan], [0, np.inf]])
def test_no_valid_timeline(t):
    assert origin_series(movement(t, 1)) is None


def test_incomplete_or_isolated_positions():
    mot = movement(range(3), [3, np.nan, 500])
    assert origin_series(mot) is None
    mot.frame["pelvis_tx"] = -1
    del mot.frame["pelvis_tz"]
    assert origin_series(mot) is None
