"""Signal properties and replay checks independent of camera brand."""

import numpy as np
import pytest

from pose2sim_pipeline_gui import paths, timing_estimator
from scripts.audit_optical_marker import audit, inputs, surface


@pytest.mark.parametrize(
    "case, visible",
    [
        ("circle", True),
        ("bar", True),
        ("small", True),
        ("tiny", False),
        ("narrow", False),
        ("weak", False),
    ],
)
def test_stationary_contiguous_region(case, visible):
    dark, light = (surface(case, state, 0, None).astype(np.int16) for state in (0, 1))
    edges = timing_estimator._panels(dark, light, 42)
    edges.extend(timing_estimator._panels(light, dark, 86))
    assert bool(timing_estimator._panel_edges(edges, 90)) is visible


def test_replay_known_start_difference_and_missing_transition(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    stamps, _ = inputs(None)
    result = audit(tmp_path / "screen", "screen", stamps)
    assert result["accepted"] and abs(result["error_ms"][0]) < 1000 / 30
    assert result["fit"] >= 2 and result["held"] >= 1
    assert not audit(tmp_path / "missed", "missed", stamps)["accepted"]
