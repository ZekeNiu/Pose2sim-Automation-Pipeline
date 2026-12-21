"""Mesh distances are diagnostic only. Use no personal trial files in tests."""

import numpy as np
import pytest

from scripts.audit_pelvis import audit, surface_distance


@pytest.mark.parametrize(
    "other, expected",
    [
        ([[0.2, 0.1, 0.4], [0.3, 0.1, 0.4], [0.2, 0.2, 0.4]], 0.4),  # face projection
        ([[0, -1, 1], [0, 1, 1], [0, 0, 2]], 1.0),  # edge interiors
        ([[0, 0.2, -1], [0, 0.2, 1], [2, 1, 2]], 0.0),  # pierce
        ([[-2, 0.5, 0], [2, 0.5, 0], [2, 0.6, 0]], 0.0),  # coplanar crossing
        ([[2, 0, 0], [3, 0, 0], [2, 1, 0]], 1.0),  # vertices
    ],
)
def test_distance_is_symmetric_and_rigid(other, expected):
    a = np.array([[[-1, 0, 0], [1, 0, 0], [0, 1, 0]]])
    b = np.array([other])
    assert surface_distance(a, b) == pytest.approx(expected)
    rot = np.array([[0.6, 0, -0.8], [0.8, 0, 0.6], [0, -1, 0]])
    assert surface_distance(b @ rot + 4, a @ rot + 4) == pytest.approx(expected)


def test_reject_degenerate_mesh():
    with pytest.raises(ValueError, match="Degenerate"):
        surface_distance(np.zeros((1, 3, 3)), np.zeros((1, 3, 3)))


def test_pose2sim_051_template(tmp_path, monkeypatch):
    from importlib.metadata import version

    monkeypatch.chdir(tmp_path)
    pytest.importorskip("opensim")
    pytest.importorskip("Pose2Sim")
    if version("pose2sim") != "0.10.51":
        pytest.skip("New template needs independent measurement")
    from Pose2Sim import kinematics as k

    setup = k.get_opensim_setup_dir()
    result = audit(k, setup, k.get_model_path(False, setup))
    assert result["distance_mm"] == pytest.approx({"r": 1.10818, "l": 0.99202}, abs=1e-4)
    assert result["relative_translation_mm"] == pytest.approx([10, -17, 0])
    assert result["l5_parent_offset_mm"] == pytest.approx([-98, 71, 0])
    assert result["meshes"]["sacrum.vtp"]["triangles"] == 380
