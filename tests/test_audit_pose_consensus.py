"""The candidate must have temporal and geometric support without filling gaps."""
import numpy as np
import pytest

from pose2sim_pipeline_gui.live_geometry import Camera
from scripts.audit_pose_consensus import load_pair, save, select
from scripts.audit_pose_consensus_sim import make_trial, summary


def stereo():
    cameras = tuple(Camera.from_table(dict(
        size=[640, 480], matrix=[[500., 0., 320.], [0., 500., 240.], [0., 0., 1.]],
        distortions=[0.] * 4, rotation=[0.] * 3, translation=[t, 0., 0.],
    )) for t in [0., -1.])
    data = np.empty((2, 2, 5, 1, 3))
    data[:, 0] = [320., 240., .91]
    data[:, 1] = [220., 240., .91]
    return cameras, data


def test_select_only_supported_candidate_including_confidence():
    cameras, obs = stereo()
    obs[0, 1, 2, 0, 1] += 60
    obs[1, 1, 2, 0, 2] = .82
    before = obs.copy()
    out, selected, usable = select(obs, cameras, np.arange(5))
    assert selected.sum() == 1 and selected[1, 2, 0]
    assert np.array_equal(out, obs[1])
    assert np.array_equal(obs, before)
    assert usable[:, 0].tolist() == [False, True, True, True, False]
    backwards, _, _ = select(obs[:, ::-1], cameras[::-1], np.arange(5))
    assert np.array_equal(out, backwards[::-1])


@pytest.mark.parametrize("condition", ["missing", "low", "break", "worse", "epipolar", "edge", "outside"])
def test_no_temporal_or_geometric_support_keeps_baseline(condition):
    cameras, obs = stereo()
    obs[0, 1, 2, 0, 1] += 60
    frames = np.arange(5)
    if condition == "missing":
        obs[0, 1, 2] = np.nan
    if condition == "low":
        obs[1, 1, 3, 0, 2] = .1
    if condition == "break":
        frames[2:] += 1
    if condition == "worse":
        obs[1, 1, 2, 0, 0] += 80
    if condition == "epipolar":
        obs[0, 1, 2, 0] = [250., 240., .91]
    if condition == "edge":
        obs[0, 1, 0, 0, 1], obs[0, 1, 2, 0, 1] = 300., 240.
    if condition == "outside":
        obs[1, 0, 3, 0, 1] = 481.
    out, changed, _ = select(obs, cameras, frames)
    assert not changed.any()
    assert np.array_equal(out, obs[0], equal_nan=True)


def test_different_camera_tails_keep_original_ids_but_mode_mismatch_fails(tmp_path):
    dirs = [tmp_path / "old", tmp_path / "new"]
    for d in dirs:
        for i, name in enumerate(("a", "b")):
            p = d / "pose-associated" / (name + "_json")
            p.mkdir(parents=True)
            for j in range(3 + i):
                save(p / f"{name}_{j}.json", dict(people=[{}]))
    data, _, ids = load_pair(dirs, ("a", "b"))
    assert ids.tolist() == [0, 1, 2, 3]
    assert data.shape == (2, 2, 4, 26, 3) and np.isnan(data).all()
    save(p / "b_4.json", dict(people=[{}]))
    with pytest.raises(ValueError, match="Frame IDs"):
        load_pair(dirs, ("a", "b"))


def test_known_failure_common_spikes_and_occlusion_are_not_recovered():
    cases = dict(make_trial(200, 1.8))
    stats = summary([cases["missing"]])
    assert all(r["valid"] == r["common"] == 84 for r in stats.values())
    stats = summary([cases["shared_spike"]])
    assert all(r["spikes_over_100mm_all_valid"] == 8 for r in stats.values())
