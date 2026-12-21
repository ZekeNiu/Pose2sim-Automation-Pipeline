"""Offline geometry controls, with no Kineo installation, footage or GUI required."""

import json

import cv2
import numpy as np
import pytest
import toml
from scipy.spatial.distance import pdist

from scripts import audit_joint_calibration as experiment


@pytest.fixture()
def scene():
    lenses = [
        (np.array([[940.0, 0, 640], [0, 945.0, 360], [0, 0, 1]]), np.array([0.01, 0, 0.001, 0, 0]))
        for _ in range(2)
    ]
    rt = np.array([[0.04, -0.08, 0, 0.5, 0.08, 4], [0.03, 0.05, -0.02, -0.5, -0.01, 4.2]])
    xyz = np.array([[x, y, 0.0] for x in (-1, 0, 1) for y in (-1, 0, 1)])
    body = np.random.default_rng(8).uniform(-1, 1, (87, 3))
    return (
        lenses,
        rt,
        xyz,
        experiment.project_points(lenses, rt, xyz),
        experiment.project_points(lenses, rt, body),
    )


def test_registration_preserves_relative_pose_and_scale(scene):
    lenses, rt, xyz, uv, _ = scene
    rotation = cv2.Rodrigues(np.array([0.6, 0.8, -0.7]))[0]
    transform = rt.copy()
    for row, r in zip(transform, experiment.rotations(rt)):
        row[:3] = cv2.Rodrigues(r @ rotation)[0].ravel()
        row[3:] += r @ np.array([0.5, 0.3, 1.2])
    registered = experiment.align_rigid(lenses, rt, transform, xyz, uv)
    np.testing.assert_allclose(registered, rt, atol=1e-8)
    np.testing.assert_allclose(pdist(experiment.centers(registered)), pdist(experiment.centers(transform)))
    noisy = uv + np.random.default_rng(18).normal(0, 3, uv.shape)
    a = experiment.refined_length_errors(lenses, registered, xyz, noisy)
    b = experiment.refined_length_errors(lenses, transform, xyz, noisy)
    np.testing.assert_allclose(a, b, atol=0.001)


def test_joint_recovers_known_cameras_and_fixed_lenses(scene):
    lenses, rt, xyz, uv, body = scene
    original = np.array([k for k, _ in lenses])
    initial = experiment.scene_only(lenses, xyz, uv)
    initial[0, 4] += 0.02
    solved = experiment.joint_fit(lenses, initial, xyz, uv, body, weight=1.0)
    np.testing.assert_allclose(rt, solved, atol=1e-7)
    np.testing.assert_array_equal(original, np.array([k for k, _ in lenses]))


def test_scale_ambiguity_despite_perfect_body_reprojection(scene):
    lenses, rt, xyz, uv, body = scene
    scaled = rt.copy()
    scaled[:, 3:] *= 1.12
    values, _ = experiment.score(lenses, {"correct": rt, "wrong": scaled}, xyz, uv, body)
    assert values["wrong"]["body_px"].max() < 1e-6
    assert values["wrong"]["scene_px"].mean() > 5
    np.testing.assert_allclose(values["wrong"]["length_abs_mm"], pdist(xyz) * 120, atol=1e-5)
    assert values["correct"]["length_abs_mm"].max() < 1e-5


def test_body_weight_exposes_competing_observations(scene):
    lenses, rt, xyz, uv, body = scene
    body[1, :, 1] += 8
    scores = {}
    for weight in [0, 1]:
        fitted = experiment.joint_fit(lenses, rt, xyz, uv, body, weight=weight)
        scores[weight] = experiment.score(lenses, {"trial": fitted}, xyz, uv, body)[0]["trial"]
    assert scores[1]["body_px"].mean() < scores[0]["body_px"].mean()
    assert scores[1]["scene_px"].mean() > scores[0]["scene_px"].mean() + 0.1


def test_degenerate_scene_and_cheirality_are_rejected(scene):
    lenses, rt, xyz, uv, body = scene
    line = xyz.copy()
    line[:, 1] = 0
    with pytest.raises(ValueError, match="共线"):
        experiment.scene_only(lenses, line, uv)
    with pytest.raises(ValueError, match="重合"):
        experiment.scene_only(lenses, xyz, np.array([uv[0], uv[0]]))
    with pytest.raises(ValueError, match="过少"):
        experiment.joint_fit(lenses, rt, xyz, uv, body[:, :10], 1)
    with pytest.raises(ValueError, match="正深度"):
        experiment.score(lenses, {"bad": rt}, xyz, uv, body[::-1])
    with pytest.raises(ValueError, match="退化"):
        experiment.joint_fit(lenses, rt, xyz, uv, np.tile(body[:, :1], (1, 50, 1)), 1)


def test_whole_points_and_times_are_held_out_across_both_views():
    ids = np.arange(1, 601)
    used_times, used_scene = set(), set()
    for scene, train, held in experiment.folds(ids, 60):
        assert not used_times.intersection(held)
        assert not used_scene.intersection(np.flatnonzero(scene))
        assert abs(ids[train, None] - ids[held]).min() > 12
        assert scene.sum() == 3 and len(held) == 120
        used_times.update(held)
        used_scene.update(np.flatnonzero(scene))
    assert used_scene == set(range(9))


def test_offset_controls_never_cross_gaps_and_use_common_visible_pairs():
    ids = np.array([1, 2, 3, 7, 8, 9])
    obs = np.ones((len(ids), 2, 17, 3))
    obs[..., 0] = ids[:, None, None]
    obs[0, 1, 0, 2] = 0
    for dt, pairs in experiment.offset_controls(obs, ids):
        assert pairs.shape == (2, 33, 2)
        np.testing.assert_array_equal(pairs[0, :, 0], [2] * 16 + [8] * 17)
        np.testing.assert_array_equal(pairs[1, :, 0], pairs[0, :, 0] + dt)


def test_sync_offset_rejects_ambiguous_or_inconsistent_frames():
    hashes = {
        "pose/cam02_json/cam02_000003.json": "a",
        "pose/cam02_json/cam02_000004.json": "b",
        "pose-sync/cam02_json/cam02_000001.json": "a",
        "pose-sync/cam02_json/cam02_000002.json": "b",
    }
    assert experiment.frame_offset("cam02", hashes) == (2, 2, [3, 4])
    hashes["pose/cam02_json/cam02_000005.json"] = "a"
    with pytest.raises(ValueError, match="唯一"):
        experiment.frame_offset("cam02", hashes)
    del hashes["pose/cam02_json/cam02_000003.json"]
    with pytest.raises(ValueError, match="偏移"):
        experiment.frame_offset("cam02", hashes)


def test_scene_mapping_uses_names_and_3d_identity(tmp_path, scene):
    _, _, xyz, uv, _ = scene
    cfg = {
        "pose": {"pose_model": "body"},
        "calibration": {
            "calculate": {
                "extrinsics": {
                    "extrinsics_method": "scene",
                    "scene": {"object_coords_3d": xyz.tolist()},
                }
            }
        },
    }
    (tmp_path / "Config.toml").write_text(toml.dumps(cfg), encoding="utf-8")
    folder = tmp_path / "calibration"
    folder.mkdir()
    files = [{"video": f"cam0{i}.mp4", "size": [1280, 720]} for i in (1, 2)]
    rows = [
        {
            "cam_name": f["video"],
            "image_points_2d": row[::-1].ravel().tolist(),
            "object_points_3d": xyz[::-1].ravel().tolist(),
        }
        for row, f in zip(uv, files)
    ]
    data = folder / "Image_points.json"
    data.write_text(json.dumps({"extrinsics": rows[::-1]}), encoding="utf-8")
    np.testing.assert_allclose(experiment.read_scene(tmp_path, files)[1], uv)
    rows[1]["object_points_3d"][:3] = rows[1]["object_points_3d"][3:6]
    data.write_text(json.dumps({"extrinsics": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match="一一对应"):
        experiment.read_scene(tmp_path, files)
