"""Matched static-board and sparse joint-observation controls on the synthetic wand rig."""

from __future__ import annotations

import json

import cv2
import numpy as np

from pose2sim_pipeline_gui.live_geometry import Camera
from pose2sim_pipeline_gui.realtime_calibration_fit import (
    Detection, _pose, fit_board_scene, fit_scene,
)
from scripts.audit_joint_calibration import joint_fit, project_points
from scripts.audit_wand_calibration import score, synthetic


def board_pose(i):
    rotation = cv2.Rodrigues(np.array([np.pi / 2 + .15 * (i % 3 - 1), .28 * (-1)**i, .12]))[0]
    return rotation, np.array([(-.54, -.12, .30)[i % 3], .28 * (-1)**i, .58 + .21 * i])


def boards(lenses, truth, seed, scale, *, pitch=.029):
    """Six fixed placements. Scale perturbs the entered pitch only."""
    rng = np.random.default_rng(seed + 1000)
    xy = np.mgrid[1:8, 1:5].T.reshape(-1, 2)
    xyz = np.column_stack((xy * [pitch, -pitch], np.zeros(len(xy))))
    observations = []
    for i in range(6):
        rotation, translation = board_pose(i)
        world = xyz @ rotation.T + translation
        uv = project_points(lenses, truth, world)
        uv += rng.normal(0., .25, size=uv.shape)
        observations.append({str(j): Detection(xyz * scale, row) for j, row in enumerate(uv)})
    return observations


def proxy_points(t):
    """Torso, thighs and upper arms with known lengths, solely to generate 2D tracks."""
    center = np.column_stack((.4 * np.cos(2 * t), .21 * np.sin(3 * t), .93 + .12 * np.sin(2.7 * t)))
    points = []
    for side in (1, -1):
        hip = center + [.12 * side, 0., 0.]
        shoulder = center + [.20 * side, 0., .52]
        bend = .45 * np.sin(5.0 * t) * side
        swing = .60 * np.sin(3.5 * t) * side
        leg = np.column_stack((0. * bend, -np.sin(bend), -np.cos(bend)))
        arm = np.column_stack((0. * swing, np.sin(swing), -np.cos(swing)))
        points.extend([hip, hip + leg * .41, shoulder, shoulder + arm * .30])
    return np.stack(points, axis=1).reshape(-1, 3)


def run_case(seed):
    lenses, truth, known, uv, _, held, held_uv = synthetic(seed, 0)
    # Supply only K and distortion, never the true external parameters.
    cameras = {
        str(i): Camera(size, *lens, np.eye(3, 4), np.zeros(3))
        for i, (size, lens) in enumerate(zip(((1080, 1920), (1280, 720)), lenses))
    }
    scene = fit_scene(cameras, {str(i): p.tolist() for i, p in enumerate(uv)}, known * 1000)
    base = np.array([_pose(c) for c in scene[0].values()])
    rows = {"scene": score(lenses, truth, base, held, held_uv)}
    for label, scale in (("board", 1.), ("pitch_29_for_28", 29/28)):
        try:
            result = fit_board_scene(scene, boards(lenses, truth, seed, scale))
            camera_rt = np.array([_pose(c) for c in result[0].values()])
            rows[label] = score(lenses, truth, camera_rt, held, held_uv)
        except ValueError as exc:
            rows[label] = {"failed": str(exc)}

    times = np.arange(36) / 8.
    jitter = np.random.default_rng(seed + 2000).normal(0., 2., size=(2, 36 * 8, 2))
    for label, dt, bias, weight in [
        ("robust_scene", 0., 0., 0.), ("body", 0., 0., 1.),
        ("body_20ms", .020, 0., 1.), ("body_8px", 0., 8., 1.),
    ]:
        points = np.stack([project_points(lenses, truth, proxy_points(times + i * dt))[i] for i in (0, 1)])
        points += jitter
        points[1, :, 1] += bias
        try:
            candidate = joint_fit(lenses, base, known, uv, points, weight)
            rows[label] = score(lenses, truth, candidate, held, held_uv)
        except ValueError as exc:
            rows[label] = {"failed": str(exc)}
    return rows


if __name__ == "__main__":
    print(json.dumps({seed: run_case(seed) for seed in range(10, 15)}, indent=2, allow_nan=False))
