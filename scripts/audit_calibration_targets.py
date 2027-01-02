"""Paired synthetic calibration-target test. Run python -B -m scripts.audit_calibration_targets.

No user recordings, devices or fitted parameters are read or written. All outputs
are scalar diagnostics. Lengths and internal angles are rigid-frame invariant.
"""

from __future__ import annotations

import json

import cv2
import numpy as np
import scipy

from pose2sim_pipeline_gui.live_geometry import Camera
from pose2sim_pipeline_gui.realtime_calibration_fit import Detection, _pose, fit_board, fit_board_scene, fit_scene
from scripts.audit_joint_calibration import front, project_points, triangulate
from scripts.audit_motion_chain import SIZES, leg
from scripts.audit_scene_constraints import board_pose
from scripts.audit_wand_calibration import fit, synthetic, trajectory


def static_targets():
    """Equal point counts and footprint, with and without vertical support."""
    return {
        "floor": np.array([(x, y, 0.) for x in np.linspace(-.8, .8, 4) for y in (-.1, .3, .7)]),
        "frame": np.array([(x, y, z) for x in (-.8, .8) for y in (-.1, .7) for z in (0., .85, 1.7)]),
    }


def observe(lenses, truth, positions, noise=None):
    uv = np.array([project_points(lenses, truth, p)[i] for i, p in enumerate(positions)])
    if noise is not None:
        uv += noise
    for img, p, size in zip(uv, positions, SIZES):
        if not front(truth, p).all() or not ((img >= 0) & (img < size)).all():
            raise ValueError("观察点超出共同视野")
    return uv


def placements(lenses, truth, pitch, factor, jitter, *, tilted=False):
    xy = np.mgrid[1:8, 1:5].T.reshape(-1, 2)
    xyz = np.column_stack((xy * [pitch, -pitch], np.zeros(len(xy))))
    result = []
    for i in range(6):
        rotation, origin = board_pose(i)
        if tilted:
            # Alternate two deliberate inclinations, preserving board centre.
            turn = np.deg2rad(30.) * (-1)**i
            perturb = cv2.Rodrigues(np.array([turn, 0., 0.]))[0]
            origin = origin + rotation @ (np.eye(3) - perturb) @ xyz.mean(axis=0)
            rotation = rotation @ perturb
        world = xyz @ rotation.T + origin
        uv = observe(lenses, truth, [world, world], jitter[i])
        result.append({str(j): Detection(xyz * factor, pixels) for j, pixels in enumerate(uv)})
    return result


def fit_target(lenses, truth, seed, method, sigma, scale=1., lag_ms=0., survey_mm=0.):
    """Truth is used exclusively to render inputs. Every solver gets only observations and target dimensions."""
    cameras = {str(i): Camera(size, *lens, np.eye(3, 4), np.zeros(3))
               for i, (size, lens) in enumerate(zip(SIZES, lenses))}
    rng = np.random.default_rng(seed + 10_000)
    points_noise = rng.normal(size=(2, 12, 2)) * sigma
    board_noise = rng.normal(size=(6, 2, 28, 2)) * sigma
    wand_noise = rng.normal(size=(2, 108, 2)) * sigma

    def targets(key):
        xyz = static_targets()[key]
        uv = observe(lenses, truth, [xyz, xyz], points_noise)
        error = rng.normal(size=xyz.shape) * survey_mm / 1000
        if key == "floor":
            error[:, 2] = 0.  # Flat ground is assumed known.
        return xyz + error, uv

    def scene(key):
        measured, uv = targets(key)
        return fit_scene(cameras, dict(zip(cameras, uv.tolist())), measured * scale * 1000)

    if method in ("wand", "floor_wand"):
        times = np.arange(36) / 8.
        uv = observe(lenses, truth, [trajectory(times), trajectory(times + lag_ms / 1000)], wand_noise)
        rt = fit(lenses, uv, targets("floor") if method == "floor_wand" else None)
        # Uniformly rescaling every known bar distance rescales all free
        # translations by that factor, without changing the projected pixels.
        rt[:, 3:] *= scale
        return rt
    if method in ("frame", "floor"):
        model = scene(method)
    elif method in ("board", "small_board", "tilted_small_board", "floor_board", "floor_small_board"):
        pitch = .029 if method.endswith("small_board") else .058
        boards = placements(lenses, truth, pitch, scale, board_noise, tilted=method == "tilted_small_board")
        model = fit_board_scene(scene("floor"), boards) if method.startswith("floor_") else fit_board(cameras, boards)
    else:
        raise ValueError(method)
    return np.array([_pose(camera) for camera in model[0].values()])


def reference(lenses, truth, seed):
    """Disjoint synthetic rulers and a separate 3D hinge with analytical angle."""
    _, _, _, _, _, lengths, uv = synthetic(seed, 0.)
    times = np.arange(180) / 60.
    world, angles = leg(times, 1.8)
    poses = [world.reshape(-1, 3)] * 2
    pixels = observe(lenses, truth, poses)
    noisy = np.random.default_rng(seed + 20_000).normal(0., 1.5, pixels.shape)
    exact_uv = observe(lenses, truth, [lengths, lengths])
    return lengths, uv, angles, pixels, noisy, exact_uv


def score(lenses, rt, held):
    lengths, uv, angles, pixels, noise, exact_uv = held

    def recover(images):
        xyz, valid = triangulate(lenses, rt, images)
        if not valid.all() or not np.isfinite(xyz).all():
            raise ValueError("留出观察交会失败")
        return xyz

    def spans(points):
        return np.linalg.norm(points[1::2] - points[::2], axis=1)

    def angle_error(images):
        hip, knee, ankle = recover(images).reshape(-1, 3, 3).transpose(1, 0, 2)
        a, b = knee - hip, ankle - knee
        if min(np.linalg.norm(v, axis=1).min() for v in (a, b)) < 1.e-6:
            raise ValueError("连杆投影退化")
        actual = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), (a*b).sum(axis=1)))
        return abs(actual - angles)

    length_error = abs(spans(recover(uv)) - spans(lengths)) * 1000
    exact_error = abs(spans(recover(exact_uv)) - spans(lengths)) * 1000
    outputs = {}
    for key, data in [("exact_mm", exact_error), ("length_mm", length_error), ("angle_deg", angle_error(pixels)),
                      ("noisy_angle_deg", angle_error(pixels + noise))]:
        outputs[key] = {"mae": float(data.mean()), "p95": float(np.percentile(data, 95))}
    return outputs


def run(seeds=range(301, 311)):
    methods = ("floor", "frame", "board", "small_board", "tilted_small_board", "wand",
               "floor_board", "floor_small_board", "floor_wand")
    tests = [(key, m, sigma, scale, 0., 0.) for key, sigma, scale in
             [("normal", .25, 1.), ("noisy", .75, 1.), ("scale", .25, 1.01)] for m in methods]
    tests.extend((f"lag_{lag}", m, .25, 1., lag, 0.) for lag in (-20, -10, 10, 20)
                 for m in ("wand", "floor_wand"))
    tests.extend(("survey", m, .25, 1., 0., 3.) for m in methods if m == "frame" or m.startswith("floor"))
    trials = []
    for seed in seeds:
        lenses, truth, *_ = synthetic(seed, 0.)
        held = reference(lenses, truth, seed)
        for key, method, sigma, scale, lag, survey in tests:
            row = dict(seed=seed, case=key, method=method, sigma_px=sigma, size_factor=scale,
                       lag_ms=lag, survey_mm=survey)
            try:
                rt = fit_target(lenses, truth, seed, method, sigma, scale, lag, survey)
                row.update(score(lenses, rt, held))
            except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                row["failed"] = str(exc)
            trials.append(row)
    table = {}
    for key, method, *_ in tests:
        rows = [r for r in trials if r["method"] == method and r["case"] == key]
        good = [r for r in rows if "failed" not in r]
        detail = table.setdefault(key, {})[method] = dict(total=len(rows), success=len(good))
        if good:
            for metric in ("exact_mm", "length_mm", "angle_deg", "noisy_angle_deg"):
                values = [r[metric]["p95"] for r in good]
                detail[metric] = dict(median_p95=float(np.median(values)), worst_p95=float(max(values)))
    return dict(synthetic=True, numpy=np.__version__, opencv=cv2.__version__, scipy=scipy.__version__,
                summary=table, trials=trials)


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, allow_nan=False, indent=2))
