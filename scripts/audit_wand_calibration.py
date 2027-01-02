"""Controlled two-camera T-wand experiment. Run python -m scripts.audit_wand_calibration.

All image observations are synthetic. No camera access, project files, models or
external solvers are needed. Output is a JSON report, never an applicable TOML.
"""

from __future__ import annotations

import argparse
import json

import cv2
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from scripts.audit_joint_calibration import (
    align_rigid, centers, front, project_points, robust, scene_only, stats, triangulate,
)

# Known marker identities and asymmetric distances in metres. Rotation about
# the bar cannot be observed from three collinear markers and isn't estimated.
OFFSETS = np.array([-0.19, 0.0, 0.31])


def bar_points(states):
    """Each row gives the middle marker, azimuth and elevation in radians."""
    a, b = states[:, 3:].T
    unit = np.column_stack((np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)))
    return (states[:, None, :3] + OFFSETS[None, :, None] * unit[:, None, :]).reshape(-1, 3)


def trajectory(t):
    return bar_points(np.column_stack((
        0.65 * np.sin(2.2 * t), 0.5 * np.cos(1.5 * t), 1.1 + 0.48 * np.sin(2.8 * t),
        1.15 * np.cos(2.5 * t), 0.92 * np.sin(1.6 * t),
    )))


def _look_at(position):
    eye = np.array(position)
    forward = np.array([0., 0., 1.1]) - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0., 0., 1.])
    right /= np.linalg.norm(right)
    rotation = np.array([right, np.cross(forward, right), forward])
    return np.r_[cv2.Rodrigues(rotation)[0].ravel(), -rotation @ eye]


def synthetic(seed, offset_ms, *, noisy=True):
    """Reset the RNG for every lag, so that camera noise and holdouts are paired."""
    truth = np.array([_look_at((-1.3, -2.7, 1.45)), _look_at((1.1, -2.6, 1.6))])
    sizes = [(1080, 1920), (1280, 720)]
    lenses = [
        (np.array([[f, 0., w / 2], [0., f, h / 2], [0., 0., 1.]]), np.array([-.04, .01, .001, 0., 0.]))
        for f, (w, h) in zip((1180., 780.), sizes)
    ]
    rng = np.random.default_rng(seed)
    scene = np.array([(x, y, z) for x in (-.8, 0., .8) for y in (-.4, .4) for z in (.45, 1.45)])
    times = np.arange(36) / 8.
    wand = [trajectory(times + delta / 1000) for delta in (0, offset_ms)]
    center = rng.uniform([-.65, -.40, .53], [.65, .40, 1.68], size=(36, 3))
    directions = rng.normal(size=(len(center), 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    vector = directions * rng.uniform(.09, .30, size=(len(center), 1))
    holdout = np.stack([center - vector, center + vector], axis=1).reshape(-1, 3)

    def observe(positions, sigma):
        images = np.array([project_points(lenses, truth, p)[i] for i, p in enumerate(positions)])
        if noisy:
            images += rng.normal(0., sigma, size=images.shape)
        for image, p, size in zip(images, positions, sizes):
            if not front(truth, p).all() or np.any(image < 0.) or np.any(image >= size):
                raise ValueError("合成点超出共同视野")
        return images

    return (lenses, truth, scene, observe([scene, scene], .75), observe(wand, .4),
            holdout, observe([holdout, holdout], .25))


def _relative_rig(lenses, uv):
    """Eight-point initialization on the wand observations alone, then metric scale."""
    x, y = [cv2.undistortPoints(row, k, d).reshape(-1, 2) for row, (k, d) in zip(uv, lenses)]
    matrix, _ = cv2.findFundamentalMat(x, y, cv2.FM_8POINT)
    if matrix is None:
        raise ValueError("三点标记轨迹退化")
    count, rotation, direction, _ = cv2.recoverPose(matrix, x, y, np.eye(3))
    if count < .8 * len(x):
        raise ValueError("相对机位姿态不可靠")
    poses = np.array([np.zeros(6), np.r_[cv2.Rodrigues(rotation)[0].ravel(), direction.ravel()]])
    points, valid = triangulate(lenses, poses, uv)
    if not valid.all():
        raise ValueError("标定棒初始深度异常")
    lengths = np.linalg.norm(points[2::3] - points[0::3], axis=1)
    if np.min(lengths) <= 1e-6:
        raise ValueError("标定棒端点重合")
    poses[1, 3:] *= np.ptp(OFFSETS) / np.median(lengths)
    return poses


def fit(lenses, wand_uv, scene=None):
    """Solve a wand rig or a joint scene and wand rig. Neither fit sees holdouts."""
    if (wand_uv.ndim != 3 or wand_uv.shape[::2] != (2, 2) or wand_uv.shape[1] < 36
            or wand_uv.shape[1] % 3 or not np.isfinite(wand_uv).all()):
        raise ValueError("至少需要两个机位的 12 组三点标记")
    for image in wand_uv:
        if np.linalg.matrix_rank(image[1::3] - image[1::3].mean(axis=0)) < 2:
            raise ValueError("标定棒轨迹退化")
    m = wand_uv.shape[1]
    if scene is None:
        initial = _relative_rig(lenses, wand_uv)
        # Fix camera one to eliminate the global translation/rotation gauge.
        n, free = 0, 6
    else:
        known, scene_uv = scene
        initial = scene_only(lenses, known, scene_uv)
        n, free = len(known), 12
    p, valid = triangulate(lenses, initial, wand_uv)
    if not np.all(valid):
        raise ValueError("部分标定棒点深度异常")
    axis = p[2::3] - p[0::3]
    states = np.column_stack((p[1::3], np.arctan2(axis[:, 1], axis[:, 0]),
                              np.arctan2(axis[:, 2], np.linalg.norm(axis[:, :2], axis=1))))
    start = np.r_[initial.ravel()[-free:], states.ravel()]

    def decode(z):
        poses = initial.copy()
        poses.ravel()[-free:] = z[:free]
        return poses, bar_points(z[free:].reshape(-1, 5))

    def residual(z):
        rt, xyz = decode(z)
        bar = robust(project_points(lenses, rt, xyz) - wand_uv)
        if scene is None:
            return bar.ravel()
        anchor = robust(project_points(lenses, rt, known) - scene_uv)
        return np.r_[anchor.ravel(), bar.ravel() * np.sqrt(n / m)]

    pattern = lil_matrix((4 * (n + m), len(start)), dtype=int)
    for i in range(2):
        col = free - 12 + 6 * i
        row = 4 * n + i * 2 * m
        if col >= 0:
            pattern[2 * n * i : 2 * n * (i + 1), col : col + 6] = 1
            pattern[row : row + 2 * m, col : col + 6] = 1
        for j in range(m // 3):
            pattern[row + j * 6 : row + (j + 1) * 6, free + 5 * j : free + 5 * (j + 1)] = 1
    result = least_squares(residual, start, jac_sparsity=pattern.tocsr(), x_scale="jac",
                           tr_options={"atol": 1e-10, "btol": 1e-10}, max_nfev=120)
    rt, xyz = decode(result.x)
    if not result.success or not front(rt, xyz).all() or (scene is not None and not front(rt, known).all()):
        raise ValueError("求解未收敛或深度异常")
    return rt


def score(lenses, truth, candidate, check, check_uv):
    observed, valid = triangulate(lenses, candidate, check_uv)
    if not valid.all():
        raise ValueError("留出点存在交会失败，不能只取成功子集")

    def spans(points):
        return np.linalg.norm(points[1::2] - points[::2], axis=1)

    return {
        "length_abs_mm": stats(1000 * np.abs(spans(observed) - spans(check))),
        "position_mm": stats(1000 * np.linalg.norm(observed - check, axis=1)),
        "baseline_error_mm": float(1000 * (spans(centers(candidate)) - spans(centers(truth)))[0]),
    }


def run_case(seed, offset_ms, *, noisy=True):
    lenses, truth, scene, uv, wand, check, check_uv = synthetic(seed, offset_ms, noisy=noisy)
    reference = scene_only(lenses, scene, uv)
    cases = {"scene": lambda: reference,
             "wand": lambda: align_rigid(lenses, reference, fit(lenses, wand), scene, uv),
             "joint": lambda: fit(lenses, wand, (scene, uv))}
    rows = {}
    for name, solve in cases.items():
        try:
            rows[name] = score(lenses, truth, solve(), check, check_uv)
        except ValueError as exc:
            rows[name] = {"failed": str(exc)}
    return dict(seed=seed, camera2_offset_ms=offset_ms, results=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[10, 11, 12, 13, 14])
    parser.add_argument("--offsets", nargs="+", type=float, default=[-40, -20, -10, 0, 10, 20, 40])
    args = parser.parse_args()
    rows = [run_case(seed, offset) for offset in args.offsets for seed in args.seeds]
    table = {}
    for offset in args.offsets:
        series = table[str(offset)] = {}
        for name in ("scene", "wand", "joint"):
            items = [row["results"][name] for row in rows if row["camera2_offset_ms"] == offset]
            good = [m for m in items if "failed" not in m]
            summary = series[name] = dict(total=len(items), failed=len(items) - len(good))
            if good:
                for key in ("length_abs_mm", "position_mm"):
                    summary[key] = {p: float(np.median([item[key][p] for item in good])) for p in ("median", "p95")}
    print(json.dumps(dict(synthetic=True, opencv=cv2.__version__, scipy=scipy.__version__,
                          numpy=np.__version__, median_over_seeds=table, trials=rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
