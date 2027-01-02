"""Offline calibration comparison. No parameters are written to an application or project.

Run python -B -m scripts.audit_rig_refinement. Explicit --project paths add
retrospective fixed-camera scene folds, using clicks and detections only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import scipy
from scipy.optimize import least_squares
from scipy.spatial.distance import pdist

from pose2sim_pipeline_gui import kineo_bridge as kb
from pose2sim_pipeline_gui.live_geometry import Camera, _angles, triangulate
from pose2sim_pipeline_gui.realtime_calibration_checks import _holdout_error, lens_geometry, validate_samples
from pose2sim_pipeline_gui.realtime_calibration_fit import Detection, _lens_fit
from scripts.audit_joint_calibration import check_timing, front, project_points, read_scene
from scripts.audit_joint_calibration import triangulate as triangulate_array
from scripts.audit_motion_chain import MARKERS, SIZES, observations
from scripts.audit_wand_calibration import synthetic

METHODS = ("pnp", "fixed_robust", "split_robust", "joint_robust")


def robust_blocks(error, jac):
    """Soft L1 on each 2D vector, with 2 px scale; differentiate the isotropic weight."""
    radius = np.sqrt(1 + np.sum(error ** 2, axis=1) / 4)
    weight = np.sqrt(2 / (1 + radius))
    outer = error[:, :, None] * error[:, None, :]
    derivative = np.eye(2) - outer / (8 * radius * (1 + radius))[:, None, None]
    return (weight[:, None] * error).ravel(), (
        weight[:, None, None] * (derivative @ jac.reshape(len(error), 2, -1))
    ).reshape(len(jac), -1)


def unpack(lens):
    fx, fy, cx, cy = lens[:4]
    return np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]]), np.r_[lens[4:8], 0.]


def refine(lens, poses, views, *, joint):
    """A lens is shared by its own board views and fixed-world control points.

    There is no pairing between the moving single-camera checkerboards. With
    measured XYZ fixed, the camera blocks of this bundle are independent.
    """
    if not joint:
        views, poses = views[-1:], poses[-1:]
    start = np.r_[lens, poses.ravel()] if joint else poses.ravel().copy()
    offset = 8 if joint else 0
    count = sum(len(v.uv) for v in views) * 2

    def evaluate(x, jacobian):
        k, d = unpack(x[:8] if joint else lens)
        out = np.zeros((count, len(x))) if jacobian else np.empty(count)
        row = 0
        for i, block in enumerate(views):
            j = offset + i * 6
            pixels, jac = cv2.projectPoints(block.xyz, x[j:j+3], x[j+3:j+6], k, d)
            error, deriv = robust_blocks(pixels.reshape(-1, 2) - block.uv, jac[:, :14])
            end = row + len(error)
            if jacobian:
                if joint:
                    out[row:end, :8] = deriv[:, 6:14]
                out[row:end, j:j+6] = deriv[:, :6]
            else:
                out[row:end] = error
            row = end
        return out

    fit = least_squares(lambda p: evaluate(p, False), start, jac=lambda p: evaluate(p, True),
                        method="lm", x_scale="jac", max_nfev=100)
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("未收敛")
    updated = fit.x[offset:].reshape(-1, 6)
    return fit.x[:8] if joint else lens, updated


def solve_camera(size, board, scene):
    """Only training observations reach this function."""
    if len(board) < 10:
        raise ValueError("内参训练图不足十幅")
    if len(scene.uv) < 6:
        raise ValueError("场景训练点不足六个")
    validate_samples([scene], [1])
    validate_samples(board, list(range(len(board))))
    rms, k, d, r, t = _lens_fit(size, board)
    if rms > 2.5:
        raise ValueError("镜头初解超过应用的内参阈值")
    lens = np.r_[k[0, 0], k[1, 1], k[0, 2], k[1, 2], d.ravel()[:4]]
    ok, rv, tv = cv2.solvePnP(scene.xyz * 1000, np.ascontiguousarray(scene.uv), k, d)
    if not ok:
        raise ValueError("场景初解失败")
    poses = np.array([np.r_[x.ravel(), y.ravel()] for x, y in zip(r, t)] + [np.r_[rv.ravel(), tv.ravel()/1000]])
    candidates, failed = {}, {}
    for name in METHODS:
        try:
            if name == "pnp":
                params, state = lens, poses
            elif name == "split_robust":
                params, cameras = refine(lens, poses[:-1], board, joint=True)
                _, exterior = refine(params, poses[-1:], [scene], joint=False)
                state = np.vstack((cameras, exterior))
            else:
                params, state = refine(lens, poses, [*board, scene], joint=name == "joint_robust")
                if name == "fixed_robust":
                    state = np.vstack((poses[:-1], state))
            matrix, dist = unpack(params)
            if not (0 < params[2] < size[0] and 0 < params[3] < size[1]
                    and .1 * max(size) < min(params[:2]) <= max(params[:2]) < 10 * max(size)
                    and front(state[-1:], scene.xyz).all()):
                raise ValueError("投影模型异常")
            info = lens_geometry(matrix, dist, board, state[:-1, :3], state[:-1, 3:], range(len(board)))
            raw_rms = np.sqrt(np.average([row["rms_px"] ** 2 for row in info["per_view"]],
                                         weights=[len(view.uv) for view in board]))
            if raw_rms > 2.5:
                raise ValueError("内参原始像素均方根误差过大")
            predicted = project_points([(matrix, dist)], state[-1:], scene.xyz)[0]
            train_px = np.linalg.norm(predicted - scene.uv, axis=1)
            candidates[name] = dict(lens=(matrix, dist), rt=state[-1],
                                    jacobian_ratio=info["jacobian_ratio"],
                                    scene_fit_p95=float(np.percentile(train_px, 95)),
                                    focal_change_pct=float(100 * np.max(np.abs(params[:2] / lens[:2] - 1))))
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            failed[name] = str(exc)
    return candidates, failed


def score_rig(rows, test_boards, held, test_uv, tracks, sizes, paired_segments):
    lenses = [row["lens"] for row in rows]
    rt = np.array([row["rt"] for row in rows])
    xyz, valid = triangulate_array(lenses, rt, test_uv)
    if not valid.all() or not front(rt, held).all():
        raise ValueError("留出点深度异常")
    def lengths(positions):
        if paired_segments:
            return np.linalg.norm(positions[::2] - positions[1::2], axis=1)
        return pdist(positions)

    distance = 1000 * np.abs(lengths(xyz) - lengths(held))
    position = 1000 * np.linalg.norm(xyz - held, axis=1)
    corner_errors = []
    for board, (k, d) in zip(test_boards, lenses):
        for sample in board:
            errors = _holdout_error(sample, k, d)
            if errors is None:
                raise ValueError("留出板位姿态不可用")
            corner_errors.extend(errors)
    cameras = {}
    for i, ((k, d), pose) in enumerate(zip(lenses, rt)):
        r = cv2.Rodrigues(pose[:3])[0]
        cameras[str(i)] = Camera(sizes[i], k, d, np.column_stack((r, pose[3:])), -r.T @ pose[3:])
    metrics = dict(length_mm=distance.tolist(), position_mm=position.tolist(),
                   corner_px=corner_errors, scene_fit_p95_px=[row["scene_fit_p95"] for row in rows],
                   max_focal_change_pct=max(row["focal_change_pct"] for row in rows),
                   min_jacobian_ratio=min(row["jacobian_ratio"] for row in rows))
    sequence = {}
    for label, (pixels, truth) in tracks.items():
        sequence[label] = {}
        for j, frame in enumerate(pixels):
            if not np.isfinite(frame).all():
                continue
            views = {str(i): dict(zip(MARKERS, points)) for i, points in enumerate(frame)}
            result, _ = triangulate(cameras, views, 15.)
            angle = dict(_angles(result)).get("left_knee_deg")
            if angle is None:
                continue
            lengths = np.linalg.norm(np.diff([result[k] for k in MARKERS], axis=0), axis=1)
            sequence[label][j] = (angle, lengths, None if truth is None else abs(angle - truth[j]))
    return metrics, sequence


def compare(boards_train, boards_test, control, clicks, held, held_uv, tracks, sizes, *, paired_segments=False):
    # Fit every method on the exact same observations. Do not silently drop a
    # worse paired run or replace a rejected method by the baseline.
    try:
        solutions = [solve_camera(size, views, Detection(control, xy))
                     for size, views, xy in zip(sizes, boards_train, clicks)]
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        return {"failed": {"initial": str(exc)}}
    failed, metrics, traces = {}, {}, {}
    for name in METHODS:
        try:
            if any(name in errors for _, errors in solutions):
                failed[name] = [errors.get(name) for _, errors in solutions]
                continue
            pair = [cams[name] for cams, _ in solutions]
            metrics[name], traces[name] = score_rig(pair, boards_test, held, held_uv, tracks, sizes, paired_segments)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            failed[name] = str(exc)
    if failed:
        return {"failed": failed}
    for label, (pixels, theta) in tracks.items():
        common = sorted(set.intersection(*(set(values[label]) for values in traces.values())))
        for name in METHODS:
            values = traces[name][label]
            summary = dict(total=len(pixels), valid=len(values), common=len(common))
            if common:
                angles, lengths, errors = zip(*(values[i] for i in common))
                if theta is not None:
                    summary.update(mae_deg=float(np.mean(errors)), p95_deg=float(np.percentile(errors, 95)))
                else:
                    delta = np.abs(np.asarray(angles) - [traces["pnp"][label][i][0] for i in common])
                    spread = np.ptp(np.percentile(lengths, [5, 95], axis=0), axis=0)
                    summary.update(change_from_pnp_deg=float(delta.mean()),
                                   relative_span=(spread / np.median(lengths, axis=0)).tolist())
            metrics[name][label] = summary
    return {"methods": metrics}


def synthetic_board(seed, i, lens, bad):
    rng = np.random.default_rng(seed * 10 + i)
    grid = np.mgrid[:7, :4].T.reshape(-1, 2)
    obj = np.column_stack(((grid - [3, 1.5]) * .035, np.zeros(len(grid))))
    samples = []
    w, h = SIZES[i]
    for j in range(18):
        r = rng.uniform([-.50, -.50, -.22], [.50, .50, .22])
        z = rng.uniform(1.0, 1.45)
        shift = np.array([-.21 + .21 * (j % 3), -.21 + .21 * ((j // 3) % 3)])
        t = np.r_[shift * [w, h] * z / np.diag(lens[0])[:2], z]
        image = cv2.projectPoints(obj, r, t, *lens)[0].reshape(-1, 2)
        image += rng.normal(0., .25, image.shape)
        if bad and j < 12 and j % 4 == 0:
            image[5] += [10., -8.]
        if (image < 0).any() or (image >= [w, h]).any():
            raise ValueError("合成板位不在画面内")
        samples.append(Detection(obj, image))
    return samples


def simulate(seed, condition):
    if condition not in ("clean", "corner_error", "scene_error"):
        raise ValueError("未知合成条件")
    lenses, truth, xyz, uv, _, held, held_uv = synthetic(seed, 0)
    if condition == "scene_error":
        uv[1, 2] += [18., -12.]
    train, test = [], []
    for i, lens in enumerate(lenses):
        data = synthetic_board(seed, i, lens, condition == "corner_error")
        train.append(data[:12])
        test.append(data[12:])
    rng = np.random.default_rng(seed + 5000)
    tracks = {}
    for hz in (.6, 1.8):
        times = np.arange(90) / 30
        (a, theta), (b, _) = [observations(times, hz, i, lenses, truth) for i in (0, 1)]
        signal = np.stack([a, b], axis=1)
        tracks[str(hz)] = signal + rng.normal(0., 1.5, signal.shape), theta
    return compare(train, test, xyz, uv, held, held_uv, tracks, SIZES, paired_segments=True)


def _history(path, *, motion):
    calibration = path / "calibration/Calib_scene.toml"
    videos = kb._videos(path)
    cameras, _ = kb._describe(videos, calibration)
    # The stored K and D are deliberately not passed to any fit.
    xyz, uv = read_scene(path, cameras)
    order = np.lexsort((xyz[:, 0], xyz[:, 1]))
    xyz, uv = xyz[order], uv[:, order]
    labels = json.loads((path / "calibration/Image_points.json").read_text(encoding="utf-8-sig"))
    boards = []
    for camera in cameras:
        rows = [r for r in labels["intrinsics"] if r["cam_name"].startswith(camera["name"] + "_")]
        series = [Detection(np.array(r["object_points_3d"]).reshape(-1, 3),
                            np.array(r["image_points_2d"]).reshape(-1, 2))
                  for r in sorted(rows, key=lambda p: p["cam_name"])]
        validate_samples(series, list(range(len(series))))
        boards.append(series)
    tracks, timing = {}, None
    if motion:
        raw, frame_ids = kb._samples(path / "pose-sync", cameras, Event())
        hashes = {file.relative_to(path).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                  for layer in ("pose", "pose-sync") for file in (path / layer).glob("*_json/*.json")}
        timing = check_timing(videos, frame_ids, hashes)
        for side, indices in (("left", [11, 13, 15]), ("right", [12, 14, 16])):
            pts = raw[:, :, indices, :]
            tracks[side] = np.where(pts[:, :, :, 2:] > .5, pts[:, :, :, :2], np.nan), None
    folds = []
    for i, ids in enumerate(([0, 4, 8], [1, 5, 6], [2, 3, 7])):
        selected = np.isin(np.arange(9), ids)
        training, testing = [], []
        for series in boards:
            mask = np.array_split(np.arange(len(series)), 3)[i]
            training.append([v for j, v in enumerate(series) if j not in mask])
            testing.append([series[j] for j in mask])
        result = compare(training, testing, xyz[~selected], uv[:, ~selected], xyz[selected], uv[:, selected],
                         tracks, [tuple(c["size"]) for c in cameras])
        folds.append(dict(held_point_ids=ids, **result))
    return dict(views=list(map(len, boards)), motion=motion, timing=timing, folds=folds)


def history(paths):
    seen, movements, result = set(), set(), []
    for p in paths:
        labels = json.loads((p / "calibration/Image_points.json").read_text(encoding="utf-8-sig"))
        identity = json.dumps(labels["extrinsics"], sort_keys=True)
        if identity in seen:
            continue
        seen.add(identity)
        digest = hashlib.sha256()
        files = sorted((p / "pose-sync").glob("*_json/*.json"))
        for file in files:
            digest.update(file.read_bytes())
        candidate = digest.digest()
        motion = bool(files) and candidate not in movements
        result.append(_history(p, motion=motion))
        movements.add(candidate)
    return result


def summarize(rows):
    """Paired complete sets only. Report every incomplete solve separately."""
    valid = [row["methods"] for row in rows if "methods" in row]
    report = dict(total=len(rows), paired=len(valid),
                  failures=[r for r in rows if "failed" in r], methods={})
    if not valid:
        return report
    for name in METHODS:
        trials = [row[name] for row in valid]
        row = report["methods"][name] = {}
        for key in ("length_mm", "position_mm", "corner_px"):
            row[key] = np.percentile(np.concatenate([t[key] for t in trials]), [50, 95]).tolist()
        row["scene_both_p95_at_most_8px"] = sum(max(t["scene_fit_p95_px"]) <= 8 for t in trials)
        row["maximum_focal_change_pct"] = max(t["max_focal_change_pct"] for t in trials)
        row["minimum_jacobian_ratio"] = min(t["min_jacobian_ratio"] for t in trials)
        for label in ("0.6", "1.8", "left", "right"):
            if label not in trials[0]:
                continue
            angles = [t[label] for t in trials]
            row[label] = {key: sum(t[key] for t in angles) for key in ("common", "valid", "total")}
            covered = [t for t in angles if t["common"]]
            if not covered:
                continue
            for key in ("mae_deg", "change_from_pnp_deg", "relative_span"):
                if key in covered[0]:
                    row[label][key] = np.average([t[key] for t in covered], axis=0,
                                                 weights=[t["common"] for t in covered]).tolist()
            if "mae_deg" in covered[0]:
                row[label]["lower_mae"] = sum(t[name][label]["mae_deg"] < t["pnp"][label]["mae_deg"]
                                               for t in valid if t[name][label]["common"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, action="append", default=[])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--summary", action="store_true", help="Report the aggregate metrics only.")
    args = parser.parse_args()
    runs = {kind: [dict(seed=seed, **simulate(seed, kind)) for seed in range(300, 300 + args.seeds)]
            for kind in ("clean", "corner_error", "scene_error")}
    archive = history(args.project)
    if args.summary:
        runs = {k: summarize(v) for k, v in runs.items()}
        archive = [summarize(r["folds"]) for r in archive]
    print(json.dumps(dict(opencv=cv2.__version__, scipy=scipy.__version__, synthetic=runs,
                          archive=archive), ensure_ascii=False, allow_nan=False))
