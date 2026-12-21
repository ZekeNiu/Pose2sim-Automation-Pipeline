"""Offline two-camera experiment. Never writes to a project or produces an applicable TOML.

Run as python -m scripts.audit_joint_calibration PROJECT OUTSIDE_PROJECT.
The optional Kineo runtime is required only for the command, not for the tests.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import scipy
import toml
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.distance import pdist

from pose2sim_pipeline_gui import kineo_bridge as kb
from pose2sim_pipeline_gui import kineo_runtime as runtime
from pose2sim_pipeline_gui.kineo_geometry import convert_exports


def read_scene(project, cameras):
    cfg = toml.load(project / "Config.toml")
    ext = cfg["calibration"]["calculate"]["extrinsics"]
    if ext["extrinsics_method"] != "scene" or ext.get("moving_cameras"):
        raise ValueError("仅评估固定机位及同一组已知场景点。")
    if cfg["pose"]["pose_model"].lower() not in ("body_with_feet", "halpe_26", "body", "coco_17"):
        raise ValueError("请确认已有同步姿态为兼容的单人 COCO17 或 HALPE26。")
    xyz = np.array(ext["scene"]["object_coords_3d"], float)
    if xyz.shape != (9, 3) or not np.isfinite(xyz).all() or np.min(pdist(xyz)) < 1e-6:
        raise ValueError("本三折试验需要九个不同的已知场景点，单位米。")
    data = (project / "calibration/Image_points.json").read_text(encoding="utf-8-sig")
    rows = json.loads(data)["extrinsics"]
    table = {r["cam_name"]: r for r in rows}
    if len(rows) != 2 or set(table) != {Path(c["video"]).name for c in cameras}:
        raise ValueError("外参机位重复、缺失或与录像不符。")
    obs = []
    for cam in cameras:
        row = table[Path(cam["video"]).name]
        points = np.array(row["object_points_3d"], float).reshape(9, 3)
        index = np.linalg.norm(xyz[:, None] - points, axis=2) < 1e-6
        if not (np.all(index.sum(0) == 1) and np.all(index.sum(1) == 1)):
            raise ValueError("场景点与配置未能一一对应。")
        uv = np.array(row["image_points_2d"], float).reshape(9, 2)[index.argmax(1)]
        if not ((uv >= 0) & (uv < cam["size"])).all() or np.min(pdist(uv)) < 1e-6:
            raise ValueError("外参点击重复、非有限或超出画面。")
        obs.append(uv)
    return xyz, np.array(obs)


def folds(ids, fps):
    """Disjoint sets of 3 scene points and disjoint contiguous 20% time blocks."""
    if len(ids) < 60 or not np.all(np.diff(ids) > 0) or not np.isfinite(fps) or fps <= 0:
        raise ValueError("时刻不足、顺序错误或帧率异常。")
    for i, subset in enumerate(([0, 4, 8], [1, 5, 6], [2, 3, 7])):
        start = len(ids) * (5 + 35 * i) // 100
        held = np.arange(start, start + len(ids) // 5)
        train = (ids < ids[held[0]] - 0.2 * fps) | (ids > ids[held[-1]] + 0.2 * fps)
        if train.sum() < 25:
            raise ValueError("排除留出段及缓冲时间后，拟合帧数不足。")
        yield np.isin(np.arange(9), subset), train, held


def pose_rows(rows, cameras):
    return np.array([rows[c["name"]]["rotation"] + rows[c["name"]]["translation"] for c in cameras], float)


def kineo_train(cameras, observations, times, baseline):
    """Call the actual 0.4.0 worker, providing only the training frames."""
    with tempfile.TemporaryDirectory() as scratch:
        job = Path(scratch)
        kb._write_json(
            job / "input.json", {"cameras": cameras, "intrinsics": "known", "baseline_m": baseline}
        )
        np.savez(job / "points.npz", points=observations, times=times)
        kb._run(
            [
                str(runtime.PYTHON),
                "-I",
                "-B",
                "-X",
                "utf8",
                "-u",
                str(Path(kb.__file__).with_name("kineo_worker.py")),
                str(job),
                str(runtime.KINEO),
                str(runtime.MOGE),
                str(runtime.MODEL),
            ],
            job,
            lambda line: None,
            Event(),
        )
        rows = convert_exports(job / "exports", cameras, baseline)
        kb._locked_intrinsics(cameras, rows)
        return pose_rows(rows, cameras)


def rotations(rt):
    return np.array([cv2.Rodrigues(row[:3])[0] for row in rt])


def centers(rt):
    return -np.einsum("cji,cj->ci", rotations(rt), rt[:, 3:])


def project_points(lenses, rt, xyz):
    return np.array(
        [cv2.projectPoints(xyz, row[:3], row[3:], k, d)[0].reshape(-1, 2) for (k, d), row in zip(lenses, rt)]
    )


def front(rt, xyz):
    return np.all(rotations(rt)[:, 2] @ xyz.T + rt[:, 5, None] > 1e-6, axis=0)


def scene_only(lenses, xyz, uv):
    if len(xyz) < 6 or np.linalg.matrix_rank(xyz - xyz.mean(0)) < 2:
        raise ValueError("拟合场景点不足或共线。")
    poses = []
    for (k, d), xy in zip(lenses, uv):
        ok, r, t = cv2.solvePnP(xyz * 1000, np.ascontiguousarray(xy), k, d)
        if not ok:
            raise ValueError("场景点 PnP 求解失败。")
        poses.append(np.r_[r.ravel(), t.ravel() / 1000])
    rt = np.array(poses)
    if not front(rt, xyz).all() or pdist(centers(rt))[0] < 1e-5:
        raise ValueError("场景点深度异常或相机中心重合。")
    return rt


def align_rigid(lenses, reference, rt, xyz, uv):
    """Register Kineo with training anchors only. Its baseline and relative pose stay fixed."""
    r1, r2 = rotations(rt)
    rotation = r2 @ r1.T
    offset = rt[1, 3:] - rotation @ rt[0, 3:]

    def rig(first):
        r = cv2.Rodrigues(rotation @ cv2.Rodrigues(first[:3])[0])[0]
        return np.array([first, np.r_[r.ravel(), rotation @ first[3:] + offset]])

    result = least_squares(lambda x: (project_points(lenses, rig(x), xyz) - uv).ravel(), reference[0])
    if not result.success or not front(rig(result.x), xyz).all():
        raise ValueError("无法将人体外参刚性配准到场景。")
    return rig(result.x)


def triangulate(lenses, rt, uv):
    """Two-view normalized DLT followed by a two-camera cheirality test."""
    rays = [
        cv2.undistortPoints(np.ascontiguousarray(row), k, d).reshape(-1, 2).T
        for row, (k, d) in zip(uv, lenses)
    ]
    p = np.concatenate((rotations(rt), rt[:, 3:, None]), axis=2)
    xyzw = cv2.triangulatePoints(*p, *rays).T
    finite = np.abs(xyzw[:, 3]) > 1e-9
    xyz = np.zeros_like(xyzw[:, :3])
    xyz[finite] = xyzw[finite, :3] / xyzw[finite, 3:]
    return xyz, finite & front(rt, xyz)


def refined_length_errors(lenses, rt, xyz, uv):
    """Refine held-out 3D points alone. The cameras and known lengths are never fitted."""
    guess, valid = triangulate(lenses, rt, uv)
    if not valid.all():
        raise ValueError("非线性复核的初始深度异常。")
    result = least_squares(
        lambda x: (project_points(lenses, rt, x.reshape(-1, 3)) - uv).ravel(), guess.ravel()
    )
    check = result.x.reshape(-1, 3)
    if not result.success or not front(rt, check).all():
        raise ValueError("非线性三角化失败。")
    return 1000 * np.abs(pdist(check) - pdist(xyz))


def body_points(frames):
    obs = frames.transpose(1, 0, 2, 3).reshape(2, -1, 3).astype(float)
    visible = (obs[:, :, 2] > 0.5).all(0)
    return obs[:, visible, :2]


def offset_controls(train_frames, train_ids):
    """Keep the same camera-1 landmark IDs and visibility across -1, 0, +1 frame."""
    adjacent = np.diff(train_ids) == 1
    middle = 1 + np.flatnonzero(adjacent[:-1] & adjacent[1:])
    reference = train_frames[middle, 0]
    shifted = [train_frames[middle + dt, 1] for dt in (-1, 0, 1)]
    common = np.logical_and.reduce([row[..., 2] > 0.5 for row in (reference, *shifted)])
    for dt, second in zip((-1, 0, 1), shifted):
        yield dt, np.array([reference[common, :2], second[common, :2]], dtype=float)


def robust(uv_error):
    # Squared vector norm after this transformation equals 2*(sqrt(1+||e/5||²)-1).
    z = uv_error / 5.0
    return z * np.sqrt(2.0 / (1.0 + np.sqrt(1.0 + (z * z).sum(axis=2, keepdims=True))))


def joint_fit(lenses, initial, xyz, uv, body, weight):
    """Fixed-intrinsic bundle adjustment with separate mean losses for each source."""
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("人体相对权重须为非负有限数。")
    if weight == 0:
        control = least_squares(
            lambda x: robust(project_points(lenses, x.reshape(2, 6), xyz) - uv).ravel(), initial.ravel()
        )
        if not control.success or not front(control.x.reshape(2, 6), xyz).all():
            raise ValueError("稳健场景对照拟合失败。")
        return control.x.reshape(2, 6)
    if body.shape[1] < 40:
        raise ValueError("共同人体观测过少。")
    selected = np.linspace(0, body.shape[1] - 1, min(400, body.shape[1]), dtype=int)
    points, good = triangulate(lenses, initial, body[:, selected])
    if good.mean() < 0.8 or np.linalg.matrix_rank(points[good] - points[good].mean(0)) < 3:
        raise ValueError("人体深度异常或空间分布退化。")
    points, body = points[good], body[:, selected[good]]
    n, m = len(xyz), len(points)

    def residual(x):
        rt = x[:12].reshape(2, 6)
        anchors = robust(project_points(lenses, rt, xyz) - uv)
        targets = robust(project_points(lenses, rt, x[12:].reshape(-1, 3)) - body)
        return np.r_[anchors.ravel(), targets.ravel() * np.sqrt(weight * n / m)]

    # Each image measurement depends on its camera and (for human observations)
    # a single 3D landmark. Keep the finite difference system sparse.
    pattern = lil_matrix((4 * (n + m), 12 + 3 * m), dtype=int)
    for c in range(2):
        pattern[2 * n * c : 2 * n * (c + 1), 6 * c : 6 * c + 6] = 1
        start = 4 * n + 2 * m * c
        pattern[start : start + 2 * m, 6 * c : 6 * c + 6] = 1
        for axis in range(3):
            pattern[start + np.arange(2 * m), 12 + 3 * (np.arange(2 * m) // 2) + axis] = 1
    result = least_squares(
        residual,
        np.r_[initial.ravel(), points.ravel()],
        jac_sparsity=pattern.tocsr(),
        x_scale="jac",
        tr_options={"atol": 1e-10, "btol": 1e-10},
        max_nfev=100,
    )
    rt = result.x[:12].reshape(2, 6)
    if not result.success or not front(rt, xyz).all() or not front(rt, result.x[12:].reshape(-1, 3)).all():
        raise ValueError(f"联合试验未收敛或出现非正深度。{result.message}")
    return rt


def stats(values):
    median, p95 = np.percentile(values, [50, 95])
    return {"count": int(values.size), "median": float(median), "p95": float(p95)}


def score(lenses, candidates, xyz, uv, body):
    """Use a single positive-depth intersection for every comparison."""
    if body.shape[1] < 20:
        raise ValueError("留出人体观测不足。")
    reconstructed = {name: triangulate(lenses, rt, body) for name, rt in candidates.items()}
    common = np.logical_and.reduce([mask for _, mask in reconstructed.values()])
    if common.sum() < 20 or common.mean() < 0.8:
        raise ValueError("共同正深度人体观测不足。")
    measures, diagnostics = {}, {}
    for name, rt in candidates.items():
        points, valid = reconstructed[name]
        check, ok = triangulate(lenses, rt, uv)
        if not ok.all() or not front(rt, xyz).all():
            raise ValueError(f"{name} 有留出场景点深度异常。")
        r1, r2 = rotations(rt)
        measures[name] = {
            "scene_px": np.linalg.norm(project_points(lenses, rt, xyz) - uv, axis=2),
            "body_px": np.linalg.norm(project_points(lenses, rt, points[common]) - body[:, common], axis=2),
            "length_abs_mm": 1000 * np.abs(pdist(check) - pdist(xyz)),
            "position_mm": 1000 * np.linalg.norm(check - xyz, axis=1),
        }
        diagnostics[name] = {
            "positive_body": int(valid.sum()),
            "available_body": len(valid),
            "common_body": int(common.sum()),
            "positive_scene": int(ok.sum()),
            "baseline_m": float(pdist(centers(rt))[0]),
            "relative_angle_deg": float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(r2 @ r1.T)[0]))),
        }
    return measures, diagnostics


def summarize(fold_values):
    summary = {}
    for method, fields in fold_values[0].items():
        summary[method] = {}
        for key in fields:
            pooled = np.concatenate([fold[method][key] for fold in fold_values], axis=-1)
            item = stats(pooled)
            if pooled.ndim == 2:
                item["per_camera"] = [stats(row) for row in pooled]
            summary[method][key] = item
    return summary


def image_shift(clip, video):
    """Dominant feature displacements only. No stabilization or correction."""

    def gray_frame(path, index):
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
        finally:
            cap.release()
        if not ok:
            raise ValueError(f"无法读取 {path.name} 第 {index} 帧。")
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    original = gray_frame(clip, 0)
    corners = cv2.goodFeaturesToTrack(original, 1500, 0.006, 12)
    if corners is None:
        raise ValueError("外参画面缺少可跟踪特征。")
    result = {}
    for i in [0, 200, 500]:
        current = gray_frame(video, i)
        if current.shape != original.shape:
            raise ValueError("外参与正式录像分辨率或方向不一致。")
        end, forward, _ = cv2.calcOpticalFlowPyrLK(original, current, corners, None)
        start, back, _ = cv2.calcOpticalFlowPyrLK(current, original, end, None)
        mask = (
            (forward[:, 0] == 1) & (back[:, 0] == 1) & (np.linalg.norm((start - corners)[:, 0], axis=1) < 0.7)
        )
        if mask.sum() < 20:
            raise ValueError("双向跟踪的共同特征不足。")
        homography, inliers = cv2.findHomography(corners[mask], end[mask], cv2.RANSAC, 1.5)
        if homography is None or inliers.sum() < 20:
            raise ValueError("画面主导运动不确定。")
        delta = (end - corners)[mask][inliers[:, 0] > 0, 0]
        result[str(i)] = dict(**stats(np.linalg.norm(delta, axis=1)), median_xy=np.median(delta, 0).tolist())
    return result


def frame_offset(camera, hashes):
    def by_digest(folder):
        frames = defaultdict(list)
        prefix = f"{folder}/{camera}_json/"
        for path, digest in hashes.items():
            if not path.startswith(prefix):
                continue
            match = re.search(r"_(\d+)(?:_keypoints)?$", Path(path).stem)
            if not match:
                raise ValueError("姿态帧名无法解析。")
            frames[digest].append(int(match[1]))
        return frames

    raw, synced = by_digest("pose"), by_digest("pose-sync")
    if any(len(positions) != 1 or len(raw.get(key, [])) != 1 for key, positions in synced.items()):
        raise ValueError("同步帧无法对应唯一的原始姿态。")
    differences = {raw[key][0] - positions[0] for key, positions in synced.items()}
    if len(differences) != 1:
        raise ValueError("同步帧偏移不一致。")
    return differences.pop(), len(synced), sorted(i for row in raw.values() for i in row)


def check_timing(videos, ids, hashes):
    """Report timestamps relative to each first used frame, never infer physical sync."""
    import av

    source_times, offsets = [], {}
    for video in videos:
        shift, matched, raw_ids = frame_offset(video.stem, hashes)
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            times = sorted(
                float(packet.pts * packet.time_base)
                for packet in container.demux(stream)
                if packet.pts is not None
            )
            if len(times) != stream.frames or raw_ids != list(range(len(times))):
                raise ValueError("现有试验只支持原始姿态逐帧覆盖的录像。")
        if ids[0] + shift < 0 or ids[-1] + shift >= len(times) or np.min(np.diff(times)) <= 0:
            raise ValueError("录像时间轴或姿态帧编号异常。")
        t = np.array(times)[ids + shift]
        source_times.append(t - t[0])
        offsets[video.stem] = {
            "raw_minus_sync_frames": shift,
            "matched": matched,
            "fps": float(1 / np.median(np.diff(times))),
        }
    return {
        "cameras": offsets,
        "max_relative_pts_diff_ms": float(1000 * np.max(np.abs(source_times[0] - source_times[1]))),
    }


def audit(project):
    reference = project / "calibration/Calib_scene.toml"
    videos = kb._videos(project)
    if len(videos) != 2:
        raise ValueError("该离线试验仅适用于双机。")
    paths = [
        reference,
        project / "Config.toml",
        project / "calibration/Image_points.json",
        *videos,
        *[project / "calibration/extrinsics" / v.name for v in videos],
        *sorted((project / "pose").glob("*_json/*.json")),
        *sorted((project / "pose-sync").glob("*_json/*.json")),
    ]
    hashes = {p.relative_to(project).as_posix(): runtime.digest(p) for p in paths}
    cameras, fps = kb._describe(videos, reference)
    lenses = [(np.array(c["matrix"]), np.array(c["distortions"])) for c in cameras]
    xyz, uv = read_scene(project, cameras)
    observations, ids = kb._samples(project / "pose-sync", cameras, Event())
    original = pose_rows(kb._camera_table(reference), cameras)
    reproduced = scene_only(lenses, xyz, uv)
    if not np.allclose(original, reproduced, atol=1e-6, rtol=0):
        raise ValueError("使用已有内参和场景点击无法复现原外参。")
    report = {
        "kind": "exploratory_only",
        "timing": check_timing(videos, ids, hashes),
        "versions": {
            "kineo": runtime.REVISION,
            "cv2": cv2.__version__,
            "scipy": scipy.__version__,
            "numpy": np.__version__,
        },
        "camera_order": [c["name"] for c in cameras],
        "fps": fps,
        "scene_rank": int(np.linalg.matrix_rank(xyz - xyz.mean(0))),
        "original_scene_training_rms_px": np.sqrt(
            np.mean(np.sum((project_points(lenses, original, xyz) - uv) ** 2, 2), 1)
        ).tolist(),
        "dominant_shift_px": {
            v.stem: image_shift(project / "calibration/extrinsics" / v.name, v) for v in videos
        },
        "folds": [],
        "sha256": hashes,
    }
    fold_values, checks = [], {"raw": [], "registered": []}
    for i, (test, train, held) in enumerate(folds(ids, fps)):
        x, y = xyz[~test], uv[:, ~test]
        initial = scene_only(lenses, x, y)
        print(f"第 {i + 1} 折，训练 {train.sum()} 帧，留出 {len(held)} 帧。", flush=True)
        krt = kineo_train(cameras, observations[train], ids[train] / fps, float(pdist(centers(initial))[0]))
        candidates = {
            "original_in_sample": original,
            "scene_pnp": initial,
            "kineo_registered": align_rigid(lenses, initial, krt, x, y),
        }
        body = body_points(observations[train])
        for weight in [0, 0.25, 1, 4]:
            candidates[f"robust_w{weight}"] = joint_fit(lenses, initial, x, y, body, weight)
        for dt, common in offset_controls(observations[train], ids[train]):
            candidates[f"cam02_shift_{dt}"] = joint_fit(lenses, initial, x, y, common, weight=1)
        measurements, diagnostics = score(
            lenses, candidates, xyz[test], uv[:, test], body_points(observations[held])
        )
        for label, pose in (("raw", krt), ("registered", candidates["kineo_registered"])):
            checks[label].append(refined_length_errors(lenses, pose, xyz[test], uv[:, test]))
        # Persist only diagnostics, never the cameras or individual human landmarks.
        report["folds"].append(
            {
                "held_scene_ids": np.flatnonzero(test).tolist(),
                "held_frame_ids": ids[held].tolist(),
                "train_frame_ids": ids[train].tolist(),
                "max_body_pairs": len(held) * 17,
                "diagnostics": diagnostics,
                "metrics": summarize([measurements]),
            }
        )
        fold_values.append(measurements)
    report["pooled"] = summarize(fold_values)
    report["kineo_refined_length_abs_mm"] = {
        label: stats(np.concatenate(errors)) for label, errors in checks.items()
    }
    if any(runtime.digest(p) != hashes[p.relative_to(project).as_posix()] for p in paths):
        raise ValueError("试验期间输入发生变化。")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    root, output = args.project.resolve(), args.report.resolve()
    if output.is_relative_to(root) or output.suffix != ".json" or output.exists():
        parser.error("输出须为试次以外的新 JSON 文件。")
    runtime.verify_runtime(False)
    report = audit(root)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(output)


if __name__ == "__main__":
    main()
