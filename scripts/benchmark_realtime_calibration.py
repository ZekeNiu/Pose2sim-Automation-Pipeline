"""Compare geometry on existing Demo_SinglePerson associations, without rerunning tracking.

Run with a dedicated output directory. For --caliscope1 put the isolated 1.0.0
wheel on PYTHONPATH in this process only. No tracker or model is downloaded.
"""

import argparse
import csv
from importlib.metadata import version
import json
from pathlib import Path
import time

import cv2
import numpy as np

from pose2sim_pipeline_gui.live_geometry import Camera, load_cameras
from pose2sim_pipeline_gui.realtime_calibration_core import check_reference
from pose2sim_pipeline_gui.realtime_calibration_fit import (
    Detection,
    fit_board,
    fit_motion,
    fit_scene,
    held_out,
)


def load_demo(project):
    cams = load_cameras(project / "calibration/Calib_qualisys.toml")
    paths = {
        k: {int(p.stem.split("_")[-1]): p for p in (project / "pose-associated" / (k + "_json")).glob("*.json")}
        for k in cams
    }
    frames = []
    for i in sorted(set.intersection(*(set(l) for l in paths.values()))):
        frame = {}
        for name, values in paths.items():
            people = json.loads(values[i].read_text(encoding="utf-8"))["people"]
            points = people[0]["pose_keypoints_2d"] if len(people) == 1 else []
            frame[name] = (
                i / 60.0,
                {j: (x, y) for j, (x, y, score) in enumerate(np.reshape(points, (-1, 3))) if score > 0.5},
            )
        frames.append(frame)
    return cams, frames


def isolated_api(cameras, training, directory):
    import pandas as pd
    from caliscope.api import CameraArray, CameraData, FrameTimestamps, ImagePoints, calibrate_extrinsics

    model = CameraArray(
        {
            i: CameraData(i, c.size, matrix=c.matrix.copy(), distortions=c.distortion.copy())
            for i, c in enumerate(cameras.values())
        }
    )
    # Check sparse source IDs and irregular offsets independently. The library
    # indexes each camera by CSV row order; it does not preserve frame_index.
    with (directory / "variable.csv").open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(
            [
                ["cam_id", "frame_index", "frame_time"],
                [0, 12, 0.010],
                [1, 21, 0.013],
                [0, 16, 0.059],
                [1, 22, 0.044],
            ]
        )
    probe = FrameTimestamps.from_csv(directory / "variable.csv")
    assert probe.time_for(0, 1) == 0.059 and probe.time_for(1, 0) == 0.013
    times = FrameTimestamps({i: {j: s[name][0] for j, s in enumerate(training)} for i, name in enumerate(cameras)})
    path = directory / "timestamps.csv"
    times.to_csv(path)
    restored = FrameTimestamps.from_csv(path)
    rows = [
        dict(
            cam_id=i,
            sync_index=j,
            frame_time=restored.time_for(i, j),
            object_id=0,
            keypoint_id=k,
            img_loc_x=x,
            img_loc_y=y,
        )
        for i, name in enumerate(cameras)
        for j, s in enumerate(training)
        for k, (x, y) in s[name][1].items()
    ]
    result = calibrate_extrinsics(
        ImagePoints(pd.DataFrame(rows)), model, constraints=None, refine_intrinsics=False, progress=None
    )
    fitted = result.capture_volume.camera_array.posed_cameras
    output = {}
    for i, name in enumerate(cameras):
        c = fitted[i]
        r, t = c.rotation, c.translation.ravel()
        output[name] = Camera(c.size, c.matrix, c.distortions, np.column_stack((r, t)), -r.T @ t)
    return output


def synthetic_check(cameras, trials=10):
    """Ideal fixed cameras. No detector, actual timing, or human accuracy claim."""
    rng = np.random.default_rng(150)
    cams = dict(list(cameras.items())[:2])
    names = list(cams)
    baseline = np.linalg.norm(cams[names[0]].center - cams[names[1]].center)

    def observe(camera, xyz):
        uv = cv2.projectPoints(
            xyz, camera.extrinsic[:, :3], camera.extrinsic[:, 3], camera.matrix, camera.distortion
        )[0].reshape(-1, 2)
        if np.any(uv < 0) or np.any(uv >= camera.size):
            raise ValueError("模拟点超出画面")
        return uv + rng.normal(0.0, 0.3, uv.shape)

    board = np.array([[x * 0.04, -y * 0.04, 0.0] for x in range(1, 8) for y in range(1, 5)])
    corners = np.array([[x, y, z] for x in (-0.3, 0.05) for y in (-0.2, 0.15) for z in (0.0, 1.2)])
    # Three heights, two depths, three axes. No fitted points are reused.
    rods = [
        np.array([p, p + direction * 0.25])
        for z in (0.1, 0.75, 1.35)
        for y in (-0.25, 0.02)
        for p in [np.array([-0.28, y, z])]
        for direction in np.eye(3)
    ]
    groups = {
        k: {"failures": [], "length": [], "elapsed": [], "position": []}
        for k in ("single_placement", "three_placements", "surveyed", "moving_points")
    }
    for _ in range(trials):
        captures = [
            {k: Detection(board, observe(c, board + t)) for k, c in cams.items()}
            for t in ([0.0, 0.0, 0.0], [-0.3, 0.15, 0.8], [-0.35, -0.03, 1.25])
        ]
        scene = {k: observe(c, corners).tolist() for k, c in cams.items()}
        frames = []
        for i in range(48):
            xyz = rng.uniform([-0.32, -0.25, 0.15], [-0.03, 0.1, 1.5], (16, 3))
            frames.append({k: (i / 25, dict(enumerate(observe(c, xyz)))) for k, c in cams.items()})
        observed = [{k: observe(c, rod).tolist() for k, c in cams.items()} for rod in rods]
        for key, group in groups.items():
            start = time.perf_counter()
            try:
                if key == "moving_points":
                    fitted, _ = fit_motion(cams, frames, baseline)
                elif key == "surveyed":
                    fitted, _ = fit_scene(cams, scene, corners * 1000)
                else:
                    fitted, _ = fit_board(cams, captures[: 1 if key == "single_placement" else 3])
            except ValueError as exc:
                group["failures"].append(str(exc))
                continue
            group["elapsed"].append(1000 * (time.perf_counter() - start))
            for endpoints, pixels in zip(rods, observed):
                # Motion uses camera 1 as the world frame. Compare against exact
                # camera-1 coordinates without fitting an evaluation transform.
                if key == "moving_points":
                    anchor = cams[names[0]].extrinsic
                    local = endpoints @ anchor[:, :3].T + anchor[:, 3]
                    endpoints = local[:, [2, 0, 1]] * [-1.0, 1.0, -1.0]
                try:
                    result = check_reference(fitted, pixels, 250.0, endpoints * 1000)
                except ValueError:
                    continue
                group["length"].append(abs(result["error_mm"]))
                group["position"].extend(result["position_error_mm"])
    for group in groups.values():
        group["valid_segments"] = len(group["length"])
        group["successful_fits"] = len(group["elapsed"])
        for key in ("elapsed", "length", "position"):
            arr = group.pop(key)
            group[key + ("_ms" if key == "elapsed" else "_mm")] = (
                np.percentile(arr, (50, 95)).tolist() if arr else None
            )
    return dict(
        seed=150,
        gaussian_px_sd=0.3,
        cameras=names,
        trials=trials,
        segments_per_trial=len(rods),
        percentiles=[50, 95],
        known_intrinsics=True,
        methods=groups,
    )


def background_probe(project):
    """Estimate dominant image movement. No static regions were annotated."""
    import av

    orb = cv2.ORB_create(1800)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    rows = []
    for path in sorted((project / "videos").glob("cam*.mp4")):
        with av.open(str(path)) as stream:
            shots = {
                i: cv2.resize(frame.to_ndarray(format="gray"), None, fx=0.5, fy=0.5)
                for i, frame in enumerate(stream.decode(video=0))
                if i in (0, 30, 60, 90)
            }
        base = shots.pop(0)
        source, desc = orb.detectAndCompute(base, None)
        h, w = base.shape
        anchors = np.array([[[0.04, 0.04], [0.96, 0.04], [0.04, 0.96], [0.96, 0.96], [0.5, 0.5]]]) * [w, h]
        shots["shifted"] = cv2.warpAffine(base, np.array([[1.0, 0.0, 4.0], [0.0, 1.0, -3.0]]), (w, h))
        for i, image in shots.items():
            target, other = orb.detectAndCompute(image, None)
            matches = [a for a, b in matcher.knnMatch(desc, other, k=2) if a.distance < 0.75 * b.distance]
            x = np.array([source[m.queryIdx].pt for m in matches])
            y = np.array([target[m.trainIdx].pt for m in matches])
            homography, mask = cv2.findHomography(x, y, cv2.RANSAC, 1.5)
            delta = 2 * (cv2.perspectiveTransform(anchors, homography) - anchors)
            rows.append(
                dict(
                    camera=path.stem,
                    index=i,
                    matches=len(matches),
                    inliers=int(mask.sum()),
                    displacement_px=np.linalg.norm(delta, axis=2).ravel().tolist(),
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--caliscope1", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    if root.is_relative_to(args.project.resolve()):
        raise ValueError("请将测试结果保存到项目目录之外")
    root.mkdir(parents=True, exist_ok=True)
    cams, frames = load_demo(args.project)
    split = len(frames) * 3 // 4
    method = "caliscope1" if args.caliscope1 else "local"
    if args.caliscope1 and version("caliscope") != "1.0.0":
        raise ValueError("请先隔离加载 Caliscope 1.0.0")
    report = dict(
        method=method,
        caliscope=version("caliscope"),
        opencv=cv2.__version__,
        numpy=np.__version__,
        frames=len(frames),
        train=split,
        time_basis="associated frame numbers at 60 Hz, no sensor clock",
        data="Demo_SinglePerson pose-associated, selected using existing calibration",
        reference=held_out(cams, frames[split:]),
        runs=[],
    )
    for names in (tuple(cams)[:2], tuple(cams)):
        chosen = {n: cams[n] for n in names}
        record = dict(devices=names)
        start = time.perf_counter()
        try:
            if args.caliscope1:
                calibrated = isolated_api(chosen, frames[:split], root)
            else:
                calibrated, quality = fit_motion(chosen, frames)
                record["quality"] = quality
            record["held_out"] = held_out(calibrated, frames[split:])
            ref, estimated = [group[names[0]].extrinsic[:, :3] for group in (cams, calibrated)]
            record["relative_rotation_error_deg"] = {
                n: float(
                    np.degrees(
                        np.linalg.norm(
                            cv2.Rodrigues(
                                cams[n].extrinsic[:, :3] @ ref.T @ estimated @ calibrated[n].extrinsic[:, :3].T
                            )[0]
                        )
                    )
                )
                for n in names[1:]
            }
        except Exception as exc:
            record["failure"] = str(exc)
        record["elapsed_s"] = time.perf_counter() - start
        report["runs"].append(record)
        print(record)
    if not args.caliscope1:
        report["synthetic"] = synthetic_check(cams)
        report["dominant_motion"] = background_probe(args.project)
        print(report["synthetic"])
    (root / (method + ".json")).write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
