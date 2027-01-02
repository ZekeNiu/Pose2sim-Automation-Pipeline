"""Offline experiment on paired single-person, two-camera HALPE26 replays.

With MotionLab's Python run scripts/audit_pose_consensus.py SOURCE NEW_WORKSPACE.
SOURCE is a completed full-pose comparison containing projects/{A0r,A1,B0,B1,D0,D1}.
No recordings or previous analyses are changed. Does not choose parameters from IK.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

import cv2
import numpy as np
import toml

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose2sim_pipeline_gui.live_geometry import Camera, HALPE_26, load_cameras

PAIRS = (("A0r", "A1"), ("B0", "B1"), ("D0", "D1"))
STAGES = ["triangulation", "filtering", "markerAugmentation", "kinematics", "reports"]


def essential(cameras: tuple[Camera, Camera]) -> np.ndarray:
    left, right = (c.extrinsic for c in cameras)
    rotation = right[:, :3] @ left[:, :3].T
    x, y, z = right[:, 3] - rotation @ left[:, 3]
    if np.linalg.norm((x, y, z)) < 1e-8:
        raise ValueError("Coincident cameras")
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ rotation


def sampson(left, right, matrix):
    """Squared first-order geometric distance on undistorted normalized rays."""
    l2, l1 = left @ matrix.T, right @ matrix
    den = np.sum(l1[..., :2]**2 + l2[..., :2]**2, axis=-1)
    residual = np.sum(right * l2, axis=-1)
    return np.divide(residual**2, den, out=np.full_like(den, np.inf), where=den > 1e-16)


def select(observations, cameras, frame_ids, confidence=.3):
    """Input axes: mode (original/flip), camera, time, landmark, (x,y,score).

    Output is one original observation per camera, time and landmark. Candidates
    must improve epipolar consistency and agree with neighbours in each view.
    No recursive predictions, time extrapolation or merging of partial points.
    """
    points = np.asarray(observations, dtype=float)
    frames = np.asarray(frame_ids)
    if (points.ndim != 5 or points.shape[:2] != (2, 2) or points.shape[-1] != 3
            or frames.shape != (points.shape[2],) or not np.all(np.diff(frames) > 0)):
        raise ValueError("Invalid paired observation axes")
    valid = np.isfinite(points).all(axis=-1) & (points[..., 2] > confidence)
    rays = np.ones_like(points)
    for i, camera in enumerate(cameras):
        size = np.asarray(camera.size)
        pixels = points[:, i, ..., :2]
        valid[:, i] &= ((pixels >= 0) & (pixels < size)).all(axis=-1)
        if pixels.size:
            uv = np.where(valid[:, i, ..., None], pixels, 0.)
            rays[:, i, ..., :2] = cv2.undistortPoints(
                uv.reshape(-1, 1, 2), camera.matrix, camera.distortion
            ).reshape(pixels.shape)
    valid &= np.isfinite(rays).all(axis=-1)
    paired = valid.all(axis=(0, 1))
    usable = np.zeros_like(paired)
    usable[1:-1] = (paired[:-2] & paired[1:-1] & paired[2:]
                    & ((frames[2:] - frames[:-2]) == 2)[:, None])
    centre = rays.mean(axis=0)
    prediction = (np.roll(centre, 1, axis=1) + np.roll(centre, -1, axis=1)) / 2
    deviation = np.sum((rays - prediction)**2, axis=-1)
    temporal_ok = deviation[1] <= deviation[0]
    matrix = essential(cameras)
    best = sampson(rays[0, 0], rays[0, 1], matrix)
    usable &= np.isfinite(best)
    chosen = np.zeros_like(valid[0])
    for i, j in ((1, 0), (0, 1), (1, 1)):
        cost = sampson(rays[i, 0], rays[j, 1], matrix)
        take = usable & (cost < best)
        if i:
            take &= temporal_ok[0]
        if j:
            take &= temporal_ok[1]
        best[take] = cost[take]
        chosen[0, take], chosen[1, take] = i, j
    output = np.where(chosen[..., None], points[1], points[0])
    return output, chosen, usable


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(source, labels):
    """Verify identical recordings, calibration and frame grid, excluding outcomes."""
    snapshots = []
    for label in labels:
        p = source / "projects" / label
        cfg = toml.load(p / "Config.toml")
        cfg["project"].pop("project_dir")
        mirror = cfg["pose"].pop("mirror_pose")
        record = read(p / "pose/motionlab_inference.json")
        if (cfg["project"]["multi_person"] or cfg["pose"]["pose_model"] != "Body_with_feet"
                or mirror != (label == labels[1]) or record["mirror_used"] != mirror
                or not record["performed"]):
            raise ValueError("Need recomputed single-person Body_with_feet and flip pair")
        files = {str(f.relative_to(p)): digest(f) for sub in ("videos", "calibration", "source")
                 for f in (p / sub).rglob("*") if f.is_file()}
        offsets = re.findall(r"(-?\d+) frames offset", (source / f"{label}.log").read_text(encoding="utf-8"))
        synced = label.startswith("D")
        if (not synced and len(offsets) != 1) or (synced and (
                offsets or read(p / "source/analysis_time.json")["method"] == "playback")):
            raise ValueError("Unexpected synchronization basis")
        snapshots.append((cfg, files, offsets))
    if snapshots[0] != snapshots[1]:
        raise ValueError("Pair differs in configuration, clock, footage or calibration")
    return snapshots[0]


def load_pair(projects, names):
    """Preserve empty records as empty and require the same labelled frame numbers."""
    sequences = []
    for project in projects:
        layers = []
        for name in names:
            folder = project / "pose-associated" / (name + "_json")
            seq = {int(f.stem.split("_")[-1]): f for f in folder.glob("*.json")}
            if not seq or (sequences and seq.keys() != sequences[0][len(layers)].keys()):
                raise ValueError("Frame IDs differ")
            layers.append(seq)
        sequences.append(layers)
    ids = np.array(sorted(set().union(*sequences[0])))
    arrays = np.full((len(projects), 2, len(ids), len(HALPE_26), 3), np.nan)
    for mode, layers in enumerate(sequences):
        for view, seq in enumerate(layers):
            for index, number in enumerate(ids):
                if (f := seq.get(number)) is None:
                    continue
                people = read(f)["people"]
                if len(people) > 1:
                    raise ValueError("Ambiguous person identity")
                if people and people[0].get("pose_keypoints_2d"):
                    arrays[mode, view, index] = np.asarray(people[0]["pose_keypoints_2d"]).reshape(len(HALPE_26), 3)
    return arrays, sequences[0], ids


def prepare(source, target, labels):
    started = time.perf_counter()
    cfg, files, offsets = inputs(source, labels)
    projects = [source / "projects" / label for label in labels]
    baseline = projects[0]
    calibration, = (baseline / "calibration").glob("*.toml")
    cameras = load_cameras(calibration)
    if len(cameras) != 2:
        raise ValueError("Need two calibrated cameras")
    points, templates, ids = load_pair(projects, cameras)
    start = time.perf_counter()
    out, selected, eligible = select(points, tuple(cameras.values()), ids,
                                     cfg["triangulation"]["likelihood_threshold_triangulation"])
    elapsed = time.perf_counter() - start
    for sub in ("videos", "calibration", "source", "pose", "pose-sync"):
        if (baseline / sub).exists():
            shutil.copytree(baseline / sub, target / sub)
    cfg["project"]["project_dir"] = str(target)
    cfg["pose"]["mirror_pose"] = False
    (target / "Config.toml").write_text(toml.dumps(cfg), encoding="utf-8")
    for camera, sequence in enumerate(templates):
        folder = target / "pose-associated" / next(iter(sequence.values())).parent.name
        folder.mkdir(parents=True)
        for n, number in enumerate(ids):
            if (f := sequence.get(number)) is None:
                continue
            dest = folder / f.name
            if not selected[camera, n].any():
                shutil.copy2(f, dest)
                continue
            data = read(f)
            values = data["people"][0]["pose_keypoints_2d"]
            for joint in np.flatnonzero(selected[camera, n]):
                values[3*joint:3*joint+3] = out[camera, n, joint].tolist()
            save(dest, data)
    stats = dict(labels=labels, offsets=offsets, source=files,
                 eligible=int(eligible.sum()), chosen_views=int(selected.sum()),
                 changed_pairs=int(selected.any(axis=0).sum()), input_pairs=int(eligible.size),
                 algorithm_seconds=elapsed, preparation_seconds=time.perf_counter()-started)
    save(target / "consensus.json", stats)
    return stats


def run(source, workspace):
    source, workspace = source.resolve(), workspace.resolve()
    if workspace == source or source in workspace.parents or workspace.exists():
        raise ValueError("Choose a new workspace outside the source")
    workspace.mkdir(parents=True)
    os.environ.update(POSE2SIM_WORKSPACE=str(workspace), POSE2SIM_GUI_PYTHON=sys.executable,
                      PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
                      MPLCONFIGDIR=str(workspace / "mpl"), QT_QPA_PLATFORM="offscreen")
    os.environ["PATH"] = str(Path(sys.executable).parents[1] / "bin") + os.pathsep + os.environ["PATH"]
    from pose2sim_pipeline_gui import paths
    from pose2sim_pipeline_gui.runner import PipelineRunner
    if paths.WORKSPACE_ROOT.resolve() != workspace:
        raise RuntimeError("Isolation failed")
    for labels in PAIRS:
        label = labels[0][0] + "2"
        folder = workspace / "projects" / label
        print("Preparing", label, flush=True)
        stats = prepare(source, folder, labels)
        runner = PipelineRunner(Path(sys.executable))
        runner.workspace_root = workspace
        started = time.perf_counter()
        with (workspace / f"{label}.log").open("w", encoding="utf-8") as log:
            result = runner.run_steps(folder, STAGES, label.startswith("D"),
                                      lambda line: print(line, file=log, flush=True))
        stats.update(ok=result.ok, error=result.error_summary,
                     reconstruction_seconds=time.perf_counter()-started)
        save(workspace / f"{label}.json", stats)
        print(label, result.ok, result.error_summary, stats["reconstruction_seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    run(args.source, args.workspace)
