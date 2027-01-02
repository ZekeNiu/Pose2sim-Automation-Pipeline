"""Read-only paired outcome audit. Run after audit_pose_consensus.py."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose2sim_pipeline_gui.mot import read_mot
from scripts.audit_pose_consensus import HALPE_26, PAIRS, inputs, load_cameras, load_pair, read, select

LIMBS = ("Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle")
JOINTS = [s + k for s in "LR" for k in LIMBS]
ANGLES = [k + s for k in ("elbow_flex_", "hip_flexion_", "knee_angle_") for s in "lr"]


def describe(x):
    x = np.asarray(x, float)
    if not x.size:
        return dict(count=0)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite summary value")
    return dict(count=int(x.size), mean=float(np.mean(x)), p95=float(np.percentile(x, 95)),
                maximum=float(np.max(x)))


def outcomes(project):
    mot, = (project / "kinematics").glob("*.mot")
    frame = read_mot(mot).frame
    fit = read_mot(project / "kinematics/_ik_marker_errors.sto").frame
    times = frame.time.to_numpy()
    if (len(frame) != len(fit) or not np.all(np.diff(times) > 0)
            or not np.allclose(fit.time, times, atol=1e-5, rtol=0)):
        raise ValueError("Motion/IK timestamp mismatch")
    quality = read(project / "kinematics/motionlab_quality.json")
    raw, = quality["segments"]
    spans = {k: 100 * v["relative_span"] for k, v in quality["segments"][raw].items()}
    trc = project / "pose-3d" / raw
    header = trc.read_text(encoding="utf-8").splitlines()
    rate = float(header[2].split()[0])
    if header[2].split()[4] != "m":
        raise ValueError("Unexpected TRC length units")
    names = header[3].split()[2:]
    data = np.loadtxt(trc, skiprows=5, delimiter="\t")
    ids = np.rint(times * rate).astype(int)
    at = np.searchsorted(data[:, 0], ids)
    if (not np.array_equal(data[at, 0], ids)
            or not np.allclose(data[at, 1], times, atol=1e-5, rtol=0)):
        raise ValueError("Motion/TRC timestamp mismatch")
    coords = data[at, 2:].reshape(len(ids), len(names), 3)[:, [names.index(k) for k in JOINTS]]
    return dict(ids=ids, times=times, positions=coords, spans=spans, review=quality["review"]["layer"],
                rms=fit.marker_error_RMS.to_numpy() * 1000, worst=fit.marker_error_max.to_numpy() * 1000,
                angles={key: frame[key].to_numpy() for key in ANGLES})


def compare(source, workspace, pair):
    label = pair[0][0] + "2"
    labels = (*pair, label)
    projects = [source / "projects" / name for name in pair] + [workspace / "projects" / label]
    cfg, files, offsets = inputs(source, pair)
    job = read(workspace / (label + ".json"))
    if not job["ok"] or job["source"] != files or job["offsets"] != offsets:
        raise ValueError("Incompatible run")
    calibration, = (projects[0] / "calibration").glob("*.toml")
    cameras = load_cameras(calibration)
    observed, _, ids = load_pair(projects, cameras)
    threshold = cfg["triangulation"]["likelihood_threshold_triangulation"]
    expected, _, _ = select(observed[:2], tuple(cameras.values()), ids, threshold)
    if not np.array_equal(observed[2], expected, equal_nan=True):
        raise ValueError("Stored observations do not match selection")
    results = [outcomes(p) for p in projects]
    frame_ids = results[0]["ids"]
    if not all(np.array_equal(r["times"], results[0]["times"]) for r in results[1:]):
        raise ValueError("IK grids differ, do not pool these runs")
    rows = np.searchsorted(ids, frame_ids)
    if not np.array_equal(ids[rows], frame_ids):
        raise ValueError("Missing associated frame")
    visible = np.isfinite(observed).all(axis=-1) & (observed[..., 2] > threshold)
    available = visible[:, :, rows]
    person = available.any(axis=-1).all(axis=1)
    common = person.all(axis=0)
    supported = available.all(axis=(0, 1))[:, [HALPE_26.index(k) for k in JOINTS]]
    contiguous = np.diff(frame_ids) == 1
    template = (contiguous[:-1] & contiguous[1:])[:, None]
    middle = template & supported[:-2] & supported[1:-1] & supported[2:]
    trc_finite = np.isfinite([r["positions"] for r in results]).all(axis=(0, 3))
    middle &= trc_finite[:-2] & trc_finite[1:-1] & trc_finite[2:]
    summary = {}
    for mode, (name, result) in enumerate(zip(labels, results)):
        folder = workspace if mode == 2 else source
        log = (folder / (name + ".log")).read_text(encoding="utf-8")
        px, = re.findall(r"Mean reprojection error for all points on frames .*? is ([\d.]+) px", log)
        reports = folder / "outputs" / name / "reports"
        if not all(any(f.stat().st_size for f in reports.glob(ext)) for ext in ("*.html", "*.xlsx")):
            raise ValueError("Report missing")
        p = result["positions"]
        mm = 1000 * np.linalg.norm(p[1:-1] - (p[2:] + p[:-2]) / 2, axis=-1)[middle]
        angles = {}
        for key, x in result["angles"].items():
            baseline = results[0]["angles"][key]
            angles[key] = dict(mean=float(x.mean()), peak=float(x.max()), minimum=float(x.min()),
                               peak_time_s=float(result["times"][x.argmax()]),
                               abs_change_deg=describe(abs(x - baseline)))
        summary[name] = dict(
            ik_frames=len(frame_ids), associated_frames=int(person[mode].sum()),
            rms_mm=describe(result["rms"]), worst_marker_mm=describe(result["worst"]),
            rms_both_people_mm=describe(result["rms"][common]),
            rms_no_common_match_mm=describe(result["rms"][~common]),
            span_pct=result["spans"], median_span_pct=float(np.median(list(result["spans"].values()))),
            mean_reprojection_px=float(px), review_source=result["review"],
            neighbour_deviation_mm=describe(mm), over_100mm=int((mm > 100).sum()), angles=angles,
        )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("workspace", type=Path)
    args = parser.parse_args()
    print(json.dumps({k: v for pair in PAIRS for k, v in compare(args.source, args.workspace, pair).items()},
                     indent=2, allow_nan=False))
