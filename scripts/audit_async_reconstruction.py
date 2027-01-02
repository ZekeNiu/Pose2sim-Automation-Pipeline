"""Compare time-aware 3D methods on existing simulations and held-out detections.

Run with python -B -m scripts.audit_async_reconstruction. Optionally provide
single-person trial folders. Read only, no saved or substituted measurements.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from pose2sim_pipeline_gui.live_geometry import ANGLE_SEGMENTS, HALPE_26, load_cameras
from scripts.async_geometry import Observations, reconstruct, static
from scripts.audit_motion_chain import calibrate, observations, synthetic


def angles(xyz, names):
    result = []
    for markers in ANGLE_SEGMENTS.values():
        if not set(markers).issubset(names):
            continue
        a, b, c, d = (xyz[:, names.index(k)] for k in markers)
        u, v = b - a, d - c
        divisor = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        cos = (u*v).sum(axis=1) / np.where(divisor > 1e-10, divisor, np.nan)
        result.append(np.rad2deg(np.arccos(np.clip(cos, -1., 1.))))
    return np.column_stack(result)


def metrics(errors):
    return dict(n=len(errors), mae=float(np.mean(errors)) if len(errors) else None,
                p95=float(np.percentile(errors, 95)) if len(errors) else None)


def local_peaks(truth, estimated, common, times):
    """Fixed, disjoint half seconds. Keep missing windows in the count."""
    count, magnitudes, timing = 0, [], []
    for k in np.unique(np.floor(times * 2)):
        choose = np.floor(times * 2) == k
        if choose.sum() < 3:
            continue
        for joint in range(truth.shape[1]):
            count += 1
            valid = choose & common[:, joint]
            if valid.sum() < max(3, .75 * choose.sum()):
                continue
            source, result = truth[valid, joint], estimated[valid, joint]
            t = times[valid]
            magnitudes.append(abs(source.max() - result.max()))
            timing.append(1000*abs(t[source.argmax()] - t[result.argmax()]))
    return count, magnitudes, timing


def evaluate(cases):
    """All-method intersection and pair-specific support are reported separately."""
    keys = tuple(cases[0][1])
    result = {}
    for key in keys:
        shared, before, after, peaks, costs = [], [], [], [], []
        total = returned = better = paired_cases = windows = 0
        local, timing, baseline_updates, fallback = [], [], [], []
        for truth, predictions, runtime, times in cases:
            usable = np.isfinite(truth)
            all_valid = usable & np.logical_and.reduce([np.isfinite(v) for v in predictions.values()])
            target, base = predictions[key], predictions["nearest"]
            total += int(usable.sum())
            returned += int((usable & np.isfinite(target)).sum())
            shared.extend(abs(target[all_valid]-truth[all_valid]))
            paired = usable & np.isfinite(base) & np.isfinite(target)
            # Compare the cost of keeping exactly the nearest-frame support.
            # Missing estimates fall back only in this separate summary.
            support = usable & np.isfinite(base)
            mixed = np.where(paired, target, base)
            baseline_updates.extend(abs(base[support]-truth[support]))
            fallback.extend(abs(mixed[support]-truth[support]))
            n, mags, delays = local_peaks(truth, target, all_valid, times)
            windows += n
            local.extend(mags)
            timing.extend(delays)
            if paired.any():
                x, y = abs(base[paired]-truth[paired]), abs(target[paired]-truth[paired])
                before.extend(x)
                after.extend(y)
                better += int(y.mean() < x.mean())
                paired_cases += 1
            for k, valid in enumerate(all_valid.T):
                if valid.sum() >= 3:
                    peaks.append(abs(target[valid, k].max()-truth[valid, k].max()))
            costs.append(runtime[key]*1000 / len(truth))
        result[key] = dict(eligible=total, available=returned, common=metrics(shared),
                           windows=windows, peak_window=metrics(local), peak_time_ms=metrics(timing),
                           unchanged_support=metrics(baseline_updates), fallback=metrics(fallback),
                           peak=metrics(peaks), nearest_paired=metrics(before), paired=metrics(after),
                           lower_than_nearest=better, paired_cases=paired_cases,
                           milliseconds_per_instant=float(np.median(costs)))
    return result


def simulations(seeds):
    """Same rig and independent time origins across methods. No trial tuning."""
    results = {}
    failed = []
    for seed in seeds:
        lenses, truth, *_ = synthetic(seed, 0)
        cams = calibrate(lenses, truth, seed, 0.).get("all")
        if not cams:
            failed.append(seed)
            continue
        for condition in ("slow", "fast", "turn", "isolated", "occlusion", "clock_bias", "low_rate"):
            rng = np.random.default_rng(seed)
            rates = (24, 30) if condition == "low_rate" else (30, 60)
            hz = .6 if condition == "slow" else 1.8
            obs = []
            for i, fps in enumerate(rates):
                t = np.arange(3 * fps) / fps + rng.uniform(0., 1./fps)
                # A large but smooth speed change, unlike the periodic control.
                motion = t if condition != "turn" else t + .078 * np.tanh((t-1.5)/.034)
                uv, theta = observations(motion, hz, i, lenses, truth)
                if not i:
                    expected = theta[:, None]
                uv += rng.normal(0, 1.5, uv.shape)
                ticks = t + rng.uniform(-.00075, .00075, len(t))
                if i and condition == "clock_bias":
                    ticks += .008
                if i and condition == "isolated":
                    positions = rng.choice(len(t), len(t)//10, replace=False)
                    uv[positions, 2] += rng.normal(0., 45., (len(positions), 2))
                if i and condition == "occlusion":
                    uv[(t > .85) & (t < 1.1), 2] = np.nan
                    uv[::17, 1] = np.nan
                obs.append(Observations(cams[str(i)], ticks, uv, 1./fps))
            xyz, runtime = reconstruct(*obs, np.arange(len(expected)))
            preds = {k: angles(v, ("LHip", "LKnee", "LAnkle")) for k, v in xyz.items()}
            results.setdefault(condition, []).append((expected, preds, runtime, obs[0].t))
    return dict(failed=failed, cases={k: evaluate(rows) for k, rows in results.items()})


def _read_track(folder):
    rows = {}
    for path in folder.glob("*.json"):
        id_ = int(path.stem.rsplit("_", 1)[-1])
        if id_ in rows:
            raise ValueError("Repeated frame number")
        people = json.loads(path.read_bytes())["people"]
        if len(people) > 1:
            raise ValueError("Requires a single associated person")
        raw = people[0].get("pose_keypoints_2d", []) if people else []
        if raw:
            pose = np.array(raw, float).reshape(len(HALPE_26), 3)[5:17]
            rows[id_] = np.where((pose[:, 2:] >= .4) & np.isfinite(pose[:, 2:]), pose[:, :2], np.nan)
    return rows


def replay(trial, factor=2):
    """Drop a complete sampling phase *before* interpolation, in both directions.

    Time is the nominal associated frame grid. Never use exposure claims for
    that grid, and never impute a missing or out-of-frame landmark.
    """
    files = list((trial/"calibration").glob("*.toml"))
    if len(files) != 1 or factor not in (2, 3):
        raise ValueError("Requires one calibration and a decimation factor of two or three")
    usable, mismatched = [], []
    for name, cam in load_cameras(files[0]).items():
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("Invalid camera name")
        movie = cv2.VideoCapture(str(trial/"videos"/(name+".mp4")))
        try:
            size = tuple(int(movie.get(k)) for k in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
            rate = movie.get(cv2.CAP_PROP_FPS)
        finally:
            movie.release()
        if size != cam.size:
            mismatched.append(name)
            continue
        rows = _read_track(trial/"pose-associated"/(name+"_json"))
        if rows and rate > 0:
            usable.append((cam, rows, rate))
    if len(usable) != 2 or abs(usable[0][2] - usable[1][2]) > .01:
        raise ValueError("Requires two matched views at the same working frame rate")
    start, end = max(min(row) for _, row, _ in usable), min(max(row) for _, row, _ in usable)
    if end - start < 12:
        raise ValueError("Insufficient common samples")
    ids = np.arange(start, end+1)
    fps = usable[0][2]
    full = [Observations(cam, ids / fps, np.array([row.get(i, np.full((12, 2), np.nan)) for i in ids]), 1/fps)
            for cam, row, _ in usable]
    reference = angles(static(*full, *(t.rectify() for t in full)), HALPE_26[5:17])
    cases = []
    for first, other in (full, full[::-1]):
        for phase in range(factor):
            keep = (ids % factor == phase)
            second = Observations(other.camera, other.t[keep], other.uv[keep], factor/fps)
            targets = np.flatnonzero(~keep)
            xyz, runtime = reconstruct(first, second, targets)
            candidates = {k: angles(v, HALPE_26[5:17]) for k, v in xyz.items()}
            cases.append((reference[targets], candidates, runtime, first.t[targets]))
    return dict(mismatched=mismatched, factor=factor, fps=fps, samples=len(ids), methods=evaluate(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, nargs="*")
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args()
    report = {} if args.replay_only else {"simulated": simulations(range(640, 652))}
    for i, folder in enumerate(args.trial, 1):
        report[f"trial_{i}"] = [replay(folder, factor) for factor in (2, 3)]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
