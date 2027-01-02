"""Paired simulation of exposure timing, calibration and 3D joint angle.

Run python -B -m scripts.audit_motion_chain. No videos, devices or projects are
accessed. The sub-frame branch is a research comparison only.
"""
from __future__ import annotations

import json

import numpy as np

from pose2sim_pipeline_gui.analysis_time import time_grid
from pose2sim_pipeline_gui.live_geometry import Camera, _angles, triangulate
from pose2sim_pipeline_gui.realtime_alignment import Track
from pose2sim_pipeline_gui.realtime_calibration_fit import fit_board
from scripts.audit_joint_calibration import project_points
from scripts.audit_scene_constraints import boards
from scripts.audit_wand_calibration import synthetic

MARKERS = ("LHip", "LKnee", "LAnkle")
SIZES = ((1080, 1920), (1280, 720))


def leg(times, hz):
    """Two rigid links. Angle truth is set analytically before projection."""
    phase = 2 * np.pi * times * hz
    theta = 55. + 43. * np.sin(phase)
    tilt = .42 * np.sin(phase + .7)
    hip = np.column_stack((.13 * np.sin(.7 * phase), .06 * np.cos(phase), 1.15 + .06 * np.sin(phase)))
    def link(angle):
        return np.column_stack((.8 * np.sin(angle), .6 * np.sin(angle), -np.cos(angle)))
    knee = hip + .42 * link(tilt)
    ankle = knee + .41 * link(tilt - np.deg2rad(theta))
    return np.stack((hip, knee, ankle), axis=1), theta


def calibrate(lenses, truth, seed, bias):
    intrinsics = {}
    for i, (matrix, distortion) in enumerate(lenses):
        k = matrix.copy()
        k[0, 0] *= 1 + bias * (-1)**i
        k[1, 1] *= 1 + bias * (-1)**i
        intrinsics[str(i)] = Camera(SIZES[i], k, distortion, np.eye(3, 4), np.zeros(3))
    captures = boards(lenses, truth, seed, 1., pitch=.058)
    clear = []
    for capture in captures:
        try:
            fit_board(intrinsics, [capture])
            clear.append(capture)
        except ValueError:
            pass
    result = {}
    for name, rows in (("clear", clear), ("all", captures)):
        if rows:
            try:
                result[name] = fit_board(intrinsics, rows)[0]
            except ValueError:
                pass
    return result


def observations(times, hz, i, lenses, truth):
    world, theta = leg(times, hz)
    uv = project_points(lenses, truth, world.reshape(-1, 3))[i].reshape(-1, 3, 2)
    assert np.all((uv >= 0) & (uv < SIZES[i]))
    return uv, theta


def between(times, pixels, target, *, robust=False):
    """Only in a continuous interval. No extrapolation or hold-last sample."""
    right = np.searchsorted(times, target)
    if right < len(times) and times[right] == target:
        return pixels[right]
    width = 3 if robust else 1
    if right < width or right + width > len(times):
        return None
    steps = np.diff(times[right-width:right+width])
    if min(steps) <= 0 or max(steps) > 1.5 / 60:
        return None
    candidates = []
    for j in range(width):
        a, b = right - j - 1, right + j
        alpha = (target - times[a]) / (times[b] - times[a])
        candidates.append((1-alpha) * pixels[a] + alpha * pixels[b])
    if not robust:
        return candidates[0]
    # Three disjoint pairs. Choose a complete xy prediction per landmark,
    # minimizing its total distance to the other two, without looking at truth.
    candidates = np.asarray(candidates)
    distances = np.linalg.norm(candidates[:, None] - candidates[None, :], axis=-1)
    choice = distances.sum(axis=1).argmin(axis=0)
    return candidates[choice, np.arange(len(choice))]


def trial(seed, hz, rigs, lenses, truth):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 1/60)
    times = [np.arange(90)/30, np.arange(180)/60 + 2/30 + phase]
    frames, angles = zip(*(observations(t, hz, i, lenses, truth) for i, t in enumerate(times)))
    noisy = [p + rng.normal(0, 1.5, p.shape) for p in frames]
    # A single incorrect ankle in a short burst can contaminate a neighbouring
    # pair. Use the same corrupt observations for both matching methods.
    corrupt = list(noisy)
    corrupt[1] = noisy[1].copy()
    corrupt[1][::11, 2, 0] += 60
    tracks = []
    clocks = []
    for i, t in enumerate(times):
        stamps = t + rng.uniform(-.00075, .00075)
        clocks.append(stamps)
        clock = [dict(host_ns=10**12 + round(v*1e9), uncertainty_ns=750_000, segment="a") for v in stamps]
        tracks.append(Track(str(i), ((t-t[0])*1e3).tolist(), clock, dict(timeSource="sensor_realtime")))
    grid, _ = time_grid(tracks)
    output = {}
    for a, b in zip(*grid["indices"]):
        if a < 0 or b < 0 or a*2 >= len(times[1]):
            continue
        right = np.searchsorted(clocks[1], clocks[0][a])
        neighbour_only = (0 < right < len(clocks[1]) and b % 11 != 0
                          and (right % 11 == 0 or (right-1) % 11 == 0))
        for mode, rig, inputs, method in (
            ("ignore_time", "all", noisy, "index"),
            ("nearest_clear", "clear", noisy, "nearest"),
            ("nearest", "all", noisy, "nearest"),
            ("subframe", "all", noisy, "subframe"),
            ("robust", "all", noisy, "robust"),
            ("bad_nearest", "all", corrupt, "nearest"),
            ("bad_subframe", "all", corrupt, "subframe"),
            ("bad_robust", "all", corrupt, "robust"),
            ("wrong_focal", "biased", noisy, "nearest"),
            ("no_pose_noise", "all", frames, "nearest"),
            ("no_pose_noise_subframe", "all", frames, "subframe"),
        ):
            if rig not in rigs:
                continue
            if method in ("subframe", "robust"):
                second = between(clocks[1], inputs[1], clocks[0][a], robust=method == "robust")
            else:
                second = inputs[1][a*2 if method == "index" else b]
            if second is None:
                continue
            points = {str(i): dict(zip(MARKERS, pixels))
                      for i, pixels in enumerate((inputs[0][a], second))}
            xyz, _ = triangulate(rigs[rig], points, 15.)
            angle = dict(_angles(xyz)).get("left_knee_deg")
            if angle is not None:
                output.setdefault(mode, {})[a] = abs(angle - angles[0][a])
                if neighbour_only and mode == "bad_subframe":
                    output.setdefault("neighbour_only", {})[a] = output[mode][a]
                if neighbour_only and mode == "bad_robust":
                    output.setdefault("neighbour_robust", {})[a] = output[mode][a]
    return output


def stats(values):
    return [round(float(np.mean(values)), 4), round(float(np.percentile(values, 95)), 4)]


def run():
    trials = {hz: [] for hz in (.6, 1.8)}
    for seed in range(200, 220):
        lenses, truth, *_ = synthetic(seed, 0)
        rigs = calibrate(lenses, truth, seed, 0.)
        shifted = calibrate(lenses, truth, seed, .01)
        if "all" in shifted:
            rigs["biased"] = shifted["all"]
        for hz, rows in trials.items():
            rows.append(trial(seed, hz, rigs, lenses, truth))
    report = {}
    for hz, rows in trials.items():
        summary = {}
        for method in sorted(set().union(*(r.keys() for r in rows))):
            baseline = ("bad_nearest" if method.startswith("bad_") else
                        "no_pose_noise" if method.startswith("no_pose_noise") else "nearest")
            errors, reference, wins = [], [], []
            for r in rows:
                common = r.get(method, {}).keys() & r.get(baseline, {}).keys()
                if not common:
                    continue
                a = [r[method][k] for k in common]
                b = [r[baseline][k] for k in common]
                errors.extend(a)
                reference.extend(b)
                wins.append(np.mean(a) < np.mean(b))
            summary[method] = dict(reference=baseline, trials=len(wins), lower_mae=int(sum(wins)),
                                   available=sum(len(r.get(method, {})) for r in rows), paired=len(errors),
                                   mae_p95=stats(errors) if errors else None,
                                   reference_mae_p95=stats(reference) if errors else None)
        for group in ("", "bad_"):
            methods = tuple(group + name for name in ("nearest", "subframe", "robust"))
            matched = {name: [] for name in methods}
            for r in rows:
                common = set.intersection(*(set(r.get(k, {})) for k in methods))
                for name in methods:
                    matched[name].extend(r[name][i] for i in common)
            summary[group + "matched"] = {
                name: dict(n=len(v), mae_p95=stats(v) if v else None) for name, v in matched.items()
            }
        report[hz] = summary
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
