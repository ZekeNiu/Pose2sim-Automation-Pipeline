"""Stress test variant selection on the existing analytic leg and mixed camera rig."""
from __future__ import annotations

import json

import numpy as np

from pose2sim_pipeline_gui.live_geometry import Camera, _angles, triangulate
from scripts.audit_motion_chain import MARKERS, SIZES, leg, observations
from scripts.audit_pose_consensus import select
from scripts.audit_wand_calibration import synthetic

CASES = ("clean", "bad_original", "bad_flip", "shared_spike", "missing", "late", "damped_peak")
MODES = ("original", "flip", "selected")


def make_trial(seed, hz):
    """Correlated detector errors and a fixed one-camera perturbation schedule."""
    lenses, truth, *_ = synthetic(seed, 0)
    rig = {str(i): Camera.from_table(dict(size=SIZES[i], matrix=k, distortions=d,
                                         rotation=t[:3], translation=t[3:]))
           for i, ((k, d), t) in enumerate(zip(lenses, truth))}
    times = np.arange(90) / 30
    world, theta = leg(times, hz)
    uv = np.stack([observations(times, hz, i, lenses, truth)[0] for i in range(2)])
    delayed = observations(times + 1 / 60, hz, 1, lenses, truth)[0]
    rng = np.random.default_rng(seed)
    # Both candidates derive from the same network. This is a sensitivity
    # assumption, not an estimate of RTMPose's covariance or flip improvement.
    noise = rng.normal(0., 1.5, size=(2,) + uv.shape)
    noise[1] = .8 * noise[0] + .6 * noise[1]
    for case in CASES:
        sample = np.ones(noise.shape[:-1] + (3,))
        sample[..., :2] = uv[None] + noise
        if case in ("bad_original", "bad_flip", "shared_spike"):
            for mode in {"bad_original": [0], "bad_flip": [1], "shared_spike": [0, 1]}[case]:
                sample[mode, 1, 5::11, 2, 0] += 60
        if case == "missing":
            sample[:, 1, 38:44, 2] = np.nan
        if case == "late":
            sample[:, 1, ..., :2] += delayed - uv[1]
        if case == "damped_peak":
            # Deliberately biased alternative at real flexion maxima.
            peaks = np.flatnonzero((theta[1:-1] > theta[:-2]) & (theta[1:-1] >= theta[2:])) + 1
            sample[1, :, peaks, 2, :2] = (
                sample[1, :, peaks-1, 2, :2] + sample[1, :, peaks+1, 2, :2]
            ) / 2
        decision, _, _ = select(sample, tuple(rig.values()), np.arange(len(times)))
        yield case, evaluate(rig, (*sample, decision), world, theta)


def evaluate(rig, candidates, world, theta):
    rows = np.full((3, len(theta), 3), np.nan)
    for mode, obs in enumerate(candidates):
        for index in range(len(theta)):
            inputs = {str(i): {k: p[:2] for k, p in zip(MARKERS, view[index])
                               if np.isfinite(p).all() and p[2] > .3}
                      for i, view in enumerate(obs)}
            xyz, _ = triangulate(rig, inputs, 15.)
            angle = dict(_angles(xyz)).get("left_knee_deg")
            if angle is not None:
                ankle = np.asarray(xyz["LAnkle"])
                rows[mode, index] = (angle, abs(angle - theta[index]),
                                     1000 * np.linalg.norm(ankle - world[index, 2, [1, 2, 0]]))
    return rows, theta


def summary(trials):
    rows = np.stack([t[0] for t in trials])  # replicate, mode, frame, metric
    theta = np.stack([t[1] for t in trials])
    common = np.isfinite(rows[..., 0]).all(axis=1)
    maxima = np.zeros_like(common)
    maxima[:, 1:-1] = (theta[:, 1:-1] > theta[:, :-2]) & (theta[:, 1:-1] >= theta[:, 2:])
    maxima &= common
    results = {}
    for m, name in enumerate(MODES):
        angle, error, ankle = np.moveaxis(rows[:, m], -1, 0)
        peak = np.nanmax(np.where(common, angle, np.nan), axis=1)
        reference = np.nanmax(np.where(common, theta, np.nan), axis=1)
        results[name] = dict(
            input=int(common.size), valid=int(np.isfinite(angle).sum()), common=int(common.sum()),
            common_mae_deg=float(error[common].mean()),
            common_p95_deg=float(np.percentile(error[common], 95)),
            common_max_deg=float(error[common].max()),
            common_peak_mae_deg=float(np.mean(np.abs(peak-reference))),
            local_maxima=int(maxima.sum()),
            at_true_maxima_mae_deg=float(error[maxima].mean()) if maxima.any() else None,
            at_true_maxima_bias_deg=float((angle-theta)[maxima].mean()) if maxima.any() else None,
            common_ankle_mean_mm=float(ankle[common].mean()),
            spikes_over_100mm_all_valid=int((ankle > 100).sum()),
        )
    return results


def run(seeds=range(200, 208)):
    result = {}
    for hz in (.6, 1.8):
        values = {c: [] for c in CASES}
        for seed in seeds:
            for case, row in make_trial(seed, hz):
                values[case].append(row)
        result[str(hz)] = {c: summary(trials) for c, trials in values.items()}
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, allow_nan=False))
