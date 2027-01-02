"""Read-only clock and motion pairing experiment. Never publish names or pose coordinates.

Run python -B -m scripts.audit_phase_timing --projects projects
or omit --projects for the clock experiment alone. No application settings changed.
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy import signal
from scipy.stats import theilslopes

from pose2sim_pipeline_gui.live_geometry import load_cameras
from pose2sim_pipeline_gui.sync_selection import UncertainMotion, motion_lag

SHIFTS = (-16, -13, -7, -3, -1, 1, 3, 7, 13, 16)


def displaced(series, frames):
    """Inject known displacement *after* extracting a trace. No wraparound."""
    out = np.full(series.shape, np.nan, dtype=float)
    n = len(series) - abs(frames)
    if n > 0:
        out[max(frames, 0) : max(frames, 0) + n] = series[max(-frames, 0) : max(-frames, 0) + n]
    return out


def rays(camera, points):
    uv = cv2.undistortPoints(points.reshape(-1, 1, 2), camera.matrix, camera.distortion)
    return np.column_stack((uv.reshape(-1, 2), np.ones(len(uv)))).reshape(*points.shape[:-1], 3)


def essential(left, right):
    r1, r2 = left.extrinsic[:, :3], right.extrinsic[:, :3]
    rot = r2 @ r1.T
    t = right.extrinsic[:, 3] - rot @ left.extrinsic[:, 3]
    if np.linalg.norm(t) < 1e-9:
        raise ValueError("机位没有有效基线")
    x, y, z = t / np.linalg.norm(t)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]) @ rot


def pair_cost(left, right, a, b):
    """Per-time Sampson residual, median over visible corresponding landmarks."""
    e = essential(left, right)
    ax, by = a @ e.T, b @ e
    numerator = np.sum(ax * b, axis=-1)
    denom = (ax[:, :, 0] / right.matrix[0, 0]) ** 2 + (ax[:, :, 1] / right.matrix[1, 1]) ** 2
    denom += (by[:, :, 0] / left.matrix[0, 0]) ** 2 + (by[:, :, 1] / left.matrix[1, 1]) ** 2
    residual = np.abs(numerator) / np.sqrt(np.where(denom > 1e-20, denom, np.nan))
    residual[np.isfinite(residual).sum(axis=1) < a.shape[1] // 2] = np.nan
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        return np.nanmedian(residual, axis=1)


def overlaps(n, m, lag):
    start, end = max(0, -lag), min(n, m - lag)
    return np.arange(start, end)


def geometry_costs(cam1, cam2, x, y, delays):
    """Compute each unperturbed diagonal once for all truncated shifts.

    Use shoulders, elbows, wrists and hips. Knees and ankles are held out.
    """
    a, b = rays(cam1, x[:, 5:13]), rays(cam2, y[:, 5:13])
    limit = min(len(a), len(b)) // 2
    cost = {d: [] for d in delays}
    for lag in range(1 - limit - max(delays), limit + 1 - min(delays)):
        i = overlaps(len(a), len(b), lag)
        if not len(i):
            continue
        j = i + lag
        residual = pair_cost(cam1, cam2, a[i], b[j])
        valid = np.isfinite(residual)
        for d in delays:
            if not -limit < lag + d <= limit:
                continue
            usable = valid & (j + d >= 0) & (j + d < len(b))
            if usable.sum() >= max(8, min(len(a), len(b)) / 3):
                cost[d].append((float(np.median(residual[usable])), lag + d))
    result = {}
    for d, rows in cost.items():
        if not rows:
            result[d] = None
            continue
        best = min(rows)
        if best[1] in (rows[0][1], rows[-1][1]) or sum(score == best[0] for score, _ in rows) > 1:
            result[d] = None
        else:
            result[d] = best[1]
    return result


def velocity_costs(t1, t2, delays):
    values = {}
    for d in delays:
        try:
            values[d] = motion_lag(t1, displaced(t2, d), min(len(t1), len(t2)) // 2)[0]
        except UncertainMotion:
            values[d] = None
    return values


def knee(cam1, cam2, x, y, side):
    """Unfiltered reconstructed bending magnitudes with physical visibility checks."""
    a, b = rays(cam1, x), rays(cam2, y)
    ix = [11 + side, 13 + side, 15 + side]
    a, b = a[:, ix, :2].reshape(-1, 2), b[:, ix, :2].reshape(-1, 2)
    good = np.isfinite(np.c_[a, b]).all(axis=1)
    v = np.full((len(a), 3), np.nan)
    if good.any():
        h = cv2.triangulatePoints(cam1.extrinsic, cam2.extrinsic, a[good].T, b[good].T)
        with np.errstate(divide="ignore", invalid="ignore"):
            v[good] = (h[:3] / h[3]).T
        for cam, xy in ((cam1, a), (cam2, b)):
            p = v @ cam.extrinsic[:, :3].T + cam.extrinsic[:, 3]
            projected = p[:, :2] / np.where(p[:, 2:] > 0, p[:, 2:], np.nan)
            error = np.linalg.norm((xy - projected) * cam.matrix.diagonal()[:2], axis=1)
            good &= np.isfinite(error) & (error <= 15)
        ray_a, ray_b = v - cam1.center, v - cam2.center
        good &= np.linalg.norm(np.cross(ray_a, ray_b), axis=1) > (
            np.sin(np.deg2rad(2)) * np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1)
        )
        v[~good] = np.nan
    hip, joint, ankle = v.reshape(-1, 3, 3).transpose(1, 0, 2)
    u, w = joint - hip, ankle - joint
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(u, w), axis=1), np.sum(u * w, axis=1)))


def pair_trials(cams, points, traces):
    x, y = points
    delays = (0, *SHIFTS)
    speed = velocity_costs(*traces, delays)
    geo = geometry_costs(*cams, x, y, delays)
    estimates = {
        "motion": speed,
        "epipolar": geo,
        "agree": {
            k: speed[k] if None not in (speed[k], geo[k]) and abs(speed[k] - geo[k]) <= 1 else None
            for k in delays
        },
    }
    # Cache reconstructed trajectories by original relative camera offset.
    curves = {}

    def curve(lag):
        if lag not in curves:
            i = overlaps(len(x), len(y), lag)
            values = np.full((len(x), 2), np.nan)
            for side in (0, 1):
                values[i, side] = knee(*cams, x[i], y[i + lag], side)
            curves[lag] = values
        return curves[lag]

    check = {}
    for method, guesses in estimates.items():
        base = guesses[0]
        original = None
        if base is not None:
            i = overlaps(len(x), len(y), base)
            hold = pair_cost(*cams, rays(cams[0], x[i, 13:17]), rays(cams[1], y[i + base, 13:17]))
            original = {
                "held_frames": int(np.isfinite(hold).sum()),
                "held_median_px": round(float(np.nanmedian(hold)), 3) if np.isfinite(hold).any() else None,
                "angle_points": int(np.isfinite(curve(base)).sum()),
            }
        shots = []
        for delta in SHIFTS:
            lag = guesses[delta]
            row = {"delta": delta, "estimated": lag, "error": None, "peaks": []}
            if lag is not None and base is not None:
                row["error"] = lag - base - delta
                # The known crop is common to both estimates. Do not score
                # disappearance of the true maximum as timing error.
                i = overlaps(len(x), len(y), lag)
                in_crop = (i + base + delta >= 0) & (i + base + delta < len(y))
                i = i[in_crop]
                for side in (0, 1):
                    a, b = curve(base)[i, side], curve(lag - delta)[i, side]
                    matching = np.isfinite(a) & np.isfinite(b)
                    if matching.sum() >= 8:
                        where = i[matching]
                        u, v = a[matching], b[matching]
                        row["peaks"].append(
                            {
                                "side": side,
                                "common": len(where),
                                "mae_deg": round(float(np.mean(abs(u - v))), 4),
                                "peak_delta_deg": round(float(abs(u.max() - v.max())), 4),
                                "peak_time_frames": int(abs(where[np.argmax(u)] - where[np.argmax(v)])),
                            }
                        )
            shots.append(row)
        check[method] = {"base": base, "initial": original, "shots": shots}
    common = []
    for d in SHIFTS:
        if any(guesses[k] is None for guesses in (speed, geo) for k in (0, d)):
            continue
        for side in (0, 1):
            quality = np.ones(len(x), bool)
            stats = {}
            for name, guesses in (("motion", speed), ("epipolar", geo)):
                stats[name] = curve(guesses[0])[:, side], curve(guesses[d] - d)[:, side]
                for trace, offset in zip(stats[name], (guesses[0] + d, guesses[d])):
                    frame = np.arange(len(x)) + offset
                    quality &= np.isfinite(trace) & (frame >= 0) & (frame < len(y))
            if quality.sum() < 8:
                continue
            indices = np.where(quality)[0]
            sample = {"delta": d, "side": side, "n": len(indices)}
            for name, (pre, post) in stats.items():
                u, v = pre[indices], post[indices]
                sample[name] = [
                    float(abs(u.max() - v.max())),
                    int(abs(indices[u.argmax()] - indices[v.argmax()])),
                ]
            common.append(sample)
    check["common"] = common
    return check


def pose_sets(root):
    """Read only complete, contiguous HALPE series. Deduplicate by ordered numerical observations."""
    import pandas as pd
    from Pose2Sim import synchronization as engine

    ids = [n.id for _, _, n in engine.RenderTree(engine.HALPE_26) if n.id is not None]
    groups = {}

    def frame(f):
        return int(re.findall(r"\d+", f.stem)[-1])

    for folder in sorted(root.rglob("pose")):
        sources = sorted(p for p in folder.glob("*_json") if p.is_dir())
        if len(sources) < 2:
            continue
        key, arrays, cameras, specs = [], [], [], []
        project = folder.parent
        cal = list((project / "calibration").glob("*.toml"))
        if not cal:
            raise ValueError("多机位试次缺少相机参数")
        table = load_cameras(max(cal, key=lambda p: p.stat().st_mtime_ns))
        for s in sources:
            camera = table[s.name[:-5]]
            files = sorted(s.glob("*.json"), key=frame)
            if any(frame(f) != i for i, f in enumerate(files)):
                raise ValueError("原始帧号需要连续并从零开始")
            h = sha256()
            for f in files:
                people = json.loads(f.read_bytes())["people"]
                observations = [person["pose_keypoints_2d"] for person in people]
                if any(len(p) != 78 for p in observations):
                    raise ValueError("只比较 HALPE 26")
                h.update(json.dumps(observations, separators=(",", ":")).encode() + b"\n")
            key.append(h.digest())
            cameras.append(camera)
            arrays.append(files)
            media = next(p for p in (project / "videos").iterdir() if p.is_file() and p.stem == s.name[:-5])
            cap = cv2.VideoCapture(str(media))
            try:
                specs.append((int(cap.get(3)), int(cap.get(4)), round(float(cap.get(5)), 4), int(cap.get(7))))
            finally:
                cap.release()
            if specs[-1][3] != len(files) or specs[-1][2] <= 12:
                raise ValueError("工作录像的帧数或采样率不适用")
        geometry = sha256(
            b"".join(v.tobytes() for c in cameras for v in (c.matrix, c.distortion, c.extrinsic))
        ).digest()
        group = groups.setdefault(
            (tuple(key), tuple(specs)), {"inputs": arrays, "rigs": {}, "count": Counter()}
        )
        group["rigs"][geometry] = cameras
        group["count"][geometry] += 1
    for (_, specs), group in groups.items():
        hz = round(specs[0][2])
        b, a = signal.butter(2, 6 / (hz / 2), "low")
        tracks, velocities = [], []
        for files in group["inputs"]:
            xyz = engine.convert_json2pandas(files, likelihood_threshold=0.4, keypoints_ids=ids)
            xy = engine.drop_col(xyz, 3)
            obs = np.full((len(xy), 26, 2), np.nan)
            obs[:, ids] = xy.to_numpy().reshape(len(xy), len(ids), 2)
            tracks.append(obs)
            filtered = xy.apply(engine.interpolate_zeros_nans, axis=0, args=["linear"]).bfill().ffill()
            smooth = pd.DataFrame(signal.filtfilt(b, a, filtered, axis=0))
            speed = abs(engine.vert_speed(smooth)).sum(axis=1)
            velocities.append(signal.filtfilt(b, a, speed))
        rigs = [group["rigs"][k] for k in sorted(group["rigs"], key=lambda k: (-group["count"][k], k))]
        yield tracks, velocities, rigs, specs


def summarize(pairs):
    report = {}
    for method in ("motion", "epipolar", "agree"):
        sample = [p[method] for p in pairs]
        rows = [s for p in sample for s in p["shots"]]
        errors = [abs(s["error"]) for s in rows if s["error"] is not None]
        peaks = [p for r in rows for p in r["peaks"]]
        report[method] = {
            "total": len(rows),
            "baseline_pairs": sum(p["base"] is not None for p in sample),
            "scored": len(errors),
            "exact": errors.count(0),
            "error_gt1": sum(e > 1 for e in errors),
            "worst_frames": max(errors, default=None),
            "joint_peak_pairs": len(peaks),
            "worst_peak_deg": max((p["peak_delta_deg"] for p in peaks), default=None),
            "worst_peak_frames": max((p["peak_time_frames"] for p in peaks), default=None),
        }
    return report


def audit_projects(groups):
    rows, alternate = [], []
    for group, (points, traces, rigs, specs) in enumerate(groups, 1):
        for rig_index, rig in enumerate(rigs):
            for i, j in combinations(range(len(rig)), 2):
                found = pair_trials((rig[i], rig[j]), (points[i], points[j]), (traces[i], traces[j]))
                compatible = all(specs[k][:2] == rig[k].size for k in (i, j))
                found.update(
                    group=group,
                    pair=[i + 1, j + 1],
                    specs=[specs[i], specs[j]],
                    rig=rig_index,
                    size_match=compatible,
                    rate_match=abs(specs[i][2] - specs[j][2]) <= 0.01,
                )
                (alternate if rig_index else rows).append(found)
    return {
        "pairs": rows,
        "sensitivity": alternate,
        "summary": {
            name: summarize(subset)
            for name, subset in (
                ("size_ok", [p for p in rows if p["size_match"]]),
                ("size_conflict", [p for p in rows if not p["size_match"]]),
                ("size_and_rate_ok", [p for p in rows if p["size_match"] and p["rate_match"]]),
            )
        },
    }


def simulated_clock(case, seed, duration=120):
    """Device ticks are synthetic. No device communication or workspace writes."""
    from pose2sim_pipeline_gui.capture_control import Clock
    from pose2sim_pipeline_gui.capture_media import ClockHistory

    origin = 1_000_000_000_000
    rng = np.random.default_rng(seed)
    ppm = (-1 if seed % 2 else 1) * 100

    def device(s):
        drift = ppm * s
        if case == "thermal":
            drift += 400 * np.maximum(0.0, s - duration / 2)
        return origin + 1_000_000_000 + np.rint(np.asarray(s) * 1e9 + drift * 1e3).astype("int64")

    clock = Clock()
    events = []
    for k in range(-16, (duration + 4) * 4):
        t = k / 4
        up, down = 0.0006 + rng.exponential(0.0015, size=2)
        if case == "asymmetric":
            up += 0.012
        if case == "queue" and 20 <= t % 40 < 25:
            down += 0.012
        if case == "step" and t >= duration / 2:
            up += 0.018
        begin = origin + round(t * 1e9)
        end = begin + round((up + down + 0.0002) * 1e9)
        clock.add(begin, int(device(t + up)), int(device(t + up + 0.0002)), end)
        if k % 8 == 0:
            stamp = begin + 100_000_000
            sampled = clock.estimate(stamp)
            if sampled:
                events.append({"host_ns": stamp, "segment": "same", "clock": sampled})
    anchors = np.asarray([(e["host_ns"] - origin, e["clock"]["offset"]) for e in events], float)
    slope, intercept, *_ = theilslopes(anchors[:, 1], anchors[:, 0], method="joint")
    initial = np.median(anchors[:3, 1])
    history = ClockHistory(events)

    def convert(seconds):
        ticks = device(seconds)
        predicted = np.array([history.map(int(v)).get("host_ns", np.nan) for v in ticks])
        return {
            "fixed": (ticks - origin - initial) * 1e-9,
            "current": (predicted - origin) * 1e-9,
            "affine": (ticks - origin - intercept) * 1e-9 / (1 + slope),
        }

    return convert


def projection_angles(x):
    first, second = x[:, 1] - x[:, 0], x[:, 2] - x[:, 1]
    valid = (np.linalg.norm(first, axis=1) > 0) & (np.linalg.norm(second, axis=1) > 0)
    cross = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    result = np.degrees(np.arctan2(np.abs(cross), (first * second).sum(axis=1)))
    return np.where(valid, result, np.nan)


def downsample(points, rate, mapper, epoch=90):
    """Keep even samples, compare recovered angles at withheld odd samples.

    Both nearest and linear estimates require the original adjacent detections
    with no intervening gap, never interpolating across a lost observation.
    """
    source = points[::2]
    seconds = epoch + np.arange(len(points)) / rate
    targets = seconds[1:-1:2]
    mappings = mapper(seconds[::2])
    projections = {}
    for method, time in mappings.items():
        if not np.all(np.diff(time[np.isfinite(time)]) > 0):
            raise ValueError("时间映射倒序")
        good = np.flatnonzero(np.isfinite(time))
        if len(good) < 2:
            return []
        r = np.searchsorted(time[good], targets).clip(1, len(good) - 1)
        i, j = good[r - 1], good[r]
        dt = time[j] - time[i]
        valid = (j - i == 1) & (targets >= time[i]) & (targets <= time[j]) & (dt <= 3 / rate)
        w = ((targets - time[i]) / dt)[:, None, None]
        linear = (1 - w) * source[i] + w * source[j]
        nearest = source[np.where(targets - time[i] <= time[j] - targets, i, j)]
        for kind, obs in (("linear", linear), ("nearest", nearest)):
            projections[method + "_" + kind] = np.where(valid, projection_angles(obs), np.nan)
    held = projection_angles(points[1:-1:2])
    shared = np.isfinite(held)
    for pred in projections.values():
        shared &= np.isfinite(pred)
    result = []
    for name, pred in projections.items():
        row = {
            "method": name,
            "total": len(targets),
            "eligible": int((np.isfinite(held) & np.isfinite(pred)).sum()),
            "n": int(shared.sum()),
            "windows": [],
        }
        if shared.sum() >= 8:
            original = held[shared]
            approx = pred[shared]
            times = targets[shared]
            row.update(
                mae_deg=float(abs(original - approx).mean()),
                peak_deg=float(abs(original.max() - approx.max())),
                when_ms=float(abs(times[original.argmax()] - times[approx.argmax()]) * 1000),
            )
            # A global maximum can move from one repetition to another.
            # Predefined 1 s blocks, not action-specific peak picking. Require
            # at least 80% of the expected held-out observations in each block.
            for window in range(int(seconds[-1] - epoch)):
                chosen = (times >= epoch + window) & (times < epoch + window + 1)
                if chosen.sum() < 0.8 * rate / 2:
                    continue
                a, b, t = original[chosen], approx[chosen], times[chosen]
                row["windows"].append(
                    [float(abs(a.max() - b.max())), float(abs(t[a.argmax()] - t[b.argmax()]) * 1000)]
                )
        result.append(row)
    return result


def clock_trials(groups):
    scenarios = {}
    for case in ("balanced", "queue", "asymmetric", "step", "thermal"):
        errors = {"current": [], "affine": [], "fixed": []}
        peaks = []
        for seed in range(10):
            mapper = simulated_clock(case, seed)
            seconds = np.arange(3600) / 30
            for method, predicted in mapper(seconds).items():
                errors[method].extend(abs(predicted - seconds) * 1000)
            for group, (points, _, _, specs) in enumerate(groups, 1):
                for view, (xy, spec) in enumerate(zip(points, specs), 1):
                    for side in (0, 1):
                        for row in downsample(xy[:, [11 + side, 13 + side, 15 + side]], spec[2], mapper):
                            peaks.append(dict(group=group, view=view, side=side, seed=seed, **row))
        stats = {}
        for method, residual in errors.items():
            finite = np.isfinite(residual)
            ok = np.asarray(residual)[finite]
            stats[method] = {
                "valid": int(finite.sum()),
                "total": len(finite),
                "p50_ms": float(np.median(ok)),
                "p95_ms": float(np.percentile(ok, 95)),
                "over_half_frame": int(sum(ok > 1000 / 120)),
            }
        summary = {}
        for method in sorted({p["method"] for p in peaks}):
            rows = [r for r in peaks if r["method"] == method]
            evals = [r for r in rows if "mae_deg" in r]
            summary[method] = {
                "total": sum(r["total"] for r in rows),
                "eligible": sum(r["eligible"] for r in rows),
                "common": sum(r["n"] for r in evals),
                "series": len(evals),
            }
            if evals:
                for k in ("mae_deg", "peak_deg", "when_ms"):
                    summary[method][k] = np.percentile([r[k] for r in evals], [50, 95]).tolist()
            windows = [pair for r in evals for pair in r["windows"]]
            summary[method]["window_count"] = len(windows)
            if windows:
                summary[method]["window_peak_deg_ms"] = np.percentile(windows, [50, 95], axis=0).tolist()
        scenarios[case] = {"clock": stats, "summary": summary, "peaks": peaks}
    return scenarios


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projects", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.projects and not args.projects.is_dir():
        parser.error("项目根目录不存在")
    groups = list(pose_sets(args.projects)) if args.projects else []
    if args.projects and not groups:
        parser.error("没有可复算的多机原始识别记录")
    result = {"clock": clock_trials(groups)}
    if args.projects:
        result["pairing"] = audit_projects(groups)
    body = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf8") as file:
            file.write(body)
    else:
        print(body)


if __name__ == "__main__":
    main()
