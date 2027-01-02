"""In-memory capture of distinct, stationary calibration targets."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .realtime_calibration_core import difference
from .realtime_calibration_fit import Detection, Target, detect
from .realtime_calibration_preview import camera_name

MAX_VIEWS = 24


def sharp_corners(image, detection):
    """Reject flat and smeared edges in a small neighbourhood of the actual corners."""
    h, w = image.shape[:2]
    values = []
    for x, y in np.rint(detection.uv).astype(int):
        if not (3 <= x < w - 3 and 3 <= y < h - 3):
            continue
        patch = image[y - 3 : y + 4, x - 3 : x + 4]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(float)
        values.append(max(np.abs(np.diff(gray, axis=axis)).max() for axis in (0, 1)))
    return bool(values and np.median(values) >= 20)


def read_boards(images, target, *, auto=False):
    views, failures = {}, []
    for key, frame in images.items():
        try:
            result = detect(frame, target)
            if auto and not sharp_corners(frame, result):
                raise ValueError("角点模糊或对比度低，请靠近或调整对焦")
            views[key] = result
        except (ValueError, cv2.error) as exc:
            failures.append(f"{camera_name(key)}（{key}）　{exc}")
    return views, failures


def _displacement(first, second, size):
    """Compare common IDs only. Partial ChArUco detections can change order and extent."""
    if first.tag != second.tag:
        return np.inf
    if np.array_equal(first.xyz, second.xyz):
        delta = first.uv - second.uv
    else:
        by_id = {tuple(pt): u for pt, u in zip(first.xyz, first.uv)}
        delta = [by_id[tuple(p)] - u for p, u in zip(second.xyz, second.uv) if tuple(p) in by_id]
        if len(delta) < 6:
            return np.inf
    return float(np.percentile(np.linalg.norm(delta, axis=1), 90) / max(size))


def coverage_hint(samples, profiles):
    """Suggest a missing region, without calling coverage a validation of accuracy."""
    regions = (("左上", 0, 0), ("右上", 1, 0), ("左下", 0, 1), ("右下", 1, 1))
    for key in sorted(profiles, key=lambda k: len(samples.get(k, []))):
        views = samples.get(key)
        if not views:
            return f"{camera_name(key)}　请将标定板移入画面"
        centers = np.array([v.uv.mean(axis=0) for v in views]) / profiles[key]["size"]
        for name, x, y in regions:
            if not np.any(np.max(np.abs(centers - [x, y]), axis=1) < 0.45):
                return f"{camera_name(key)}　请移向画面{name}方"
    return "请改变板面距离，分别向左右、上下倾斜"


@dataclass
class BoardSeries:
    """Lens views and common placements have separate lifecycles and physical targets."""

    target: Target | None = None
    profiles: dict = field(default_factory=dict)
    records: list[dict[str, Detection]] = field(default_factory=list)
    times: list[dict] = field(default_factory=list)

    def check(self, target, observed):
        if self.target is None:
            return
        if self.target != target:
            raise ValueError("板型或边长已变，请恢复设置或清空本组板位")
        if self.profiles.keys() != observed.keys():
            raise ValueError("机位组合已变，请清空本组板位后重采")
        for key, old in self.profiles.items():
            reason = difference(old, observed[key])
            if reason:
                raise ValueError(f"{key}　{reason}")

    def by_camera(self):
        return {name: [row[name] for row in self.records if name in row] for name in self.profiles}

    def remove(self, index):
        self.records.pop(index)
        self.times.pop(index)
        if not self.records:
            self.target = None
            self.profiles = {}

    def append(self, target, profiles, views, times=None):
        self.check(target, profiles)
        self.target = target
        self.profiles = profiles
        self.records.append(views)
        self.times.append({k: times[k] for k in views} if times else {})

    def renew_lenses(self, observed):
        """Explicitly discard only changed cameras' intrinsic samples."""
        if not self.records or self.profiles.keys() != observed.keys():
            raise ValueError("机位组合已变，请清空本组板位后重采")
        changed = [k for k, old in self.profiles.items() if difference(old, observed[k])]
        for i in reversed(range(len(self.records))):
            for key in changed:
                self.records[i].pop(key, None)
                self.times[i].pop(key, None)
            if not self.records[i]:
                self.remove(i)
        if self.records:
            self.profiles = observed
        return changed


class StableBoard:
    """Static evidence uses arrival times and new frame IDs, never an exposure-time claim."""

    def __init__(self):
        self.first = {}
        self.last = {}

    def accept(self, views, times, profiles, series, *, common):
        # Each camera has a running still interval. Compare to the first detection
        # to reject a slow drift that could pass a frame-to-frame motion test.
        stable = {}
        for k, info in profiles.items():
            t = times[k]
            if k not in views or not np.isfinite(t):
                self.first.pop(k, None)
                continue
            if k in self.last and t <= self.last[k]:
                self.first.pop(k, None)
                continue
            size = info["size"]
            if (k not in self.first or t - self.last[k] > 1.5
                    or _displacement(self.first[k][1], views[k], size) > 0.0025):
                self.first[k] = t, views[k]
            self.last[k] = t
            if t - self.first[k][0] >= 0.4:
                stable[k] = views[k]
        if common:
            if stable.keys() != profiles.keys() or min(times.values()) - max(t for t, _ in self.first.values()) < 0.4:
                return {}, "请让各路同时看清同一块板并停稳"
            if len({v.tag for v in stable.values()}) != 1:
                return {}, "请让各路看到相同编号的标记"
            duplicate = any(
                all(_displacement(old[k], v, profiles[k]["size"]) < 0.015 for k, v in stable.items())
                for old in series.records
            )
            return ({}, "板位重复，请变换位置或倾角") if duplicate else (stable, "")
        if not stable:
            return {}, "请将板面停稳"
        saved = series.by_camera()
        accepted = {
            k: v for k, v in stable.items()
            if len(saved.get(k, [])) < MAX_VIEWS
            and not any(_displacement(old, v, profiles[k]["size"]) < 0.015 for old in saved.get(k, []))
        }
        return accepted, "" if accepted else "板位重复，请变换位置或倾角"
