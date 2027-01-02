"""One numerical definition for MotionLab's desktop, web and spreadsheet reports."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .lab_metrics import Metric, angular_velocity, mot_catalog
from .mot import MotData, read_mot


@dataclass
class Channel:
    axis: Metric
    degrees: np.ndarray
    speed: np.ndarray
    count: int
    low: int
    high: int
    peak: int | None
    rom: float | None
    wrap: bool

    @property
    def key(self):
        return self.axis.coordinate

    @property
    def side(self):
        if self.axis.joint.startswith("left_"):
            return "左"
        if self.axis.joint.startswith("right_"):
            return "右"
        return ""

    @property
    def opposite(self):
        if self.side and self.key.endswith(("_l", "_r")):
            return self.key[:-1] + ("r" if self.side == "左" else "l")
        return ""


@dataclass
class MotionSummary:
    times: np.ndarray
    channels: dict[str, Channel]
    fit: tuple[float, float] | None
    gaps: tuple[int, ...]

    @property
    def pairs(self):
        return [(c, self.channels[c.opposite]) for c in self.channels.values()
                if c.side == "左" and c.opposite in self.channels]

    @property
    def duration(self):
        return float(self.times[-1] - self.times[0])

    @property
    def coverage(self):
        return sum(c.count for c in self.channels.values()) / (len(self.channels) * len(self.times))


def marker_fit(path: Path, times):
    """A file-level fit belongs to a motion only if identity and timestamps agree."""
    try:
        error_path = path.with_name(path.stem + "_ik_marker_errors.sto")
        if not error_path.is_file():
            if list(path.parent.glob("*.mot")) != [path]:
                return None
            error_path = path.with_name("_ik_marker_errors.sto")
        if not path.is_file() or not error_path.is_file() or error_path.stat().st_mtime_ns < path.stat().st_mtime_ns:
            return None
        times = np.asarray(times, dtype=float)
        if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
            return None
        frame = read_mot(error_path).frame
        actual = frame["time"].to_numpy(float)
        if (len(frame) != len(times) or not np.isfinite(actual).all() or (np.diff(actual) <= 0).any()
                or not np.allclose(actual, times, rtol=0, atol=1e-5)):
            return None
        rms = frame["marker_error_RMS"].to_numpy(float)
        peak = frame["marker_error_max"].to_numpy(float)
        if not np.isfinite([rms, peak]).all() or min(rms.min(), peak.min()) < 0:
            return None
        return float(100 * rms.mean()), float(100 * peak.max())
    except (OSError, KeyError, TypeError, ValueError):
        return None


def rom_difference(left: Channel, right: Channel):
    """Absolute span difference only for independent coordinates on identical support."""
    if (left.opposite != right.key or left.axis.constrained or right.axis.constrained
            or left.rom is None or right.rom is None
            or not np.array_equal(np.isfinite(left.degrees), np.isfinite(right.degrees))):
        return None
    return abs(left.rom - right.rom)


def summarize(mot: MotData) -> MotionSummary:
    if "time" not in mot.frame:
        raise ValueError("运动文件缺少 time 时间列。")
    times = mot.frame["time"].to_numpy(float)
    delta = np.diff(times)
    if not len(times) or not np.isfinite(times).all() or (delta <= 0).any():
        raise ValueError("时间戳必须有限且严格递增。")
    gaps = tuple(map(int, np.flatnonzero(delta > 2 * np.median(delta)) + 1)) if len(delta) else ()
    channels = {}
    for axis in mot_catalog(mot):
        raw = mot.frame[axis.coordinate].to_numpy(float)
        angle = np.where(np.isfinite(raw), raw, np.nan)
        if not mot.in_degrees:
            angle = np.rad2deg(angle)
        finite = angle[np.isfinite(angle)]
        wrap = bool((np.abs(np.diff(finite)) > 180).any())
        speed = angular_velocity(angle, times)
        speed[~np.isfinite(speed)] = np.nan
        peak = int(np.nanargmax(np.abs(speed))) if np.isfinite(speed).any() else None
        rom = None if wrap or len(finite) < 2 else float(np.ptp(finite))
        channels[axis.coordinate] = Channel(axis, angle, speed, len(finite), int(np.nanargmin(angle)),
                                             int(np.nanargmax(angle)), peak, rom, wrap)
    if not channels:
        raise ValueError("未找到可确认的旋转坐标，请核对运动文件和对应模型。")
    return MotionSummary(times, channels, marker_fit(mot.path, times), gaps)
