"""Streaming summaries of a single continuous run of a measured channel."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class Interval:
    """A dropout ends the run. Keep coverage over the whole requested window."""

    observations: int = 0
    valid: int = 0
    count: int = 0
    start: float = 0.0
    end: float = 0.0
    highest: float = 0.0
    lowest: float = 0.0
    at_high: float = 0.0
    at_low: float = 0.0
    mean: float = 0.0
    last: float | None = None

    def append(self, key, stamp, record):
        """None denotes an artificial break, an empty dict a missed observation."""
        if record is not None:
            self.observations += 1
        value = record.get(key) if record is not None else None
        if value is None or not math.isfinite(value):
            self.count = 0
            self.last = None
            return None
        self.valid += 1
        if self.last is None or not 0 < stamp - self.end <= 0.25:
            self.count = 0
            self.start = self.at_low = self.at_high = stamp
            self.lowest = self.highest = self.mean = value
        elif key.endswith("_yaw_deg"):
            # Continuous degrees only in this display. Leave the recorded heading intact.
            value = self.last + (value - self.last + 180) % 360 - 180
        self.last, self.end = value, stamp
        self.count += 1
        self.mean += (value - self.mean) / self.count
        if value > self.highest:
            self.highest, self.at_high = value, stamp
        if value < self.lowest:
            self.lowest, self.at_low = value, stamp
        return value

    @property
    def amplitude(self):
        return self.highest - self.lowest if self.count >= 2 else None

    def caption(self):
        if self.amplitude is None:
            return "范围 —"
        return f"{self.lowest:.1f}° 至 {self.highest:.1f}°   变化 {self.amplitude:.1f}°"
