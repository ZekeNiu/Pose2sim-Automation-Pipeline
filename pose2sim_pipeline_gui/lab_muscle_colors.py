"""Map scaled model muscle–tendon lengths to the registered muscle surfaces."""
from __future__ import annotations

import numpy as np

from .lab_anatomy import TRACK_GROUPS, available, group_units


SHORT = "#DA1C0E"
LONG = "#1253CD"
LIGHT_SHORT = "#FF7756"
LIGHT_LONG = "#78B9FC"
NATURAL = "#B67D76"
NATURAL_RGB = tuple(channel / 255 for channel in bytes.fromhex(NATURAL[1:]))
LIMIT = 10.0  # fixed colour saturation, percent. Measurements are never clipped.
# Display resolution only, equal to half a step in the one-decimal readout.
_HALF_STEP = .05


def _rgb(hex_code):
    return np.asarray(list(bytes.fromhex(hex_code[1:])), np.float32) / 255


_SHORT, _LONG, _NATURAL = map(_rgb, (SHORT, LONG, NATURAL))
_LIGHT_SHORT, _LIGHT_LONG = map(_rgb, (LIGHT_SHORT, LIGHT_LONG))


def _palette(values):
    """Use the same natural material for neutral, unavailable and mixed paths.

    Fade in the hue near zero, then deepen it on a fixed logarithmic
    scale. Small changes remain visible without adapting to each trial.
    """
    magnitude = np.abs(values)
    rgb = np.broadcast_to(_NATURAL, (len(values), 3)).copy()
    for direction, light, deep in ((-1, _LIGHT_SHORT, _SHORT), (1, _LIGHT_LONG, _LONG)):
        mask = np.isfinite(values) & (direction * values > _HALF_STEP)
        amount = np.minimum(magnitude[mask, None], LIMIT) - _HALF_STEP
        ramp = np.minimum(amount / .2, 1)
        strength = np.log1p(4 * amount) / np.log1p(4 * (LIMIT - _HALF_STEP))
        tint = light + strength * (deep - light)
        rgb[mask] = (1 - ramp) * _NATURAL + ramp * tint
    return rgb


def _partition(tracks, rows, group, vertices):
    """Nearest neutral OpenSim path within one side of one anatomical muscle.

    The regional ordering must agree both at the model's attachments and
    at the assigned surface centroids. These are display regions only.
    """
    if group not in ("臀中肌", "臀小肌", "臀大肌", "大收肌"):
        return None
    bounds = tracks.get("anatomy_neutral_bounds")
    points = tracks.get("anatomy_neutral_points")
    if bounds is None or points is None or not len(vertices):
        return None
    paths = [points[slice(*bounds[i])] for i in rows]
    if any(len(path) < 2 or not np.isfinite(path).all() for path in paths):
        return None
    axis = 0 if group in ("臀中肌", "臀小肌") else 1
    end = -1 if group == "大收肌" else 0
    if not np.all(np.diff([path[end, axis] for path in paths]) < 0):
        return None
    distances = []
    for path in paths:
        segment = np.diff(path, axis=0)
        r = vertices[:, None, :] - path[:-1]
        length2 = np.sum(segment**2, axis=1)
        if not np.any(length2 > 0):
            return None
        t = np.sum(r * segment, axis=2) / np.maximum(length2, 1e-16)
        residual = r - np.clip(t, 0, 1)[:, :, None] * segment
        distances.append(np.min(np.sum(residual**2, axis=2), axis=1))
    regions = np.argmin(distances, axis=0)
    counts = np.bincount(regions, minlength=len(rows))
    if np.any(counts == 0):
        return None
    centers = np.bincount(regions, weights=vertices[:, axis]) / counts
    if not np.all(np.diff(centers) < 0):
        return None
    return rows[regions]


def velocity_intervals(dt):
    """Time intervals that can connect consecutive samples of a velocity curve."""
    valid = np.isfinite(dt) & (dt > 0)
    if valid.any():
        valid &= dt <= min(.25, 2 * np.median(dt[valid])) + 1.e-8
    return valid


def length_velocity(times, lengths):
    """dL/dt in mm/s on each continuous run, independent of playback order."""
    y = np.asarray(lengths, float)
    t = np.asarray(times, float)
    result = np.full(y.shape, np.nan)
    if t.ndim != 1 or t.size != y.shape[1] or t.size < 2:
        return result
    dt = np.diff(t)
    valid = velocity_intervals(dt)
    if not valid.any():
        return result
    good = np.isfinite(y) & (y > 0)
    connected = valid[None, :] & good[:, :-1] & good[:, 1:]
    slope = np.divide(np.diff(y, axis=1), dt, out=np.full_like(y[:, 1:], np.nan), where=connected)
    # Use one-sided differences at run ends. For irregular clocks the
    # opposite interval weights each adjacent slope (three-point derivative).
    result[:, :-1] = slope
    result[:, 1:] = np.where(connected, slope, result[:, 1:])
    both = connected[:, :-1] & connected[:, 1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        centered = (slope[:, :-1] * dt[1:] + slope[:, 1:] * dt[:-1]) / (dt[:-1] + dt[1:])
    result[:, 1:-1][both] = centered[both]
    return result


class MuscleColors:
    """Prepare the surface correspondence once, independent of playback pose.

    The renderer calls colors() only for belly faces. In particular, a vertex
    shared with a tendon does not change that tendon's separate material.
    """

    def __init__(self, skin, *, display=None):
        tracks = skin.tracks
        self._keys = tracks["anatomy_keys"]
        allowed = {unit.key for unit in available(tracks)}
        self._rows = {key: i for i, key in enumerate(self._keys) if key in allowed}
        self._lengths = tracks["anatomy_length_mm"]
        self._rate = length_velocity(tracks.get("times"), self._lengths)
        n = len(self._keys)
        self._change = np.full(self._lengths.shape, np.nan)
        baseline = tracks.get("anatomy_neutral_length_mm")
        if baseline is not None and baseline.shape == (n,):
            valid = np.isfinite(baseline) & (baseline > 0)
            ref = baseline[valid, None]
            self._change[valid] = (self._lengths[valid] - ref) * 100 / ref
            self._change[~np.isfinite(self._lengths) | (self._lengths <= 0)] = np.nan

        # Rows [0, n) keep original key order. Row n is reserved for missing
        # data and the remaining rows represent groups without a verified split.
        self._vertex = np.full(len(skin.neutral), n, np.int32)
        self._groups = []
        owners = np.full(len(skin.neutral), -1, np.int32)
        owners[skin.faces[~skin.tendon]] = skin.owners[~skin.tendon, None]
        for i, key in enumerate(skin.atlas["keys"]):
            name, _, side = key.rpartition(".")
            group = TRACK_GROUPS.get(name)
            if not group:
                continue
            expected = group_units(group, side)
            if not expected or any(unit.key not in self._rows for unit in expected):
                continue
            rows = np.array([self._rows[u.key] for u in expected])
            ids = np.flatnonzero(owners == i)
            if len(rows) == 1:
                self._vertex[ids] = rows[0]
                continue
            split = _partition(tracks, rows, group, skin.neutral[ids])
            if split is not None:
                self._vertex[ids] = split
            else:
                self._groups.append(rows)
                self._vertex[ids] = n + len(self._groups)

        self.shoulder_active = False
        self._display = []
        for key, (needs_shoulder, lengths) in (display or {}).items():
            if len(lengths) != self._lengths.shape[1] + 1:
                continue
            change = 100 * (lengths[1:] / lengths[0] - 1)
            rate = length_velocity(tracks.get("times"), lengths[None, 1:])[0]
            idx = np.flatnonzero(skin.atlas["keys"] == key)
            if len(idx) != 1:
                continue
            # Primary measurements always win if a future model adds a path.
            ids = (owners == idx[0]) & (self._vertex == n)
            self._display.append((needs_shoulder, change, 10 * rate / lengths[1:]))
            self._vertex[ids] = n + len(self._groups) + len(self._display)

    def series(self, key, mode="neutral"):
        """Per-path percentages relative to anatomical neutral, or raw mm."""
        row = self._rows[key]
        if mode == "neutral":
            return self._change[row]
        if mode == "natural":
            return self._lengths[row]
        if mode == "rate":
            return self._rate[row]
        raise ValueError(mode)

    def unit_at(self, vertex):
        """Return the exact key only for a one-to-one or partitioned region."""
        row = self._vertex[vertex]
        return str(self._keys[row]) if row < len(self._keys) else None

    def colors(self, index, mode="neutral"):
        """Belly RGB, float32 in skin vertex order. None preserves natural material."""
        if mode == "natural":
            return None
        if mode not in ("neutral", "rate"):
            raise ValueError(mode)
        n = len(self._keys)
        values = np.full(n + 1 + len(self._groups) + len(self._display), np.nan)
        if mode == "rate":
            # Relative speed normalizes the tint across long and short paths.
            # Natural within 0.5%/s, full saturation at 100%/s.
            length = self._lengths[:, index]
            np.divide(10 * self._rate[:, index], length, out=values[:n], where=length > 0)
        else:
            values[:n] = self._change[:, index]
        for row, members in enumerate(self._groups, n + 1):
            v = values[members]
            if not np.isfinite(v).all():
                continue
            # Never imply one direction for a muscle whose visible bundles
            # disagree. Each curve retains its own unsmoothed measurements.
            if v.min() < -_HALF_STEP and v.max() > _HALF_STEP:
                continue
            values[row] = np.where(np.abs(v) > _HALF_STEP, v, 0).mean()
        for row, (shoulder, change, rate) in enumerate(self._display, n + 1 + len(self._groups)):
            if not shoulder or self.shoulder_active:
                values[row] = (rate if mode == "rate" else change)[index]
        return np.take(_palette(values), self._vertex, axis=0)
