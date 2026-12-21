"""JSON-ready model pelvis origin in metres, distinct from whole-body centre of mass."""

from __future__ import annotations

import math

import numpy as np

from .lab_metrics import _origin
from .mot import MotData


def _values(series):
    return [value if math.isfinite(value) else None for value in series.tolist()]


def _maximum(series):
    valid = np.flatnonzero(np.isfinite(series))
    return int(valid[np.argmax(series[valid])]) if len(valid) else None


def origin_series(mot: MotData) -> dict | None:
    """Keep original row indices, including breaks. Each segment has its own displacement zero."""
    if "time" not in mot.frame:
        return None
    t = mot.frame["time"].to_numpy(float)
    if len(t) < 2 or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        return None
    origin = _origin(mot, t)
    if origin is None:
        return None
    xyz, fields, starts = origin
    count = int(np.isfinite(xyz[:, 0]).sum())
    if count <= len(starts):  # Every valid position is isolated.
        return None
    speed = fields["origin_speed_m_s"]
    displacement = fields["origin_displacement_m"]
    return {
        **{axis: _values(values) for axis, values in zip("xyz", xyz.T)},
        "speed": _values(speed),
        "displacement": _values(displacement),
        "peak": _maximum(speed),
        "far": _maximum(displacement),
        "count": count,
        "segments": len(starts),
        "starts": starts.tolist(),
    }
