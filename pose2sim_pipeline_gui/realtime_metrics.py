"""Causal kinematics. A channel is one reference, coordinate system and uninterrupted track."""

from __future__ import annotations

from collections import deque
import math

import numpy as np

from .live_geometry import _angles

# Geometry conventions match docs/关节指标.md, including the 0° extended knee.
_JOINTS = {"knee": "膝", "hip": "髋", "ankle": "踝", "elbow": "肘", "shoulder": "肩"}
_ANGLES = {
    "trunk_tilt": "躯干倾角",
    "shoulder_yaw": "肩线水平朝向",
    "pelvis_yaw": "髋线水平朝向",
    "shoulder_tilt": "肩线倾角",
    "pelvis_tilt": "髋线倾角",
    "neck": "头颈夹角",
    "left_ankle_index": "左踝角（足尖参照）",
    "right_ankle_index": "右踝角（足尖参照）",
    "ankle_index_diff": "踝角左右差（足尖参照）",
}
_POSITIONS = {
    "pelvis": ("双髋中点", "HipsMid"),
    "hip_marker": ("髋中心标记点", "Hip"),
    "com": ("全身质心估计", "COM"),
    "neck": ("颈", "Neck"),
    "head": ("头顶", "Head"),
}
for _side, _prefix, _label in (("L", "left", "左"), ("R", "right", "右")):
    for _part, _body in {**_JOINTS, "wrist": "腕", "heel": "跟", "bigtoe": "大趾"}.items():
        _key = f"{_prefix}_{_part}"
        _POSITIONS[_key] = (_label + _body, _side + ("BigToe" if _part == "bigtoe" else _part.title()))
        if _part in _JOINTS:
            _ANGLES[_key] = _label + _body + "角"
            _ANGLES[_part + "_diff"] = _body + "角左右差（左减右）"

METRICS = {}
for _key, _label in _ANGLES.items():
    METRICS[_key + "_deg"] = (_label, "°")
    METRICS[_key + "_deg_s"] = (_label + "变化率", "°/s")
for _key, (_label, _) in _POSITIONS.items():
    for _unit, _axes in (("m", "xyz"), ("px", "xy")):
        if _unit == "px" and _key == "com":
            continue
        for _axis in _axes:
            METRICS[f"{_key}_{_axis}_{_unit}"] = (_label + " " + _axis.upper() + " 坐标", _unit)
            METRICS[f"{_key}_v{_axis}_{_unit}_s"] = (_label + " " + _axis.upper() + " 速度", _unit + "/s")
        METRICS[f"{_key}_displacement_{_unit}"] = (_label + "位移", _unit)
        METRICS[f"{_key}_path_{_unit}"] = (_label + "路径长度", _unit)
        METRICS[f"{_key}_speed_{_unit}_s"] = (_label + "速率", _unit + "/s")
        METRICS[f"{_key}_acc_{_unit}_s2"] = (_label + "加速度大小", _unit + "/s²")

# Existing spreadsheets use the exact 0.15 column headings. Keep that interface
# separate from screen labels and preserve every key, unit and computation.
CSV_METRICS = METRICS.copy()
for _joint, _name in _JOINTS.items():
    for _prefix, _side_label in (("left", "左"), ("right", "右")):
        _stem = f"{_prefix}_{_joint}"
        _base = f"{_side_label}{_name}关节"
        METRICS[_stem + "_deg"] = (_base + "角度", "°")
        METRICS[_stem + "_deg_s"] = (_base + "角速度", "°/s")
        if _joint == "ankle":
            METRICS[_stem + "_index_deg"] = (_base + "角度（足尖参照）", "°")
            METRICS[_stem + "_index_deg_s"] = (_base + "角速度（足尖参照）", "°/s")
    METRICS[_joint + "_diff_deg"] = (_name + "关节角度左右差", "°")
    METRICS[_joint + "_diff_deg_s"] = (_name + "关节角速度左右差", "°/s")
METRICS["ankle_index_diff_deg"] = ("踝关节角度左右差（足尖参照）", "°")
METRICS["ankle_index_diff_deg_s"] = ("踝关节角速度左右差（足尖参照）", "°/s")
for _key, (_label, _) in _POSITIONS.items():
    _part = _key.partition("_")[2]
    if _part in _JOINTS or _part in ("wrist", "heel"):
        _location = _label + ("部" if _part == "heel" else "关节")
        if _part == "heel":
            _location = _label[0] + "足跟"
        for _field, (_title, _unit) in CSV_METRICS.items():
            if _field.startswith(_key + "_") and _unit not in ("°", "°/s"):
                METRICS[_field] = (_title.replace(_label, _location, 1), _unit)


# Winter, Biomechanics and Motor Control of Human Movement, 4th ed., ch 4.
# 12-segment approximation. Hand mass belongs to the forearm+hand segment.
# We approximate the head/neck center by ear midpoint, and trunk by shoulder/hip
# midpoints. Never fill a missing segment by changing the other mass fractions.
COM_MODEL = "Winter-2009/12/ear-shoulder-hip-ankle-toe-v1"
_LIMBS = (
    ("Shoulder", "Elbow", 0.436, 0.028),
    ("Elbow", "Wrist", 0.682, 0.022),
    ("Hip", "Knee", 0.433, 0.1),
    ("Knee", "Ankle", 0.433, 0.0465),
    ("Ankle", "BigToe", 0.5, 0.0145),
)


def estimate_com(points):
    """Return (xyz, missing). Requires metric spatial data; no projected CoM."""
    required = {
        side + part
        for side in "LR"
        for part in ("Ear", "Shoulder", "Elbow", "Wrist", "Hip", "Knee", "Ankle", "BigToe")
    }
    missing = required - points.keys()
    if missing:
        return None, sorted(missing)
    v = {key: np.asarray(points[key], float) for key in required}
    invalid = [k for k, p in v.items() if p.shape != (3,) or not np.isfinite(p).all()]
    if invalid:
        return None, sorted(invalid)
    com = 0.081 * (v["LEar"] + v["REar"]) / 2
    for side in "LR":
        com += 0.497 * (v[side + "Hip"] + v[side + "Shoulder"]) / 4
        for start, end, fraction, mass in _LIMBS:
            a, b = v[side + start], v[side + end]
            com += mass * (a + fraction * (b - a))
    return tuple(map(float, com)), []


def _mid(points, part):
    if "L" + part in points and "R" + part in points:
        return (np.asarray(points["L" + part]) + points["R" + part]) / 2
    return None


def _orientations(points, is_2d):
    neck, hips = _mid(points, "Shoulder"), _mid(points, "Hip")
    if neck is not None and hips is not None:
        upright = neck - hips
        length = np.linalg.norm(upright)
        if length > 1e-8:
            vertical = -upright[1] if is_2d else upright[1]
            yield "trunk_tilt_deg", math.degrees(math.acos(np.clip(vertical / length, -1, 1)))
    for part, key in (("Shoulder", "shoulder"), ("Hip", "pelvis")):
        if "L" + part in points and "R" + part in points:
            dx, dy, *z = np.asarray(points["R" + part]) - points["L" + part]
            horizontal = math.hypot(dx, *z)
            if math.hypot(horizontal, dy) > 1e-8:
                yield key + "_tilt_deg", math.degrees(math.atan2(-dy if is_2d else dy, horizontal))
            if not is_2d and horizontal > 1e-8:
                yield key + "_yaw_deg", math.degrees(math.atan2(z[0], dx))


class Kinematics:
    """Per-signal backward least-squares slopes with explicit discontinuities."""

    window = 0.10
    max_gap = 0.25

    def __init__(self):
        self.samples = {}
        self.origins = {}
        self.t = None
        self.context = None

    def _slope(self, key, t, value, *, cyclic=False):
        history = self.samples.setdefault(key, deque(maxlen=32))
        if cyclic and history:
            last = history[-1][1]
            value = last + (value - last + 180) % 360 - 180
        history.append((t, value))
        while len(history) > 2 and t - history[0][0] > self.window + 1e-8:
            history.popleft()
        if len(history) < 2:
            return None
        times, values = zip(*history)
        rel = np.asarray(times) - times[0]
        rel -= rel.mean()
        return (rel @ np.asarray(values)) / (rel @ rel)

    def update(self, points, t, space, context, *, scale=True, trusted=True, vertical=True):
        """Angles for every source. Distances only for pixels or scaled geometric 3D."""
        state = (space, context, scale, trusted, vertical)
        self.segment_changed = state != self.context or self.t is None or not 1e-6 < t - self.t <= self.max_gap
        if self.segment_changed:
            self.samples.clear()
            self.origins.clear()
        self.context, self.t = state, t
        points = dict(points)
        hips = _mid(points, "Hip")
        if hips is not None:
            points["HipsMid"] = hips
        if space == "mono":
            for side in "LR":
                if side + "FootIndex" in points:
                    points[side + "BigToe"] = points[side + "FootIndex"]
        angles = {k: v for k, v in _angles(points) if k in METRICS}
        if space == "mono":
            for side in ("left", "right"):
                if side + "_ankle_deg" in angles:
                    angles[side + "_ankle_index_deg"] = angles.pop(side + "_ankle_deg")
        if space == "2d" or (space == "3d" and vertical):
            angles.update(_orientations(points, space == "2d"))
        for part in (*_JOINTS, "ankle_index"):
            left, right = "left_" + part + "_deg", "right_" + part + "_deg"
            if left in angles and right in angles:
                angles[part + "_diff_deg"] = angles[left] - angles[right]
        out = dict(angles)
        active = set()
        if trusted:
            for key, value in angles.items():
                active.add(key)
                rate = self._slope(key, t, value, cyclic=key.endswith("_yaw_deg"))
                if rate is not None:
                    out[key + "_s"] = float(rate)
        if space == "2d" or (space == "3d" and scale):
            suffix = "px" if space == "2d" else "m"
            for key, (_, marker) in _POSITIONS.items():
                if marker not in points or (space == "2d" and marker == "COM"):
                    continue
                p = np.asarray(points[marker], float)
                active.add(key)
                origin, last, path = self.origins.get(key, (p, p, 0.0))
                path += float(np.linalg.norm(p - last))
                self.origins[key] = origin, p, path
                axes = "xyz" if vertical or space == "2d" else ""
                for axis, v in zip(axes, p):
                    out[f"{key}_{axis}_{suffix}"] = float(v)
                out[f"{key}_displacement_{suffix}"] = float(np.linalg.norm(p - origin))
                out[f"{key}_path_{suffix}"] = path
                if trusted:
                    velocity = self._slope(key, t, p)
                    if velocity is not None:
                        out[f"{key}_speed_{suffix}_s"] = float(np.linalg.norm(velocity))
                        for axis, v in zip(axes, velocity):
                            out[f"{key}_v{axis}_{suffix}_s"] = float(v)
                        active.add("v_" + key)
                        # A backward slope estimates velocity near its window centre.
                        # Dating it at the right edge halves the initial acceleration
                        # for a uniformly accelerated trajectory.
                        times = self.samples[key]
                        mid = sum(stamp for stamp, _ in times) / len(times)
                        acceleration = self._slope("v_" + key, mid, velocity)
                        if acceleration is not None:
                            out[f"{key}_acc_{suffix}_s2"] = float(np.linalg.norm(acceleration))
        for cache in (self.samples, self.origins):
            for key in cache.keys() - active:
                del cache[key]
        return out
