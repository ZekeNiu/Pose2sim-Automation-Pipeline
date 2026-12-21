"""Catalogue of measurable angles and independent linear-motion readouts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from .joint_metadata import metadata_for, ordered_columns
from .live_geometry import ANGLE_SEGMENTS, HALPE_26, MotionMetrics, required_markers


@dataclass(frozen=True)
class Metric:
    """A single rotational coordinate has a pair of degree and degree/s readouts."""

    group: str
    joint: str
    title: str
    detail: str
    field: str
    unit: str = "°"
    coordinate: str = ""
    constrained: bool = False

    @property
    def speed(self) -> str | None:
        return self.field + "_s" if self.unit == "°" else None

    @property
    def label(self) -> str:
        return self.title + (" · 约束" if self.constrained else "")


_LOWER = "下肢"
_UPPER = "上肢"
_TRUNK = "躯干"
_SPACE = "空间运动"
GROUPS = (_LOWER, _UPPER, _TRUNK, _SPACE, "模型约束", "其他坐标")

# Suffixes reflect Pose2Sim marker names, including BigToe and Heel.
_SIDE = {"left": "左", "right": "右"}
_PARTS = {
    "shoulder": "肩",
    "elbow": "肘",
    "wrist": "腕",
    "hip": "髋",
    "knee": "膝",
    "ankle": "踝",
    "bigtoe": "大脚趾",
    "heel": "足跟",
}
_POINT_ANGLES = {
    "knee": (_LOWER, "屈伸夹角", "髋到膝与膝到踝的夹角。伸直约为 0°，无法区分过伸。"),
    "hip": (_LOWER, "躯干与大腿", "同侧肩到髋与髋到膝的夹角。躯干前倾、髋屈曲和外展都可能改变读数。"),
    "ankle": (_LOWER, "小腿与足轴", "踝到膝与足跟到大脚趾的夹角。垂直时为 90°，不扣除静态站立角度。"),
    "shoulder": (_UPPER, "抬臂夹角", "同侧肩到髋与肩到肘的夹角。手臂下垂约为 0°，前举和侧举都可增大此角。"),
    "elbow": (_UPPER, "屈伸夹角", "肩到肘与肘到腕的夹角。伸直约为 0°，无法区分过伸。"),
    "wrist": (_UPPER, "前臂与手掌", "肘到腕与腕到食指根部和小指根部中点的夹角。需要带手部标记点的轨迹。"),
    "neck": (_TRUNK, "头颈偏角", "髋中心到颈与颈到头顶的夹角。包含前后和侧向偏离。"),
}
_AXES = {
    "hip_flexion": (_LOWER, "hip", "髋 · 屈伸"),
    "hip_adduction": (_LOWER, "hip", "髋 · 内收 / 外展"),
    "hip_rotation": (_LOWER, "hip", "髋 · 内旋 / 外旋"),
    "knee_angle": (_LOWER, "knee", "膝 · 屈伸"),
    "ankle_angle": (_LOWER, "ankle", "踝 · 背屈 / 跖屈"),
    "subtalar_angle": (_LOWER, "heel", "距下 · 内翻 / 外翻"),
    "mtp_angle": (_LOWER, "bigtoe", "跖趾 · 屈伸"),
    "arm_flex": (_UPPER, "shoulder", "肩 · 屈伸"),
    "arm_add": (_UPPER, "shoulder", "肩 · 内收 / 外展"),
    "arm_rot": (_UPPER, "shoulder", "肩 · 内旋 / 外旋"),
    "elbow_flex": (_UPPER, "elbow", "肘 · 屈伸"),
    "pro_sup": (_UPPER, "forearm", "前臂 · 旋前 / 旋后"),
    "wrist_flex": (_UPPER, "wrist", "腕 · 屈伸"),
    "wrist_dev": (_UPPER, "wrist", "腕 · 尺偏 / 桡偏"),
}
_LUMBAR = re.compile(r"(L5_S1|L4_L5|L3_L4|L2_L3|L1_L2|L1_T12)_(Flex_Ext|Lat_Bending|axial_rotation)")
_LUMBAR_LABEL = {"Flex_Ext": "屈伸", "Lat_Bending": "侧屈", "axial_rotation": "轴向旋转"}
_OTHER = {
    "pelvis_tilt": ("pelvis", "骨盆 · 前后倾"),
    "pelvis_list": ("pelvis", "骨盆 · 侧倾"),
    "pelvis_rotation": ("pelvis", "骨盆 · 旋转"),
    "neck_flexion": ("neck", "颈部 · 屈伸"),
    "neck_bending": ("neck", "颈部 · 侧屈"),
    "neck_rotation": ("neck", "颈部 · 轴向旋转"),
}
_MID_NAMES = {"head": "头部", "neck": "颈部", "hip_marker": "髋中心标记点"}


def _linear_fields(key: str, title: str, joint: str, definition: str, displacement=False):
    for suffix, name in (("speed", "速率"), ("vx", "X 速度"), ("vy", "竖直速度"), ("vz", "Z 速度")):
        yield Metric(_SPACE, joint, f"{title} · {name}", definition, f"{key}_{suffix}_m_s", "m/s")
    if displacement:
        yield Metric(
            _SPACE,
            joint,
            f"{title} · 位移",
            definition + "位移取相对本段起点的直线距离。",
            f"{key}_displacement_m",
            "m",
        )


def anatomical_order(metric):
    """Pair left and right measurements, progressing from proximal to distal."""
    side, _, part = metric.joint.rpartition("_")
    parts = (
        "pelvis",
        "neck",
        "head",
        "shoulder",
        "elbow",
        "forearm",
        "wrist",
        "hip",
        "knee",
        "ankle",
        "heel",
        "bigtoe",
    )
    key = parts.index(part) if part in parts else len(parts)
    base = metric.coordinate.rpartition("_")[0]
    if base in _AXES:
        return key, list(_AXES).index(base), side
    if metric.group == _SPACE:
        suffixes = ("_speed_m_s", "_vx_m_s", "_vy_m_s", "_vz_m_s", "_displacement_m")
        i = next(i for i, suffix in enumerate(suffixes) if metric.field.endswith(suffix))
        return key, i + 5 * metric.field.startswith("hip_marker"), side
    return key, 0, side


def point_catalog(markers=None, *, allow_space=True):
    """Only include channels supported by this file's marker set or HALPE-26."""
    available = set(HALPE_26 if markers is None else markers)
    result = []
    for joint in ANGLE_SEGMENTS:
        if not required_markers(joint) <= available:
            continue
        side, _, part = joint.rpartition("_")
        group, name, detail = _POINT_ANGLES[part]
        title = f"{_SIDE[side]}{_PARTS[part]} · {name}" if side else name
        result.append(Metric(group, joint, title, detail, joint + "_deg"))
    if not allow_space:
        return result
    for key, marker in MotionMetrics.POSITIONS.items():
        if key == "pelvis":
            if {"LHip", "RHip"} <= available:
                result.extend(
                    _linear_fields(
                        key, "双髋中点", key, "左右髋关节标记点的中点。全身质心还需各体段的质量分布。", True
                    )
                )
        elif marker in available:
            side, _, part = key.partition("_")
            title = _MID_NAMES[key] if key in _MID_NAMES else _SIDE[side] + _PARTS[part]
            result.extend(
                _linear_fields(
                    key,
                    title,
                    "pelvis" if key == "hip_marker" else key,
                    f"标记点 {marker} 在三维坐标系中的运动，Y 轴向上。",
                )
            )
    return result


def _axis(column: str):
    base, _, suffix = column.rpartition("_")
    if suffix in ("l", "r") and base in _AXES:
        group, joint, title = _AXES[base]
        side = "right" if suffix == "r" else "left"
        return group, f"{side}_{joint}", _SIDE[side] + title
    if column in _OTHER:
        return (_TRUNK, *_OTHER[column])
    match = _LUMBAR.fullmatch(column)
    if match:
        part, axis = match.groups()
        name = part.replace("_", "–") + " · " + _LUMBAR_LABEL[axis]
        return _TRUNK, "lumbar", name
    if column in ("Abs_r1", "Abs_r2", "Abs_r3"):
        return _TRUNK, "lumbar", "腹部 · " + column[-2:]
    return None


def paired_model(path: Path):
    candidate = path.with_suffix(".osim")
    if candidate.is_file():
        return candidate
    models = list(path.parent.glob("*.osim"))
    if len(models) == 1 and len(list(path.parent.glob("*.mot"))) == 1:
        return models[0]
    return None


def _paired_metadata(path: Path):
    """Conservative report fallback when a native Model has not been loaded."""
    candidate = paired_model(path)
    if candidate is None:
        return None, None
    try:
        root = ET.parse(candidate)
    except (OSError, ET.ParseError):
        return None, None
    coordinates = root.findall(".//Coordinate")
    dependent = {x.text.strip() for x in root.findall(".//dependent_coordinate_name") if x.text}
    dependent.update(c.get("name") for c in coordinates if c.findtext("locked", "").lower() == "true")
    return {c.get("name") for c in coordinates} or None, dependent


def mot_catalog(mot, model=None):
    """An unknown name is an angle only with explicit native rotational metadata."""
    native = model is not None and "rotational" in model
    if native:
        names = set(model["rotational"])
        constrained = set(model["constrained"]) if "constrained" in model else None
    else:
        names, constrained = _paired_metadata(Path(mot.path))
    result = []
    for column in ordered_columns(list(mot.frame.columns)):
        if names is not None and column not in names:
            continue
        axis = _axis(column)
        if not axis and not native:
            continue
        # The model's motion type takes precedence over naming conventions.
        # Without it, _axis() above only accepts known angular coordinates.
        if column == "time":
            continue
        try:
            finite = np.isfinite(mot.frame[column].to_numpy(float))
        except (ValueError, TypeError):
            continue
        if not finite.any():
            continue
        group, joint, title = axis or ("其他坐标", "", column)
        dependent = (
            column in constrained
            if constrained is not None
            else joint == "lumbar" and not column.startswith("L5_S1_")
        )
        if dependent:
            group = "模型约束"
        # For axial coordinates, the sign of each model's ordered rotations matters.
        if axis and group in (_LOWER, _UPPER):
            detail = metadata_for(column).direction
        else:
            detail = "正负号由模型的旋转轴和坐标顺序定义。"
        if dependent:
            detail += "此量受模型约束，不能按独立测量值解释。"
        result.append(
            Metric(group, joint, title, detail, column + "_deg", coordinate=column, constrained=dependent)
        )
    return result


def _differentiate(values, times, *, angular=False):
    """Use real time and reject derivatives beside missing samples or time gaps."""
    t = np.asarray(times, dtype=float)
    x = np.asarray(values, dtype=float)
    result = np.full(len(t), np.nan)
    if len(t) < 2 or len(t) != len(x):
        return result
    delta = np.diff(t)
    if not np.isfinite(t).all() or (delta <= 0).any():
        return result
    x = np.where(np.isfinite(x), x, np.nan)
    if angular:
        # A representation change from +179 to -179 represents 2 degrees.
        # Unwrap each finite run separately so a missing sample stays missing.
        x = x.copy()
        if (np.abs(np.diff(x)) > 180).any():
            valid = np.isfinite(x)
            transitions = np.flatnonzero(np.diff(np.r_[False, valid, False]))
            for start, stop in transitions.reshape(-1, 2):
                x[start:stop] = np.unwrap(x[start:stop], period=360.0)
    result[:] = np.gradient(x, t)
    result[~np.isfinite(x)] = np.nan
    gaps = np.flatnonzero(delta > 2 * np.median(delta))
    result[gaps] = result[gaps + 1] = np.nan
    return result


def angular_velocity(degrees, times):
    return _differentiate(degrees, times, angular=True)


class _FrameValues(Mapping):
    """Share numeric arrays across playback frames, keeping missing samples absent."""

    __slots__ = ("fields", "index")

    def __init__(self, fields, index):
        self.fields = fields
        self.index = index

    def __getitem__(self, key):
        value = self.fields[key][self.index]
        if not math.isfinite(value):
            raise KeyError(key)
        return float(value)

    def __iter__(self):
        return (k for k, v in self.fields.items() if math.isfinite(v[self.index]))

    def __len__(self):
        return sum(1 for _ in self)


def _origin(mot, t):
    """Pelvis positions, playback fields and segment starts on a validated timeline."""
    translation = ["pelvis_tx", "pelvis_ty", "pelvis_tz"]
    if not all(key in mot.frame for key in translation):
        return None
    xyz = mot.frame[translation].to_numpy(float)
    velocity = np.column_stack([_differentiate(axis, t) for axis in xyz.T])
    fields = {
        f"origin_v{axis}_m_s": velocity[:, index] for index, axis in enumerate("xyz")
    }
    fields["origin_speed_m_s"] = np.linalg.norm(velocity, axis=1)

    # A position requires all three axes. Restart displacement after missing rows or time gaps.
    valid = np.isfinite(xyz).all(axis=1)
    xyz = np.where(valid[:, None], xyz, np.nan)
    delta = np.diff(t)
    threshold = 2 * np.median(delta) if len(delta) else np.inf
    starts = valid & np.r_[True, ~valid[:-1] | (delta > threshold)]
    reference = np.maximum.accumulate(np.arange(len(t)) * starts)
    fields["origin_displacement_m"] = np.linalg.norm(xyz - xyz[reference], axis=1)
    return xyz, fields, np.flatnonzero(starts)


def mot_series(mot, model=None):
    """Prepare all angular readouts and model-origin linear velocities off the GUI thread."""
    t = mot.frame["time"].to_numpy(float)
    if not len(t) or not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("运动文件的时间戳必须有限且严格递增。")
    catalog = mot_catalog(mot, model)
    fields = {}
    for item in catalog:
        values = mot.frame[item.coordinate].to_numpy(float)
        values = values if mot.in_degrees else np.rad2deg(values)
        fields[item.field] = values
        fields[item.speed] = angular_velocity(values, t)
    origin = _origin(mot, t)
    if origin is not None:
        _, linear, _ = origin
        fields.update(linear)
        catalog.extend(
            _linear_fields(
                "origin", "骨盆原点", "pelvis", "模型骨盆原点的平移。全身质心另需体段质量分布。", True
            )
        )
    history = [(float(stamp), _FrameValues(fields, i), True) for i, stamp in enumerate(t)]
    return catalog, history
