"""Display CameraEvidence observations without inferring video calibration."""
import re


def _number(v):
    # Camera2 supplies Float values. Check range before formatting even a huge JSON int.
    return type(v) in (int, float) and -3.403e38 <= v <= 3.403e38


def lock_warning(config):
    if not isinstance(config, dict):
        return ""
    names = [label for key, label in (("focusLockLost", "对焦"), ("exposureLockLost", "曝光"))
             if config.get(key) is True]
    return "、".join(names) + "锁定曾中断，请复核录像" if names else ""


def observe_settings(ranges, row):
    """Keep bounded extrema of available readings, never infer missing ones."""
    for key in ("focus_diopters", "exposure_ns", "iso", "focal_mm", "zoomRatio"):
        value = row.get(key)
        if _number(value) and (value > 0 or (key == "focus_diopters" and value == 0)):
            low, high = ranges.get(key, (value, value))
            ranges[key] = min(low, value), max(high, value)


def setting_changes(ranges):
    changes = []
    for key, title, unit, scale in (("focus_diopters", "对焦", "D", 1), ("exposure_ns", "曝光", "ms", 1e6),
                                    ("iso", "ISO", "", 1), ("focal_mm", "焦距", "mm", 1),
                                    ("zoomRatio", "变焦", "×", 1)):
        if key in ranges:
            low, high = ranges[key]
            if low < high:
                changes.append(f"{title} {low/scale:.7g}–{high/scale:.7g} {unit}".strip())
    if changes:
        return "首末帧之间的传感器读数有变化（" + "，".join(changes) + "），请核对画面。"
    return ""


def _array(v, size):
    return isinstance(v, list) and len(v) == size and all(_number(x) for x in v)


def _id(value):
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_.:+-]{1,24}", value):
        return value
    return "未确认"


def _pixels(value, size):
    return isinstance(value, list) and len(value) == size and all(
        type(n) is int and 0 <= n < 2**31 for n in value)


def _sensor(optics):
    mm, px = optics.get("sensorMm"), optics.get("pixelArrayPx")
    size = f"{mm[0]:.5g} × {mm[1]:.5g} mm" if _array(mm, 2) and min(mm) > 0 else "尺寸未知"
    pixels = f"{px[0]} × {px[1]}" if _pixels(px, 2) and min(px) > 0 else "未知"
    angle = optics.get("sensorOrientationDeg")
    orientation = f"　方向 {angle}°" if type(angle) is int and angle in (0, 90, 180, 270) else ""
    return f"传感器 {size}　像素阵列 {pixels}{orientation}"


def _lens(optics, frame):
    kind = "逻辑相机" if optics.get("logicalMultiCamera") is True else "相机"
    fields = [f"{kind} {_id(optics.get('cameraId'))}"]
    if not frame:
        fields.append("无镜头快照")
        return "　".join(fields)
    # A list of possible physical IDs or focal lengths cannot identify the active lens.
    if optics.get("logicalMultiCamera") is not False or "physicalId" in frame:
        fields.append(f"快照物理镜头 {_id(frame.get('physicalId'))}")
    else:
        fields.append("镜头快照")
    focal, aperture, zoom = frame.get("focalMm"), frame.get("aperture"), frame.get("zoomRatio")
    fields.append(f"焦距 {focal:.5g} mm" if _number(focal) and focal > 0 else "焦距未知")
    if _number(aperture) and aperture > 0:
        fields.append(f"f/{aperture:.4g}")
    if _number(zoom) and zoom > 0:
        fields.append(f"变焦 {zoom:.4g}×")
    return "　".join(fields)


def _focus(optics, frame):
    value, unit = frame.get("focusDistance"), frame.get("focusUnit")
    if not _number(value) or value < 0:
        return "对焦读数未知"
    calibration = optics.get("focusCalibration")
    if unit == "diopter" and calibration in ("calibrated", "approximate"):
        prefix = "约 " if calibration == "approximate" else ""
        return f"对焦 {prefix}{value:.5g} D"
    why = "未校准" if unit == "uncalibrated" else "单位未知"
    return f"对焦读数 {value:.5g}（{why}）"


def _crop(frame):
    rect = frame.get("cropPx")
    if not _pixels(rect, 4) or rect[0] >= rect[2] or rect[1] >= rect[3]:
        return "裁切区域未知"
    space = frame.get("cropSpace")
    label = ("有效区" if space == "activePx" else
             "预校正区" if space == "preCorrectionPx" else "坐标系未知")
    left, top, right, bottom = rect
    return f"裁切（{label}）[{left}, {top}, {right}, {bottom}] px"


def optics_lines(c: dict) -> list[str]:
    """Keep static characteristics and one capture-result snapshot distinct."""
    optics = c.get("optics") if isinstance(c, dict) else None
    if not isinstance(optics, dict):
        return []
    frame = optics.get("frame")
    if not isinstance(frame, dict):
        frame = {}
    lines = [_lens(optics, frame), _sensor(optics)]
    if frame:
        lines.append(f"{_focus(optics, frame)}　{_crop(frame)}")

    intrinsics = []
    distortion = None
    # Vector coordinates are relative to the pre-correction array's origin.
    # Keep conflicting sources visible, including placeholder (0, 0) reports.
    sources = (("快照", frame), ("静态", optics))
    if optics.get("intrinsicSpace") == "preCorrectionPx":
        bounds = optics.get("preCorrectionPx")
        bounded = (_pixels(bounds, 4) and bounds[2] > bounds[0] and bounds[3] > bounds[1])
        for source, values in sources:
            v = values.get("intrinsicsPx")
            if _array(v, 5) and min(v[:2]) > 0:
                suspect = (min(v[2:4]) <= 0 or
                           bounded and (v[2] >= bounds[2] - bounds[0] or v[3] >= bounds[3] - bounds[1]))
                if source == "静态" and v == frame.get("intrinsicsPx"):
                    continue
                intrinsics.append(f"{source}内参（px）　焦距 {v[0]:.6g} / {v[1]:.6g}　"
                                  f"主点 {v[2]:.6g} / {v[3]:.6g}　偏斜 {v[4]:.5g}"
                                  + ("　主点异常，需复核" if suspect else ""))
    for source, values in sources:
        v = values.get("distortion")
        if _array(v, 5):
            distortion = f"{source}畸变（k1 k2 k3 p1 p2）　" + "  ".join(f"{x:.5g}" for x in v)
            if not any(v):
                distortion += "（全零，实际畸变待测）"
            break
    if intrinsics or distortion:
        lines.extend(intrinsics or ["未提供可用内参"])
        lines.append(distortion or "未提供可用畸变系数")
    else:
        lines.append("未提供可用的内参和畸变系数。")
    lines.append("传感器预校正区域的内参不能直接替代录像标定。")
    return lines
