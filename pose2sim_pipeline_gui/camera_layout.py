"""Planning coordinates only. Never substitute these for measured camera parameters."""

from __future__ import annotations

from math import atan2, cos, degrees, hypot, radians, sin

SCOPES = ("static", "line", "area")
REFERENCE_METRES = 3.0


def angles(count, scope):
    """Starting examples, in slot order. Positive azimuth is to the subject's right.

    OpenCap (doi:10.1371/journal.pcbi.1011462) suggests 45° for small
    displacements and 30° for walking. The four-view example and larger
    circular arrangements are editable templates, not accuracy thresholds.
    """
    front = 30 if scope == "line" else 45
    examples = {
        0: [],
        1: [0],
        2: [-front, front],
        3: [-front, front, 0],
        4: [-front, front, -135, 135],
        5: [-front, front, 0, -70, 70],
    }
    if count in examples:
        return examples[count]
    return [round((i + 0.5) * 360 / count - 180) for i in range(count)]


def coordinates(angle, distance):
    """Cartesian coordinates on a screen with y increasing downwards, in metres."""
    a = radians(angle)
    return sin(a) * distance, -cos(a) * distance


def placement(x, y):
    """Round only when the user changes a plan, not when fitting it to a window."""
    return round(degrees(atan2(x, -y))), max(0.1, round(hypot(x, y), 1))


def position_name(index, angle):
    if angle is None:
        return f"机位 {index + 1}"
    side = "左" if angle < 0 else "右"
    value = abs(angle)
    if value == 0 or value == 180:
        return "正前方" if value == 0 else "正后方"
    direction = "侧" if value == 90 else ("前方" if value < 90 else "后方")
    return f"{side}{direction} {value:g}°"


def unique_name(cameras, index, angle):
    used = {cam["name"].casefold() for i, cam in enumerate(cameras) if i != index}
    base = position_name(index, angle)
    name = base
    suffix = 2
    while name.casefold() in used:
        name = f"{base}（{suffix}）"
        suffix += 1
    return name


def auto_named(index, cam):
    base = position_name(index, cam["angle"])
    name = cam["name"]
    return name == base or (
        name.startswith(base + "（") and name.endswith("）") and name[len(base) + 1 : -1].isdigit()
    )


def arrange(count, scope, previous=(), *, capture=True, reset=False):
    """Do not reorder slots on a drag or overwrite custom names when changing templates."""
    suggested = angles(count, scope) if capture else [None] * count
    cameras = []
    for i, angle in enumerate(suggested):
        if i < len(previous) and not reset:
            cameras.append(dict(previous[i]))
        else:
            named = i < len(previous) and not auto_named(i, previous[i])
            cameras.append(
                dict(
                    name=previous[i]["name"] if named else "",
                    angle=angle,
                    distance=REFERENCE_METRES if capture else None,
                )
            )
    for i, cam in enumerate(cameras):
        if not cam["name"]:
            cam["name"] = unique_name(cameras, i, cam["angle"])
    return cameras
