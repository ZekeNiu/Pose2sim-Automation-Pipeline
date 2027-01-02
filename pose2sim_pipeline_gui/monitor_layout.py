"""Select a placement from the available stage and actual, un-cropped camera aspect ratios."""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Placement:
    side: bool
    columns: int
    graph: int
    model: int


def placement(width, height, aspects, *, plot, model, preference="auto"):
    width, height = max(1, width), max(1, height)
    n = len(aspects)
    enough = width >= 805 and height >= 355
    side = bool(
        plot
        and enough
        and (
            preference == "right"
            or (preference == "auto" and not model and 0 < n <= 2 and sum(aspects) < 1.45)
        )
    )
    # A side plot must leave enough width for a trace and its controls.
    fraction = 0.59 if n == 1 and aspects[0] < 0.90 and not model else 0.43
    graph = (
        (max(380, round(width * fraction)) if side else max(140, min(250, round(height * 0.26))))
        if plot
        else 0
    )
    w, h = width - (graph if side else 0), height - (0 if side else graph)
    model_width = min(round(0.50 * w), max(246, round(h * 0.96))) if model and n else 0
    w = max(1, w - model_width)
    best = None
    for cols in range(1, max(1, min(n, w // 135)) + 1):
        rows = max(1, ceil(n / cols))
        row_h = max(1, h / rows - 41)
        areas = []
        for i in range(0, n, cols):
            row = aspects[i : i + cols]
            draw_h = min(row_h, w / sum(row))
            areas.extend(aspect * draw_h**2 for aspect in row)
        score = sum(areas) + min(areas, default=0) * 0.6
        if best is None or score > best[0]:
            best = score, Placement(side, cols, graph, model_width)
    return best[1]
