"""OpenSim muscle–tendon measurements shared by native and exported reports."""
from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import numpy as np

from . import lab_replay
from .lab_anatomy import Unit, available
from .lab_metrics import paired_model


def muscle_source(path: Path):
    """A lightweight eligibility check. Opening a report never starts OpenSim."""
    try:
        model = paired_model(path)
        if model and b"<GeometryPath" in model.read_bytes():
            return lab_replay.model_identity(path)
    except OSError:
        pass
    return None


@dataclass(frozen=True)
class Bundle:
    unit: Unit
    mm: np.ndarray
    neutral: float | None
    low: int
    high: int
    count: int

    @property
    def excursion(self):
        return float(self.mm[self.high] - self.mm[self.low])

    @property
    def opposite(self):
        return self.unit.key[:-1] + ("r" if self.unit.side == "l" else "l")

    def values(self, mode):
        if mode == "natural":
            return self.mm
        if mode == "neutral" and self.neutral is not None:
            return (self.mm - self.neutral) * 100 / self.neutral
        raise ValueError("该分束缺少中立位长度。")

    def payload(self):
        u = self.unit
        return dict(key=u.key, name=u.label, region=u.region, group=u.group, side=u.side,
                    other=self.opposite, low=self.low, high=self.high, count=self.count,
                    neutral=self.neutral, mm=np.where(np.isfinite(self.mm), self.mm, None).tolist())


@dataclass(frozen=True)
class MuscleData:
    path: Path
    source: tuple[str, str]
    tracks: dict
    bundles: dict[str, Bundle]

    @property
    def times(self):
        return self.tracks["times"]

    def matches(self, path, times):
        try:
            return (self.path == path and np.array_equal(times, self.times)
                    and self.source == lab_replay.model_identity(path))
        except OSError:
            return False


def _matches_tracks(tracks, source, times):
    return bool(tracks and tuple(tracks.get("anatomy_source", ())[1:]) == source
                and np.array_equal(tracks.get("times"), times))


def load_muscles(path, stop, source, times, tracks=None):
    """Run on a worker. Reuse the replay arrays only for the exact same inputs."""
    if stop.is_set() or not source:
        return None
    if not _matches_tracks(tracks, source, times):
        tracks = lab_replay.anatomy_tracks(path, stop, source, times)
    if stop.is_set() or not _matches_tracks(tracks, source, times):
        return None
    units = available(tracks)
    if not units or source != lab_replay.model_identity(path):
        return None
    keys = tracks["anatomy_keys"]
    rows = {key: i for i, key in enumerate(keys)}
    if len(rows) != len(keys):
        return None
    refs = tracks.get("anatomy_neutral_length_mm")
    result = {}
    # Keep catalogue order (including anterior/middle/posterior) and place
    # corresponding sides next to each other.
    order = {key: i for i, key in enumerate(dict.fromkeys(u.key[:-2] for u in units))}
    for unit in sorted(units, key=lambda u: (order[u.key[:-2]], u.side)):
        if stop.is_set():
            return None
        i = rows[unit.key]
        mm = np.asarray(tracks["anatomy_length_mm"][i], dtype=float)
        valid = np.isfinite(mm) & (mm > 0)
        if not valid.any():
            continue
        mm = np.where(valid, mm, np.nan)
        ref = float(refs[i]) if refs is not None and refs.shape == (len(keys),) else None
        if ref is not None and (not np.isfinite(ref) or ref <= 0):
            ref = None
        result[unit.key] = Bundle(unit, mm, ref, int(np.nanargmin(mm)), int(np.nanargmax(mm)), int(valid.sum()))
    return MuscleData(path, source, tracks, result) if result else None


def export_payload(path, times, request, focus):
    """Omit unavailable optional data without interrupting a motion or force export."""
    if request is None or request is False:
        return None
    try:
        if request is True:
            request = load_muscles(path, Event(), muscle_source(path), times)
        if isinstance(request, Future):
            request = request.result()
        if not request or not request.matches(path, times):
            return None
        return dict(bundles=[b.payload() for b in request.bundles.values()], focus=focus)
    except Exception as exc:
        import logging
        logging.getLogger(__name__).warning("Muscle data unavailable for %s: %s", path.name, exc)
        return None


def muscle_sheets(data):
    """Leave missing samples blank, and keep distinct paths in separate columns."""
    import pandas as pd

    times = data["times"]
    summary, lengths, changes = [], {"时间 (s)": times}, {"时间 (s)": times}
    for record in data["muscles"]["bundles"]:
        mm, label = record["mm"], record["name"]
        ref, lo, hi = record["neutral"], record["low"], record["high"]
        lengths[label] = mm
        delta = None
        if ref is not None:
            delta = (np.asarray(mm, dtype=float) - ref) * 100 / ref
            changes[label] = delta
        summary.append({
            "肌肉与分束": label, "模型路径名": record["key"], "区域": record["region"], "肌群": record["group"],
            "侧别": "左" if record["side"] == "l" else "右", "中立位长度 (mm)": ref,
            "最短 (mm)": mm[lo], "最短时刻 (s)": times[lo], "最长 (mm)": mm[hi], "最长时刻 (s)": times[hi],
            "长度范围 (mm)": mm[hi] - mm[lo],
            "相对中立位最小变化 (%)": delta[lo] if delta is not None else None,
            "相对中立位最大变化 (%)": delta[hi] if delta is not None else None,
            "有效帧": record["count"], "总帧数": len(times),
            "来源": "辅助路径" if record["key"].startswith("ext_") else "主模型",
        })
    yield "肌肉长度摘要", pd.DataFrame(summary)
    yield "逐帧肌肉长度(mm)", pd.DataFrame(lengths)
    if len(changes) > 1:
        yield "相对中立位变化(%)", pd.DataFrame(changes)
