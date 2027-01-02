"""Per-take optical state. Only calibrated dimensions and anonymised identities are portable."""
from __future__ import annotations

import hashlib
import json
import time

from . import paths
from .capture_store import _save
from .realtime_calibration_core import difference, profile


def _file(project, take):
    if not take or not take.isalnum():
        raise ValueError("采集标识不完整。")
    return paths.workspace_path(project / "source/recording_calibration" / f"{take}.geometry.json")


class GeometryLog:
    """Remember transitions, including recovery. Never write video or credentials."""
    def __init__(self, project, capture, trial, snapshot, *, names=None):
        self.path = _file(project, capture)
        self.path.parent.mkdir(exist_ok=True, parents=True)
        self.start = time.perf_counter()
        self.active = {}
        self.names = tuple(names or snapshot)
        self.data = dict(capture=capture, trial=trial, profiles={}, events=[], state="open")
        self.observe(snapshot)
        _save(self.path, self.data)

    def _mark(self, name, reason, kind="geometry"):
        if self.active.get(name, "") == reason:
            return
        self.active[name] = reason
        self.data["events"].append(dict(camera=name, reason=reason, kind=kind if reason else "recovered",
                                        time_s=time.perf_counter()-self.start))

    def observe(self, snapshot):
        for name in self.names:
            view = snapshot.get(name)
            if not view or view.get("stale") or view.get("image") is None:
                self._mark(name, "缺少当前预览", "preview")
                continue
            try:
                current = profile(view)
                baseline = self.data["profiles"].setdefault(name, current)
                issue = difference(baseline, current)
            except (ValueError, TypeError, KeyError) as exc:
                issue = str(exc)
            self._mark(name, issue)

    def changed(self):
        self._mark("*", "录制中更换或停用了标定")

    def finish(self):
        self.data["state"] = "closed"
        _save(self.path, self.data)


def capture_geometry(project, record=None):
    """Resolve the exact take, or its immutable copy on an aligned trial."""
    if not record:
        from .analysis_time import capture_record, MAP
        if not (project / "source").is_dir():
            return {}
        path = paths.workspace_path(project / MAP)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")).get("capture_geometry", {})
        record = capture_record(project)
    if not record:
        return {}
    take, trial = record["capture"], record["trial_id"]
    path = _file(project, take)
    expected = {f"cam{n:02d}": hashlib.sha256(d.encode()).hexdigest() for d, n in record["cameras"].items()}
    result = dict(capture=take, trial=trial, devices=expected)
    if path.exists():
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (doc.get("capture"), doc.get("trial")) != (take, trial):
            raise ValueError("拍摄时的相机记录不属于这个试次。")
        if any(p.get("device") != expected.get(k) for k, p in doc["profiles"].items()):
            raise ValueError("拍摄设备与机位记录冲突。")
        result.update(profiles=doc["profiles"], events=doc["events"], state=doc["state"])
    return result


class IncompatibleGeometry(ValueError):
    """A spatial conflict does not prevent a new time alignment."""


def check_import(old, actual, *, only_lens=False, resize=False):
    """Missing legacy observations require the existing visual review, never infer identity from size."""
    if not actual:
        return
    changes = [item for item in actual.get("events", []) if item.get("kind") not in ("preview", "recovered")]
    if not only_lens and (changes or actual.get("state") == "open"):
        raise IncompatibleGeometry("录制期间机位或成像状态变化，或记录未结束。请核对受影响的时段，不能整段沿用外参。")
    for name, before in old.get("profiles", {}).items():
        if not before.get("device"):
            continue
        if actual.get("devices") and actual["devices"].get(name) != before["device"]:
            raise IncompatibleGeometry(f"{name}　拍摄设备与标定不符，请重新选择参数。")
        current = actual.get("profiles", {}).get(name)
        if current:
            if resize:
                before = dict(before, size=current["size"])
            issue = difference(before, current, only_lens=only_lens, allow_reconnect=True)
            if issue:
                raise IncompatibleGeometry(f"{name}　{issue}")
