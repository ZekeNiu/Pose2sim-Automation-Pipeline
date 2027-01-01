"""Portable, non-destructive real-time measurements. No video is stored in the motion journal."""

from __future__ import annotations

from bisect import bisect_right
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import queue
import threading
import time

import numpy as np

from . import __version__, paths, trial_recordings
from .capture_store import _save


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class MotionJournal:
    """Single writer; surface slow/failing storage instead of blocking the UI or recorder."""

    def __init__(self, w, capture, sources, calibration, options, raw, *, revision=None):
        self.root = paths.workspace_path(w.project_dir / "source/realtime" / capture)
        self.root.mkdir(parents=True, exist_ok=False)
        self.origin = time.perf_counter()
        self.meta = clean(
            dict(
                version=1,
                software=__version__,
                trial=trial_recordings.read_sheet(w.project_dir).trial_id,
                capture=capture,
                sources=sources,
                calibration=calibration,
                options=options,
                raw=raw,
                started=datetime.now().astimezone().isoformat(),
                state="open",
                host_origin_s=self.origin,
                revision=revision,
            )
        )
        _save(self.root / "session.json", self.meta)
        self.queue = queue.Queue(128)
        self.done = threading.Event()
        self.error = ""
        self.count = self.skipped = 0
        self.interruptions = []
        self.thread = threading.Thread(target=self._write, name="MotionLab measurements")
        self.thread.start()

    def add(self, result, frames, reference, evidence, display_time=None):
        if self.done.is_set() or self.error:
            return
        t = result.get("time_s") or (
            frames[reference].stamp if reference in frames else max(f.stamp for f in frames.values())
        )
        if t < self.origin:
            return
        item = dict(
            t=t - self.origin,
            reference=reference,
            frames={k: f.evidence() for k, f in frames.items()},
            result=result,
            calibration=evidence,
            enqueued_s=(display_time or time.perf_counter()) - self.origin,
        )
        try:
            self.queue.put_nowait(item)
        except queue.Full:
            self.skipped += 1
            self.error = "写入跟不上计算，运动数据已中断。请检查磁盘，原片仍单独保存。"

    def _write(self):
        try:
            with (self.root / "samples.jsonl").open("x", encoding="utf-8") as out:
                last = time.perf_counter()
                while not self.done.is_set() or not self.queue.empty():
                    try:
                        data = self.queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    out.write(
                        json.dumps(clean(data), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
                    )
                    self.count += 1
                    if time.perf_counter() - last > 1:
                        out.flush()
                        os.fsync(out.fileno())
                        last = time.perf_counter()
                out.flush()
                os.fsync(out.fileno())
        except Exception as exc:
            self.error = f"运动数据写入中断，请检查空间和权限。{exc}"
        try:
            self.meta.update(
                ended=datetime.now().astimezone().isoformat(),
                samples=self.count,
                state="partial" if self.interruptions or self.error or not self.count else "closed",
                interruptions=self.interruptions,
                error=self.error or ("" if self.count else "没有收到识别结果"),
                skipped=self.skipped,
            )
            _save(self.root / "session.json", self.meta)
        except (OSError, ValueError) as exc:
            self.error = f"运动记录未正常结束，已保留写入的部分。{exc}"

    def stop(self):
        self.done.set()

    def finish(self):
        self.stop()
        self.thread.join()
        return self.error or self.meta.get("error", "")


def records(root):
    return sorted(paths.workspace_path(Path(root) / "source/realtime").glob("*/session.json"), reverse=True)


class Measurement:
    """Index timestamps, read large point arrays on demand instead of loading all frames."""

    def __init__(self, session):
        self.root = paths.workspace_path(Path(session).parent)
        self.meta = json.loads(paths.workspace_path(self.root / "session.json").read_bytes())
        if self.meta.get("version") != 1 or self.meta["capture"] != self.root.name:
            raise ValueError("运动数据版本或记录编号不符。")
        self.file = paths.workspace_path(self.root / "samples.jsonl")
        self.offsets, self.times, self.data = [], [], []
        self.breaks = set()
        self.partial = self.meta.get("state") != "closed"
        with self.file.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    self.partial = True
                    break
                row = json.loads(line)
                t, res = row["t"], row["result"]
                if not math.isfinite(t):
                    raise ValueError("运动记录时间无效。")
                self.offsets.append(offset)
                # Keep recorded times intact even if a clock discontinuity requires a new display segment.
                self.times.append(max(t, self.times[-1]) if self.times else t)
                if res.get("quality", {}).get("segment_changed"):
                    self.breaks.add(len(self.data))
                self.data.append((t, res["space"], res["metrics"], row["reference"]))
        if not self.times:
            raise ValueError(self.meta.get("error") or "尚无有效运动记录。")
        if len(self.times) != self.meta.get("samples"):
            self.partial = True

    def at(self, index):
        with self.file.open("rb") as stream:
            stream.seek(self.offsets[index])
            return json.loads(stream.readline())

    def nearest(self, stamp):
        return max(0, bisect_right(self.times, stamp) - 1)

    def export(self, target, definitions):
        keys = sorted({k for _, _, values, _ in self.data for k in values})
        with Path(target).open("x", encoding="utf-8-sig", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(
                [
                    "试次",
                    "采集编号",
                    "相对时间 (s)",
                    "空间",
                    "参考机位",
                    "来源帧",
                    "算法版本",
                    "标定版本",
                    *[f"{definitions.get(k, (k, ''))[0]} ({definitions.get(k, (k, ''))[1]}) [{k}]" for k in keys],
                ]
            )
            for idx, (t, space, values, ref) in enumerate(self.data):
                r = self.at(idx)
                writer.writerow(
                    [
                        self.meta["trial"],
                        self.meta["capture"],
                        t,
                        space,
                        ref,
                        json.dumps({k: f["index"] for k, f in r["frames"].items()}),
                        self.meta["software"],
                        r.get("calibration", ""),
                        *[values.get(k) for k in keys],
                    ]
                )
