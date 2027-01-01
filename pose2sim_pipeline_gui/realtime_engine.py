"""Bounded causal matching and crash-isolated pose inference."""

from __future__ import annotations

from collections import deque
import math
import multiprocessing as mp
from multiprocessing.shared_memory import SharedMemory
import time

import numpy as np


class Timeline:
    """Match real observations only. Never infer a camera clock from network arrival."""

    def __init__(self, tolerance=0.020):
        self.buffers = {}
        self.used = {}
        self.tolerance = tolerance
        self.generation = 0
        self.skipped = 0

    def add(self, name, frame):
        buf = self.buffers.setdefault(name, deque(maxlen=6))
        if buf and buf[-1].key == frame.key:
            return False
        if buf and (
            frame.segment != buf[-1].segment or frame.stamp <= buf[-1].stamp or frame.index <= buf[-1].index
        ):
            buf.clear()
            self.used.pop(name, None)
            self.generation += 1
        if len(buf) == buf.maxlen and buf[0].index > self.used.get(name, -1):
            self.skipped += 1
        buf.append(frame)
        return True

    def select(self, now, calibrated, reference):
        fresh = {
            k: [f for f in q if f.index > self.used.get(k, -1) and 0 <= now - f.received <= 0.20]
            for k, q in self.buffers.items()
        }
        latest = {k: v[-1] for k, v in fresh.items() if v}
        if not latest:
            return {}, set()
        choices = {
            k: [
                f
                for f in fresh[k]
                if f.margin <= self.tolerance and ("manual_offset_s" in f.meta or -0.005 <= now - f.stamp <= 0.20)
            ]
            for k in latest
            if k in calibrated
        }
        # Select a mutually compatible set, preferring larger, newer groups.
        best, rank = {}, (1, -1.0, -math.inf)
        for name, seq in choices.items():
            for anchor in reversed(seq):
                group = {name: anchor}
                for k, options in choices.items():
                    if k == name or not options:
                        continue
                    for f in sorted(options, key=lambda f: abs(f.stamp - anchor.stamp) + f.margin):
                        if all(
                            abs(f.stamp - g.stamp) + f.margin + g.margin <= self.tolerance for g in group.values()
                        ):
                            group[k] = f
                            break
                if len(group) < 2:
                    continue
                ticks = [f.stamp for f in group.values()]
                score = (len(group), min(ticks), -(max(ticks) - min(ticks)))
                if score > rank:
                    best, rank = group, score
        latest.update(best)
        for k, frame in latest.items():
            self.used[k] = frame.index
        return latest, set(best)


def _worker(pipe, options):
    held = {}
    try:
        from .acceleration import enable_cuda

        if options["device"] != "cpu":
            enable_cuda()
        from .realtime_vision import Vision

        model = Vision(**options, log=lambda *_: None)
        epoch = None
        try:
            pipe.send(("ready", None))
            while True:
                task = pipe.recv()
                if task is None:
                    return
                frames, params, token = task
                if epoch is not None and epoch != token:
                    model.reset()
                epoch = token
                inputs = {}
                for key, (name, shape) in frames.items():
                    if key not in held or held[key].name != name:
                        if key in held:
                            held.pop(key).close()
                        held[key] = SharedMemory(name=name)
                    inputs[key] = np.ndarray(shape, np.uint8, buffer=held[key].buf)
                start = time.perf_counter()
                result = model.process(images=inputs, **params)
                result["compute_ms"] = (time.perf_counter() - start) * 1000
                pipe.send(("result", result))
        finally:
            model.close()
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(("error", str(exc)[:320] or type(exc).__name__))
    finally:
        for mem in held.values():
            mem.close()
        pipe.close()


class Inference:
    """One outstanding job. The next submit uses fresh frames, never an unbounded pending queue."""

    def __init__(self, mode, quality, device):
        self.options = dict(mode=mode, quality=quality, device=device)
        context = mp.get_context("spawn")
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=_worker, args=(child, self.options), daemon=True)
        self.buffers = {}
        self.pending = None
        self.ready = False
        self.created = time.perf_counter()
        self.process.start()
        child.close()

    def submit(self, frames, cameras, reference, scale, token, vertical=False):
        if not self.ready or self.pending is not None:
            return
        descriptors = {}
        for name, frame in frames.items():
            image = frame.image
            old = self.buffers.get(name)
            if old is None or old.size < image.nbytes:
                if old is not None:
                    old.close()
                    old.unlink()
                self.buffers[name] = SharedMemory(create=True, size=image.nbytes)
            buf = self.buffers[name]
            np.copyto(np.ndarray(image.shape, np.uint8, buffer=buf.buf), image)
            descriptors[name] = (buf.name, image.shape)
        params = dict(
            times={k: f.stamp for k, f in frames.items()},
            indices={k: f.index for k, f in frames.items()},
            cameras=cameras,
            reference=reference,
            scale=scale,
            vertical=vertical,
            trusted_time={
                k
                for k, f in frames.items()
                if f.meta.get("timeSource") in ("host_receive", "sensor_realtime", "sensor_local", "video_pts")
            },
        )
        self.pending = frames, token, time.perf_counter()
        self.pipe.send((descriptors, params, token))

    def poll(self):
        if self.pipe.poll():
            try:
                kind, data = self.pipe.recv()
            except EOFError:
                raise RuntimeError("识别进程已退出，可重新开启骨架。") from None
            if kind == "error":
                raise RuntimeError(data)
            if kind == "ready":
                self.ready = True
            elif kind == "result":
                frames, token, start = self.pending
                self.pending = None
                data["processing_ms"] = (time.perf_counter() - start) * 1000
                return frames, token, data
        if not self.process.is_alive():
            raise RuntimeError("识别进程已退出，可重新开启骨架。")
        if self.pending and time.perf_counter() - self.pending[2] > 15:
            raise RuntimeError("识别长时间无响应，请尝试快速模式。")
        if not self.ready and time.perf_counter() - self.created > 60:
            raise RuntimeError("识别模型启动超时，请检查运行环境。")

    def close(self):
        try:
            if self.process.is_alive():
                try:
                    self.pipe.send(None)
                except (OSError, BrokenPipeError):
                    pass
                self.process.join(1.5)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(2)
        finally:
            self.pipe.close()
            for mem in self.buffers.values():
                mem.close()
                mem.unlink()
            self.buffers.clear()
