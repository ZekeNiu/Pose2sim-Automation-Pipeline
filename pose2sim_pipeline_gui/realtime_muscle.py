"""Latest-only communication with the optional isolated muscle display worker."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import struct
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np

from . import paths

MAX_AGE = .25


def request(pose):
    # Do not transmit images, metadata, coordinates in the room, or biometrics.
    orient = np.stack((pose.view[2], pose.view[1], -pose.view[0]))
    axes = {k: (orient @ (m[:, :3] / np.linalg.norm(m[:, :3], axis=0))).tolist()
            for k, m in pose.matrices.items()}
    root = orient @ (pose.matrices["pelvis"][:, 3]-pose.center)/pose.size
    return dict(axes=axes, root=(root+[0., .90, 0.]).tolist())


def send(pipe, arrays):
    # Only contiguous local float/int arrays. No pickle, model paths or executable payload.
    parts = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
    header = json.dumps({k: (a.dtype.str, a.shape) for k, a in parts.items()}).encode()
    pipe.write(struct.pack("<I", len(header)))
    pipe.write(header)
    for array in parts.values():
        pipe.write(memoryview(array).cast("B"))
    pipe.flush()


def receive(pipe):
    raw = pipe.read(4)
    if len(raw) != 4:
        raise EOFError
    count, = struct.unpack("<I", raw)
    if not 2 <= count <= 16384:
        raise ValueError("无效模型消息。")
    parts = json.loads(pipe.read(count))
    result = {}
    for name, (dtype, shape) in parts.items():
        if dtype not in ("<i4", "<f4") or len(shape) > 3 or not all(0 < x < 2_000_000 for x in shape):
            raise ValueError("网格格式不符。")
        size = int(np.prod(shape)) * 4
        if not 0 < size < 32_000_000:
            raise ValueError("网格过大。")
        result[name] = np.frombuffer(pipe.read(size), dtype=dtype).reshape(shape)
    return result


def _validate_mesh(data):
    """Bound every array/index used by the native GL client pointers."""
    vertices, normals, material = data["vertices"], data["normals"], data["material"]
    if (vertices.shape[1:] != (3, 3) or normals.shape != vertices.shape or material.shape[1:] != (4,)
            or any(a.dtype != np.float32 for a in (vertices, normals, material))):
        raise ValueError("无效的解剖网格。")
    for key in ("bellies", "tendons"):
        faces = data[key]
        if (faces.dtype != np.int32 or faces.shape[1:] != (3,) or
                faces.min() < 0 or faces.max() >= len(material)):
            raise ValueError("无效的肌肉面索引。")
    runs = data["runs"]
    if (runs.dtype != np.int32 or runs.shape[1:] != (3,) or runs.min() < 0
            or np.max(runs[:, 1:].astype("i8").sum(axis=1)) > vertices.size // 3):
        raise ValueError("骨骼网格范围错误。")


def _validate_frame(geometry, data):
    if not data:
        return
    if (data["poses"].shape[1:] != (3, 4) or geometry["runs"][:,0].max() >= len(data["poses"])
            or any(data[key].shape != (len(geometry["material"]),3) for key in ("points", "directions"))
            or any(a.dtype != np.float32 for a in data.values())):
        raise ValueError("肌肉与骨骼姿态不匹配。")


@dataclass(frozen=True)
class Ticket:
    epoch: int
    serial: int
    stamp: float
    pose: object
    replay: bool


class Worker(threading.Thread):
    """The GUI thread never waits for OpenSim, vertex transfer or process termination."""

    def __init__(self):
        super().__init__(daemon=True, name="MotionLab muscle display")
        self.cv = threading.Condition()
        self.stopped = False
        self.pending = self.output = self.geometry = self.process = None
        self.failed = False
        self.started_at = time.monotonic()
        self.busy_since = None

    def submit(self, ticket):
        with self.cv:
            self.pending = ticket
            self.cv.notify()

    def take(self):
        with self.cv:
            value, self.output = self.output, None
            return value

    def close(self, *_):
        with self.cv:
            self.stopped = True
            self.pending = self.output = None
            self.cv.notify()
            process = self.process
        if process is not None and process.poll() is None:
            try:
                process.kill()
            except OSError:
                pass

    def run(self):
        env = dict(os.environ, PYTHONPATH=str(paths.CODE_ROOT), PYTHONUTF8="1",
                   OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
        command = [str(paths.SPORTS3D_PYTHON), "-B", "-m", "pose2sim_pipeline_gui.realtime_muscle_solver"]
        try:
            with TemporaryDirectory(prefix="MotionLab-muscle-") as temp, subprocess.Popen(
                command, cwd=temp, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as process:
                with self.cv:
                    self.process = process
                try:
                    if self.stopped:
                        return
                    geometry = receive(process.stdout)
                    _validate_mesh(geometry)
                    self.geometry = geometry
                    while True:
                        with self.cv:
                            while not self.stopped and self.pending is None:
                                self.cv.wait()
                            if self.stopped:
                                return
                            ticket, self.pending = self.pending, None
                        now = time.monotonic()
                        if not ticket.replay and now-ticket.stamp > MAX_AGE:
                            continue
                        self.busy_since = now
                        message = json.dumps(request(ticket.pose), allow_nan=False)
                        process.stdin.write(message.encode() + b"\n")
                        process.stdin.flush()
                        result = receive(process.stdout)
                        _validate_frame(self.geometry, result)
                        self.busy_since = None
                        with self.cv:
                            self.output = (ticket, result)
                finally:
                    if process.poll() is None:
                        process.kill()
        except (OSError, EOFError, ValueError, RuntimeError, TypeError, KeyError, IndexError):
            self.failed = True


class Queue:
    """Keep the complete bones and muscles of one observation together, never two different ages."""

    def __init__(self, replay=False):
        self.replay = replay
        self.reset()

    def reset(self):
        self.track = self.ticket = self.pair = None
        self.candidate = None
        self.retry_after = 0.
        self.slow = self.invalid = False
        self.stable = 0
        self.epoch = getattr(self, "epoch", 0) + 1
        self.serial = 0
        self.playing = False

    def observe(self, pose, now, playing=False, jumped=False):
        if pose is None or len(pose.matrices) != 15:
            self.reset()
            return None
        if self.track is not pose.view or jumped or (self.replay and not playing):
            self.reset()
        self.track = pose.view
        self.playing = playing
        self.stable += 1
        self.serial += 1
        self.ticket = Ticket(self.epoch, self.serial, now, pose, self.replay)
        if self.stable >= 3 or (self.replay and not playing):
            return self.ticket
        return None

    def matches(self, ticket, now):
        if ticket.epoch != self.epoch or self.ticket is None:
            return False
        if self.replay and ticket.serial == self.ticket.serial:
            return True
        if self.replay and not self.playing:
            return False
        return 0 <= now-ticket.stamp <= MAX_AGE

    def poll(self, worker, now):
        if self.pair and not self.matches(self.pair[0], now):
            self.pair = None
            self.slow = True
            self.retry_after = now + .8
        ready = worker.take()
        if ready is not None:
            ticket, frame = ready
            if ticket.epoch != self.epoch:
                return self.pair
            if not self.matches(ticket, now):
                self.slow = True
                self.candidate = None
            elif not frame:
                self.invalid = True
                self.candidate = self.pair = None
            else:
                # A slow worker must not alternate the whole body on and off
                # each frame. Confirm overlap before switching the layer on.
                paused = self.replay and not self.playing
                overlap = self.candidate is not None and self.matches(self.candidate, now)
                if paused or (overlap and now >= self.retry_after):
                    self.pair = ticket, worker.geometry, frame
                    self.slow = self.invalid = False
                elif self.candidate is not None:
                    self.slow = True
                self.candidate = ticket
        return self.pair
