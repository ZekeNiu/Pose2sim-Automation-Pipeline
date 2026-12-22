"""Background preparation and replay of the display-only tissue model."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path
from threading import Event

import numpy as np
from scipy.sparse import csr_matrix

from .lab_tissue import Footprints, describe, lattice, lengths
from .lab_constraints import Projector

# Micrometre offsets for the reduced controls, never the full surface.
_UNIT = np.float32(2.e-6)
_MAX_BYTES = 63*1024**2


def _worker_count(count):
    # A worker owns a full prediction and solver scratch space. Keep short
    # clips serial and leave CPU time for the visible replay and decoder.
    return max(1, min(6, (os.cpu_count() or 1)//2, count//8))


def _cache(path, source, skin):
    from .lab_anatomy_cache import identify, Cache, CONTROL_MAGIC
    from .lab_replay import paired_model
    base = identify(path, paired_model(path), source)
    if base is None:
        return None
    try:
        here = Path(__file__).parent
        digest = sha256(base.key)
        for name in ("lab_anatomy.py", "lab_atlas.py", "lab_shoulder.py", "lab_upper_routes.py", "lab_abdominal.py",
                     "lab_femur.py", "lab_foot.py", "lab_neck.py", "lab_spine.py",
                     "lab_bone_contact.py", "lab_bone_atlas.py",
                     "lab_deform.py", "lab_constraints.py",
                     "lab_tissue.py", "lab_route_guides.py", "lab_kernel.py", "lab_envelope.py", "atlas/anatomy_atlas.npz",
                     "atlas/bone_atlas.npz"):
            digest.update(sha256((here/name).read_bytes()).digest())
        native = here/"motionlab_geometry.dll"
        if native.is_file():
            digest.update(sha256(native.read_bytes()).digest())
        for key in sorted(skin.tracks):
            array = np.ascontiguousarray(skin.tracks[key])
            digest.update(repr((key, array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes())
        # The same tracks can also be replayed without a matching surface.
        # Distinguish the full registration, including fixed regions, even
        # when two configurations have the same control centroids.
        digest.update(skin.neutral.tobytes())
        digest.update(skin.controls.fixed.tobytes())
        digest.update(skin.controls.graph.location.tobytes())
        return Cache(base.folder/"controls", CONTROL_MAGIC+digest.digest())
    except (ValueError, OSError, TypeError):
        return None


def encode(delta):
    if not np.isfinite(delta).all() or np.max(np.abs(delta), initial=0.) > .064:
        raise ValueError("肌肉形变控制数据超出范围。")
    return np.rint(delta / _UNIT).astype("i2")


def valid(data, shape, scale):
    if not data or set(data) != {"delta"}:
        return False
    x = data["delta"]
    return (x.dtype == np.int16 and x.shape == shape
            and max(int(x.max(initial=0)), -int(x.min(initial=0))) <= .020*scale/_UNIT+1.)


@dataclass
class Deformation:
    tissues: dict
    graph: object
    fixed: np.ndarray
    projector: Projector | None
    transforms: np.ndarray
    moves: np.ndarray
    normals: object
    frames: np.ndarray | None = None
    reused: bool = False

    def _frame(self, index, points):
        result = self.projector.solve(index, points, self.transforms[index], self.moves[index])
        return encode(result)

    def apply(self, skin, index, points, normals, shoulder):
        if index < 0:
            index += len(self.moves)
        if shoulder and self.frames is not None and index < len(self.frames):
            value = self.frames[index]
        else:
            if self.projector is None:
                self.projector = Projector.prepare(skin, self.graph, self.tissues, Event())
            value = self._frame(index, points)
        self.normals.reconstruct(self.graph.spread, value.astype("f4")*_UNIT, points, normals)

    def precompute(self, skin, path, source, stop):
        """Called on the loader pool. A cancelled trial cannot publish a partial result."""
        if stop.is_set():
            return
        entry = _cache(path, source, skin)
        count = len(self.moves)
        # Bound both storage and start-up work on long recordings. Later
        # frames use the identical stateless solve on demand.
        limit = min(count, _MAX_BYTES//(len(self.graph.location)*6))
        shape = (limit, len(self.graph.location), 3)
        stored = entry.read() if entry else None
        if valid(stored, shape, self.graph.scale):
            # A long recording can have a valid cached prefix. Prepare
            # the remaining solver on the loader thread, before a seek
            # beyond that prefix could block the UI on bone registration.
            if limit < count and self.projector is None:
                self.projector = Projector.prepare(skin, self.graph, self.tissues, stop)
            if stop.is_set():
                return
            self.frames = stored["delta"]
            self.reused = True
            return
        if self.projector is None:
            self.projector = Projector.prepare(skin, self.graph, self.tissues, stop)
        frames = np.empty(shape, dtype="i2")
        # All registration, guide paths and fields are immutable here. Each
        # frame starts from its own prediction, with fresh XPBD multipliers.
        # Use one task per worker so cancellation cannot leave a frame queue.
        workers = _worker_count(limit)
        failed = Event()

        def fill(first):
            try:
                for i in range(first, limit, workers):
                    if stop.is_set() or failed.is_set():
                        return
                    points, _ = skin.predict(i)
                    frames[i] = self._frame(i, points)
            except Exception:
                failed.set()
                raise

        if workers == 1:
            fill(0)
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="anatomy") as pool:
                list(pool.map(fill, range(workers)))
        if not stop.is_set():
            self.frames = frames
            if limit == count:
                self.projector = None
            if entry and entry == _cache(path, source, skin):
                entry.write({"delta": frames})


class Surface:
    def __init__(self, faces, size, envelope):
        self.envelope = envelope
        self.faces = np.ascontiguousarray(faces, "i4")
        self.indices = np.ascontiguousarray(self.faces.T)
        self.incidence = csr_matrix((np.ones(faces.size, "f4"),
                                     (faces.ravel(), np.repeat(np.arange(len(faces)), 3))),
                                    shape=(size, len(faces)))

    def reconstruct(self, spread, delta, points, normals):
        from .lab_kernel import blend, surface
        points += blend(spread, delta)
        self.envelope.apply(points)
        if surface(points, normals, self.faces):
            return
        def edges(column):
            a, b, c = np.take(column, self.indices)
            return b-a, c-a
        x, u = edges(points[:, 0])
        y, v = edges(points[:, 1])
        z, w = edges(points[:, 2])
        area = self.incidence @ np.column_stack((y*w-z*v, z*u-x*w, x*v-y*u))
        norm = lengths(area)
        good = norm > 1.e-12
        np.divide(area, norm[:, None], out=normals, where=good[:, None])


def prepare(skin, ids, xyz, weights, bones, stop, defer=False):
    if stop.is_set():
        return None
    owner = np.repeat(ids, np.diff(skin.atlas["vertex_bounds"][ids]).ravel())
    tissues, tendon, fixed = describe(skin, ids, xyz, weights, bones, skin.shoulders, skin.girdle)
    from .lab_bone_contact import relieve
    relieve(skin, tissues, owner, fixed, stop)
    if stop.is_set():
        return None
    skin.footprints = Footprints.prepare(skin, tissues)
    graph = lattice(skin, tissues, owner, tendon, fixed)
    if stop.is_set():
        return None
    projector = None if defer else Projector.prepare(skin, graph, tissues, stop)
    from .lab_envelope import Envelope
    envelope = Envelope.prepare(skin, tissues, graph, tendon)
    return Deformation(tissues, graph, fixed, projector, skin.transforms, skin.tracks["rig_moves"],
                       Surface(skin.faces, len(xyz), envelope))
