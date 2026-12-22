"""Disposable local cache of the OpenSim worker's unmodified anatomy arrays."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import prod
import os
from pathlib import Path
import sys
import tempfile
from threading import Lock
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile, ZIP_STORED

import numpy as np

from . import paths


_MAX = 64 * 1024 * 1024
_MAGIC = b"MotionLab-anatomy-1\0"
CONTROL_MAGIC = b"MotionLab-controls-1\0"
_PUBLISH = Lock()
_FAILURES = (OSError, ValueError, TypeError, EOFError, MemoryError, OverflowError, BadZipFile,
             ET.ParseError, RuntimeError, KeyError, IndexError, AttributeError)


def compatible(data, source, times):
    """Only reuse the complete export schema, including its original path bounds."""
    from .lab_anatomy import available
    try:
        if (not data or data["anatomy_version"].shape != () or data["anatomy_source"].shape != (3,)
                or tuple(data["anatomy_source"][1:]) != source or data["times"].ndim != 1
                or not np.array_equal(data["times"], times)):
            return False
        text = {"anatomy_version", "anatomy_source", "anatomy_keys", "anatomy_elbow_source",
                "rig_names", "bone_joint_names"}
        for key, array in data.items():
            kind = "U" if key in text else "i" if key in ("anatomy_bounds", "anatomy_neutral_bounds") else "f"
            if array.dtype.kind != kind:
                return False
        for key in ("anatomy_keys", "rig_names", "bone_joint_names"):
            names = data[key]
            if names.ndim != 1 or not all(names) or len(set(names)) != len(names):
                return False
        if not available(data):
            return False
        # A model can supply no elbow extension or only a subset of the six paths.
        if any(key.startswith("ext_") for key in data["anatomy_keys"]):
            from .lab_extensions import ARM26_HASH, ULNA_HASH
            if not np.array_equal(data["anatomy_elbow_source"], [ARM26_HASH, ULNA_HASH]):
                return False
        n, b, t = len(data["anatomy_keys"]), len(data["rig_names"]), len(times)
        for key, shape in (
            ("anatomy_keys", (n,)), ("anatomy_length_mm", (n, t)), ("anatomy_neutral_length_mm", (n,)),
            ("rig_names", (b,)), ("rig_bounds", (b, 2, 3)), ("rig_moves", (t, b, 3, 4)),
            ("rig_neutral", (b, 3, 4)), ("rig_condyles", (2, 2)),
            ("bone_joint_centers", (len(data["bone_joint_names"]), 3)),
        ):
            if data[key].shape != shape:
                return False
        for prefix, shape in (("anatomy_", (n, t, 2)), ("anatomy_neutral_", (n, 2))):
            points, bounds = data[prefix + "points"], data[prefix + "bounds"]
            if points.shape[1:] != (3,) or bounds.shape != shape:
                return False
            pairs = bounds.reshape(-1, 2)
            if (pairs[0, 0] != 0 or pairs[-1, 1] != len(points) or np.any(pairs[:, 0] > pairs[:, 1])
                    or not np.array_equal(pairs[:-1, 1], pairs[1:, 0])):
                return False
        if any(data[k].shape[1:] != (3,) for k in ("rig_chest", "rig_ribs")):
            return False
        # Missing lengths and wrapping disagreements may be NaN/Inf. Actual
        # stations and transforms must remain finite, including neutral poses.
        return all(np.isfinite(data[k]).all() for k in (
            "times", "anatomy_points", "anatomy_neutral_points", "bone_joint_centers",
            "rig_bounds", "rig_moves", "rig_neutral", "rig_condyles", "rig_chest", "rig_ribs",
        ))
    except _FAILURES:
        return False


def _unpack(raw):
    # Accept only the plain, numeric/string NPY members written by np.savez.
    # Check the declared allocation size before asking numpy to load a member.
    from numpy.lib import format
    with ZipFile(BytesIO(raw)) as archive:
        members = archive.infolist()
        if (len(members) > 48 or sum(e.file_size for e in members) > _MAX
                or len(archive.namelist()) != len(set(archive.namelist()))):
            return None
        for entry in members:
            if entry.compress_type != ZIP_STORED or not entry.filename.endswith(".npy"):
                return None
            with archive.open(entry) as handle:
                if format.read_magic(handle) != (1, 0):
                    return None
                shape, _, dtype = format.read_array_header_1_0(handle)
                if (dtype.kind not in "ifU" or not dtype.itemsize or len(shape) > 4
                        or any(n < 0 or n > _MAX for n in shape)
                        or prod(shape) * dtype.itemsize != entry.file_size - handle.tell()):
                    return None
    with np.load(BytesIO(raw), allow_pickle=False) as arrays:
        return dict(arrays)


def _inputs(model, home):
    # The packaged launcher embeds the SHA-256 of the entire runtime archive.
    # Include the actual exporter and the same mesh overrides as lab_osim._frames.
    yield home / "MotionLab.exe"
    for name in ("__init__", "mot", "lab_osim", "lab_anatomy", "lab_extensions", "lab_anatomy_cache"):
        yield Path(__file__).with_name(name + ".py")
    lib = home / "runtime/Lib"
    yield lib / "opensim/version.py"
    yield lib / "opensim/osimSimulation.dll"
    template = lib / "site-packages/Pose2Sim/OpenSim_Setup/Geometry"
    folders = (model.parent / "Geometry", model.parent, template)
    tree = ET.parse(model)
    if tree.find(".//*[@file]") is not None:
        raise ValueError("External model component")
    meshes = {Path(e.text).name for e in tree.iter("mesh_file") if e.text}
    meshes.update(("ulna_rv.vtp", "ulna_lv.vtp"))
    for name in sorted(meshes):
        mesh = next((d / name for d in folders if (d / name).is_file()), None)
        if not mesh or mesh.suffix.lower() != ".vtp":
            raise ValueError("Unknown geometry dependency")
        yield mesh


@dataclass(frozen=True)
class Cache:
    folder: Path
    key: bytes

    @property
    def slots(self):
        return (self.folder / "tracks-0.bin", self.folder / "tracks-1.bin")

    def _target(self):
        # Replace a broken entry for this exact export before evicting another.
        candidates = []
        for slot in self.slots:
            if slot.resolve() != slot:
                continue
            if not slot.exists():
                candidates.append((-1, slot))
            elif slot.is_file():
                with slot.open("rb") as stream:
                    header = stream.read(len(self.key))
                if header == self.key:
                    return slot
                if any(self.key.startswith(tag) and header.startswith(tag)
                       for tag in (_MAGIC, CONTROL_MAGIC)):
                    candidates.append((slot.stat().st_mtime_ns, slot))
        return min(candidates)[1] if candidates else None

    def read(self):
        for slot in self.slots:
            try:
                if slot.resolve() != slot or not slot.is_file() or slot.stat().st_size > _MAX:
                    continue
                with slot.open("rb") as stream:
                    if stream.read(len(self.key)) != self.key:
                        continue
                    digest = stream.read(32)
                    raw = stream.read(_MAX + 1)
                if len(raw) > _MAX:
                    continue
                if sha256(self.key + sha256(raw).digest()).digest() != digest:
                    continue
                return _unpack(raw)
            except _FAILURES:
                continue
        return None

    def write(self, arrays):
        # Keep each worker's staging file private. A crashed writer must not
        # block future exports or require deletion of an unknown file.
        try:
            if (any(a.dtype.hasobject for a in arrays.values())
                    or sum(a.nbytes for a in arrays.values()) > _MAX):
                return
            self.folder.mkdir(parents=True, exist_ok=True)
            if self.folder.resolve() != self.folder:
                return
            stage = None
            try:
                with tempfile.NamedTemporaryFile(dir=self.folder, prefix="tracks-", suffix=".part",
                                                 delete=False) as handle:
                    stage = Path(handle.name)
                    buf = BytesIO()
                    np.savez(buf, **arrays)
                    raw = buf.getvalue()
                    if len(raw) + len(self.key) + 32 > _MAX:
                        return
                    handle.write(self.key)
                    handle.write(sha256(self.key + sha256(raw).digest()).digest())
                    handle.write(raw)
                with _PUBLISH:
                    slot = self._target()
                    if slot is None:
                        return
                    os.replace(stage, slot)
                    stage = None
            finally:
                if stage is not None:
                    stage.unlink(missing_ok=True)
        except _FAILURES:
            pass


def identify(path, model, source):
    """Skip unverified environments and trials outside the current workspace."""
    if sys.platform != "win32" or not model or not os.getenv("POSE2SIM_INSTALL_ROOT"):
        return None
    try:
        home = Path(os.environ["POSE2SIM_INSTALL_ROOT"]).resolve()
        root = paths.WORKSPACE_ROOT
        folder = root / ".lab/anatomy"
        if (paths.SPORTS3D_PYTHON.resolve() != home / "runtime/python.exe"
                or Path(sys.executable).resolve().parent != home / "runtime"
                or not path.resolve().is_relative_to(root) or not model.resolve().is_relative_to(root)
                or folder.resolve() != folder):
            return None
        digest = sha256(repr((path.resolve(), model.resolve(), source)).encode())
        for dependency in _inputs(model, home):
            digest.update(str(dependency).encode())
            digest.update(sha256(dependency.read_bytes()).digest())
        return Cache(folder, _MAGIC + digest.digest())
    except _FAILURES:
        return None
