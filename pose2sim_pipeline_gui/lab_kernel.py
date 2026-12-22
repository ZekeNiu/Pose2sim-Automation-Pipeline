"""Optional local accelerators for full-resolution display operations."""
from __future__ import annotations

import ctypes
from pathlib import Path
import sys
import numpy as np


def _load():
    path = Path(__file__).with_name("motionlab_geometry.dll")
    if sys.platform != "win32" or not path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(path.resolve()))
        vector = np.ctypeslib.ndpointer(dtype=np.float32, ndim=2, flags="C_CONTIGUOUS")
        integer = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
        scalar = np.ctypeslib.ndpointer(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
        lib.surface_v1.argtypes = [ctypes.c_int, ctypes.c_int, vector, vector, integer]
        lib.surface_v1.restype = ctypes.c_int
        lib.pose_v1.argtypes = [ctypes.c_int]+[vector]*5
        lib.pose_v1.restype = None
        doubles = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        lib.envelope_v2.argtypes = [ctypes.c_int]*4 + [
            vector, integer, integer, vector, scalar, integer, doubles, ctypes.c_float, integer, integer, scalar]
        lib.envelope_v2.restype = ctypes.c_int
        return lib
    except (OSError, AttributeError):
        return None


_library = _load()


def pose(q, x, normals):
    if (_library is None or q.shape != (len(x), 8) or x.shape != (len(x), 3)
            or normals.shape != x.shape or any(a.dtype != np.float32 or not a.flags.c_contiguous
                                               for a in (q, x, normals))):
        return None
    result, directions = np.empty_like(x), np.empty_like(normals)
    _library.pose_v1(len(x), q, x, normals, result, directions)
    return result, directions


def envelope(group, p):
    if (_library is None or p.shape != (len(p), 3) or not p.flags.writeable or not p.flags.c_contiguous
            or p.dtype != np.float32 or group.mobility.shape != (len(p),)
            or group.parts.shape != (len(group.volumes), 4)
            or group.faces.shape != (len(group.faces), 3)
            or group.edges.shape != (len(group.limits), 2) or group.edges.shape != group.limits.shape
            or group.incident.indptr.shape != (len(p)+1,)
            or group.incident.indices.shape != (2*len(group.edges),)
            or group.shortest.shape != (len(p),)):
        return False
    code = _library.envelope_v2(len(p), len(group.faces), len(group.edges), len(group.parts), p,
                                group.faces.ravel(), group.edges.ravel(), group.limits, group.mobility,
                                group.parts.ravel(), group.volumes, group.scale,
                                group.incident.indptr, group.incident.indices, group.shortest)
    if code == -1:
        return False
    if code:
        raise ValueError("组织边界不一致。")
    return True


def surface(p, normals, faces):
    if (_library is None or p.shape != (len(p), 3) or normals.shape != p.shape
            or faces.shape != (len(faces), 3) or not normals.flags.writeable
            or any(a.dtype != np.float32 or not a.flags.c_contiguous for a in (p, normals))
            or faces.dtype != np.int32 or not faces.flags.c_contiguous):
        return False
    status = _library.surface_v1(len(p), len(faces), p, normals, faces.ravel())
    if status == -1:
        return False
    if status:
        raise ValueError("肌肉控制网格包含无效索引。")
    return True
