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
        lib.blend_v1.argtypes = [ctypes.c_int]*4 + [integer, integer, scalar, vector, vector]
        lib.blend_v1.restype = ctypes.c_int
        lib.interpolate_v1.argtypes = [ctypes.c_int]*4 + [scalar, vector, vector]
        lib.interpolate_v1.restype = None
        return lib
    except (OSError, AttributeError):
        return None


_library = _load()


def blend(weights, values):
    """CSR times three-component shifts or eight-component dual quaternions."""
    if (_library is None or getattr(weights, "format", None) != "csr"
            or values.ndim != 2 or values.shape[1] not in (3, 8)
            or weights.shape[1] != len(values) or weights.indptr.shape != (weights.shape[0]+1,)
            or weights.indices.shape != weights.data.shape
            or not all(a.dtype == dtype and a.flags.c_contiguous for a, dtype in
                       ((values, "f4"), (weights.data, "f4"), (weights.indptr, "i4"), (weights.indices, "i4")))):
        return weights @ values
    result = np.empty((weights.shape[0], values.shape[1]), dtype="f4")
    if _library.blend_v1(*weights.shape, len(weights.data), values.shape[1], weights.indptr,
                         weights.indices, weights.data, values, result):
        raise ValueError("肌肉权重索引无效。")
    return result


def interpolate(field, coords):
    """Linear sampling, with zero displacement outside the registered bone field."""
    if (_library is None or field.ndim != 4 or field.shape[0] != 3 or min(field.shape) < 2
            or coords.shape != (len(coords), 3)
            or any(a.dtype != np.float32 or not a.flags.c_contiguous for a in (field, coords))):
        from scipy.ndimage import map_coordinates
        return np.column_stack([map_coordinates(axis, coords.T, order=1) for axis in field])
    out = np.empty_like(coords)
    _library.interpolate_v1(len(coords), *field.shape[1:], field.ravel(), coords, out)
    return out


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
