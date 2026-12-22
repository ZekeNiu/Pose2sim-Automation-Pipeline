"""Local soft-tissue relief around the two registered display femurs."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates


def _interior(points, faces, shape):
    """Scan the closed atlas mesh along X, counting crossings on each YZ ray."""
    triangles = points[faces]
    low = np.ceil(triangles[:, :, 1:].min(axis=1)).astype(int)
    high = np.floor(triangles[:, :, 1:].max(axis=1)).astype(int)
    extent = high - low + 1
    count = extent.prod(axis=1)
    # Enumerate just the rays within each triangle's projected bounding box.
    row = np.repeat(np.arange(len(faces)), count)
    local = np.arange(len(row)) - np.repeat(count.cumsum() - count, count)
    y = low[row, 0] + local // extent[row, 1]
    z = low[row, 1] + local % extent[row, 1]
    a, b, c = triangles[row].transpose(1, 0, 2)
    e, f = b - a, c - a
    det = e[:, 1] * f[:, 2] - e[:, 2] * f[:, 1]
    det = np.where(np.abs(det) < 1.e-12, np.nan, det)
    dy, dz = y - a[:, 1], z - a[:, 2]
    u = (dy * f[:, 2] - dz * f[:, 1]) / det
    v = (dz * e[:, 1] - dy * e[:, 2]) / det
    valid = (u >= 0) & (v >= 0) & (u + v <= 1)
    x = np.ceil((a[:, 0] + u * e[:, 0] + v * f[:, 0])[valid]).astype(int)
    hits = np.zeros(shape, np.uint8)
    np.add.at(hits, (x, y[valid], z[valid]), 1)
    inside = hits.cumsum(axis=0) % 2 == 1
    # An odd total means this ray hit an ambiguous seam. Do not extrude it.
    inside[:, inside[-1]] = False
    return inside


def _field(vertices, faces):
    """Sample one smooth displacement field per femur at registration time."""
    # Scale resolution with the fitted mesh, including in very small models.
    step = np.ptp(vertices, axis=0).max() / 116
    if not np.isfinite(step) or step <= 1.e-8:
        return None
    origin = vertices.min(axis=0) - 4 * step
    points = (vertices - origin) / step
    shape = np.ceil(points.max(axis=0)).astype(int) + 5
    inside = _interior(points, faces, shape)
    if not inside.any():
        return None
    distance = distance_transform_edt(inside) - distance_transform_edt(~inside)
    depth = gaussian_filter(distance, .8)
    gradient = np.stack(np.gradient(depth))
    # Attenuate ambiguous directions on the medial axis. Smooth across
    # neighbouring voxels so that sliding across a triangle cannot snap a tip.
    outward = -gradient / np.maximum(np.linalg.norm(gradient, axis=0), .45)
    shift = gaussian_filter(outward * np.maximum(depth + .45, 0), (0, 1.35, 1.35, 1.35))
    return origin.astype("f4"), step, (1.3 * step * shift).astype("f4")


@dataclass
class FemurRelief:
    bone: int
    indices: np.ndarray
    movable: np.ndarray
    origin: np.ndarray
    step: float
    field: np.ndarray

    def apply(self, moves, points):
        transform = moves[self.bone]
        rotation = transform[:, :3]
        local = (points[self.indices] - transform[:, 3]) @ rotation
        coords = (local - self.origin).T / self.step
        delta = np.column_stack([map_coordinates(axis, coords, order=1) for axis in self.field])
        points[self.indices] += (delta * self.movable) @ rotation.T


def femur_relief(fit, atlas, ids, bones, weights):
    """Restrict the correction to ipsilateral sheets that pass over this bone."""
    from .lab_bone_atlas import _fit_surface, load_bones

    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    selected = np.array([bool(re.search(
        "biceps femoris|plantaris|sartorius|vastus|rectus femoris|semimembranosus|"
        "semitendinosus|gastrocnemius|iliotibial|gracilis", name.lower()
    )) for name in atlas["names_en"][ids]])
    supports = []
    for side in "rl":
        body = "femur_" + side
        if body not in fit.shared or "tibia_" + side not in bones:
            continue
        mask = selected & (atlas["sides"][ids] == side)
        indices = np.flatnonzero(np.repeat(mask, counts))
        # Preserve the rigid footprint at the tibial insertion.
        tibial = weights[indices, bones.index("tibia_" + side)]
        movable = np.clip((.99999 - tibial) * 10, 0, 1)[:, None]
        if len(indices):
            key, transform = fit.shared[body]
            vertices, faces, _ = _fit_surface(key, load_bones()[key], transform, fit.tracks)
            field = _field(vertices, faces)
            if field is not None:
                supports.append(FemurRelief(bones.index(body), indices, movable, *field))
    return tuple(supports)
