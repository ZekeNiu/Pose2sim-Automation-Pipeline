"""Register the abdominal wall and bind the linea alba, for display only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _anterior_shift(reference, ribs, coarse):
    """Signed change in anterior support over a smooth height/lateral grid."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from .lab_atlas import _ramp

    low, high = ribs.min(0), ribs.max(0)
    center = (low + high) / 2
    span = high[1] - low[1]
    step = span / 42
    width = int(np.ceil((high[2] - low[2]) / (2 * step))) + 2
    z = center[2] + np.arange(-width, width + 1) * step

    def support(points):
        # A local paraboloid spans gaps between surface samples. Truncate
        # in open air so the inferior arch does not pull the abdomen back.
        x, y, lateral = points[points[:, 0] > center[0]].T
        surface = x[:, None] - (lateral[:, None] - z)**2 / (.12 * span)
        rows = [np.max(surface - ((y - h)**2 / (.12 * span))[:, None], axis=0,
                       initial=center[0] + .15 * span) for h in low[1] + np.arange(43) * step]
        return np.asarray(rows)

    change = gaussian_filter(support(ribs) - support(reference), 1.5)
    sample = (coarse[:, 1:] - [low[1], z[0]]).T / step
    shift = map_coordinates(change, sample, mode="nearest")
    # Give neighbouring layers the same translation through their thickness.
    forward = _ramp((coarse[:, 0] - center[0]) / (.2 * span))
    taper = _ramp((coarse[:, 1] - low[1]) / (.25 * span))
    return np.clip(shift, -.12 * span, .12 * span) * forward * taper


def costal_fit(atlas, ribs, transform, names, xyz, pelvis, blend, torso):
    """Use the actual isolated thorax, without the shoulder or cervical spine."""
    from scipy.spatial import cKDTree
    from scipy.spatial.distance import cdist
    from .lab_atlas import _ramp

    if "costal_reference" not in atlas or transform is None or ribs is None or len(ribs) < 100:
        return None
    extent = np.ptp(ribs, axis=0)
    span = extent[1]
    if not np.isfinite(extent).all() or not (.2 < span < .6 and .4 * span < extent[2] < 1.5 * span):
        return None
    parts = [atlas["costal_reference"]]
    for i, name in enumerate(atlas["names_en"]):
        if name.endswith(("rib", "sternum", "Xiphoid process")):
            parts.append(atlas["vertices"][slice(*atlas["vertex_bounds"][i])])
    matrix, offset = transform
    reference = np.concatenate(parts) @ matrix.T + offset
    coarse = xyz @ matrix.T + offset
    fitted = pelvis + blend * (coarse - pelvis)
    mobile = _ramp(blend / .5)
    fitted[:, 0] += mobile[:, 0] * _anterior_shift(reference, ribs, coarse)

    # At the flanks, use local origin patches. The closest point to a
    # marker on the blended sheet can already be over the wrong rib, so
    # find its target from the rigid thorax fit before the pelvic blend.
    tree = cKDTree(ribs)
    sites, shifts = [], []
    for label, bone, center in zip(atlas["attachment_keys"], atlas["attachment_bones"],
                                   atlas["attachment_centers"]):
        if "abdominal oblique muscle.o" not in label or not bone.endswith("rib." + label[-1]):
            continue
        side = 1 if label[-1] == "r" else -1
        ids = np.flatnonzero((names == label.partition(".")[0]) & (xyz[:, 2] * side > 0))
        distance = np.linalg.norm(xyz[ids] - center, axis=1)
        if not len(distance) or distance.min() > .015:
            continue
        patch = ids[distance < distance.min() + .004]
        gap, nearest = tree.query(coarse[patch].mean(0))
        shift = ribs[nearest] - fitted[patch].mean(0)
        if gap < .10 * span and np.linalg.norm(shift) < .15 * span:
            sites.append(xyz[patch].mean(0))
            shifts.append(shift)
    if sites:
        # Regularised Gaussian interpolation transfers the adjustment to
        # all nearby layers without snapping individual vertices to bone.
        radius = .15 * span / matrix[1, 1]

        def kernel(points):
            return np.exp(-cdist(points, sites, "sqeuclidean") / radius**2)

        coefficients = np.linalg.solve(kernel(sites) + .025 * np.eye(len(sites)), shifts)
        fitted += mobile * (kernel(xyz) @ coefficients)
    # The outer oblique covers the lower ribs where the inner layer inserts.
    # Transition across the rectus width to the enclosing thoracic relief,
    # rather than pulling both sheets through the same rib attachments.
    outer = names == "External abdominal oblique muscle"
    rectus = atlas["names_en"] == "Rectus abdominis muscle"
    if outer.any() and rectus.any():
        width = np.max(np.abs(atlas["source_bounds"][rectus, :, 2]))
        lateral = _ramp((np.abs(xyz[outer, 2]) / width - .45) / .55)
        support = pelvis[outer] + blend[outer] * (torso[outer] - pelvis[outer])
        fitted[outer] += lateral[:, None] * (support - fitted[outer])
    return fitted


def _extent(xyz, faces, heights):
    """Lateral limits from actual triangle intersections in source space."""
    p, q = xyz[faces.ravel()], xyz[np.roll(faces, 1, axis=1).ravel()]
    low, high = np.minimum(p[:, 1], q[:, 1]), np.maximum(p[:, 1], q[:, 1])
    row, edge = np.nonzero((low <= heights[:, None]) & (high > heights[:, None]))
    a, b = p[edge], q[edge]
    t = (heights[row] - a[:, 1]) / (b[:, 1] - a[:, 1])
    z = a[:, 2] + t * (b[:, 2] - a[:, 2])
    lower = np.full(len(heights), np.inf)
    upper = -lower
    np.minimum.at(lower, row, z)
    np.maximum.at(upper, row, z)
    return lower, upper


def _fit(parts):
    """Keep the source profile and depth, compensating only for seam offset."""
    from scipy.ndimage import gaussian_filter1d

    left, right, line = parts
    # Exclude the rounded ends from width estimation. Carry the nearest
    # correction to each tip so that its own taper and attachment survive.
    bottom = max(v[:, 1].min() for v, _ in parts)
    top = min(v[:, 1].max() for v, _ in parts)
    heights = np.arange(bottom + .010, top - .005, .002)
    if len(heights) < 2:
        return None
    lo, hi = _extent(*line, heights)
    medial_l = _extent(*left, heights)[1]
    medial_r = _extent(*right, heights)[0]
    if not np.isfinite([lo, hi, medial_l, medial_r]).all() or np.any(hi <= lo):
        return None
    # A small overlap accommodates the different triangle spacing along
    # the three independent surfaces. These are display tolerances in metres.
    # Leave clearance for relative shear across one coarse triangle during
    # axial rotation, retaining the original limit on source displacement.
    shifts = np.array([medial_l - .00245 - lo, medial_r + .00245 - hi])
    shifts = gaussian_filter1d(np.clip(shifts, -.00245, .00245), 3, axis=1, mode="nearest")
    target = line[0].copy()
    y = target[:, 1]
    a, b, dl, dr = (np.interp(y, heights, values) for values in (lo, hi, *shifts))
    t = np.clip((target[:, 2] - a) / (b - a), 0, 1)
    target[:, 2] += (1 - t) * dl + t * dr
    return target


@dataclass
class _Wall:
    ids: np.ndarray
    drivers: np.ndarray
    weights: object
    faces: np.ndarray
    incidence: object

    def apply(self, points, normals):
        # Always evaluate from the two final rectus surfaces, even if hidden.
        # Neither the previous frame nor the independently skinned line drives it.
        p = self.weights @ points[self.drivers]
        a, b, c = p[self.faces].transpose(1, 0, 2)
        n = self.incidence @ np.cross(b - a, c - a)
        length = np.linalg.norm(n, axis=1)
        ok = length > 1.e-14
        points[self.ids] = p
        normals[self.ids[ok]] = n[ok] / length[ok, None]


def prepare(skin):
    """Precompute local affine weights once for this skin, retaining topology."""
    from scipy.sparse import csr_matrix
    from scipy.spatial import cKDTree

    atlas = skin.atlas
    keys = ("Rectus abdominis muscle.l", "Rectus abdominis muscle.r", "Linea alba")
    parts, indices = [], []
    for key in keys:
        owner = np.flatnonzero(atlas["keys"] == key)
        if len(owner) != 1:
            return None
        start, stop = atlas["vertex_bounds"][owner[0]]
        ids, faces = np.unique(skin.faces[skin.owners == owner[0]], return_inverse=True)
        if len(ids) != stop - start or len(ids) < 20:
            return None
        parts.append((atlas["vertices"][start:stop].astype(float), faces.reshape(-1, 3)))
        indices.append(ids)
    target = _fit(parts)
    if target is None:
        return None

    # Each side contributes a local neighbourhood. Weighted least squares
    # reproduces affine motion exactly, including a change of world frame.
    neighbours, offsets = [], []
    for (xyz, _), ids in zip(parts[:2], indices[:2]):
        nearest = cKDTree(xyz).query(target, k=min(24, len(xyz)))[1]
        neighbours.append(ids[nearest])
        offsets.append(xyz[nearest] - target[:, None])
    delta = np.concatenate(offsets, axis=1) / .012
    kernel = 1 / (1 + np.sum(delta ** 2, axis=2))
    design = np.concatenate((kernel[:, :, None], kernel[:, :, None] * delta), axis=2)
    coeff = np.linalg.pinv(design)[:, 0] * kernel
    drivers, columns = np.unique(np.concatenate(neighbours, axis=1), return_inverse=True)
    rows = np.repeat(np.arange(len(target)), coeff.shape[1])
    weights = csr_matrix((coeff.ravel(), (rows, columns.ravel())), shape=(len(target), len(drivers)))
    faces = parts[-1][1]
    incidence = csr_matrix((np.ones(faces.size), (faces.ravel(), np.repeat(np.arange(len(faces)), 3))),
                           shape=(len(target), len(faces)))
    wall = _Wall(indices[-1], drivers, weights, faces, incidence)
    wall.apply(skin.neutral, skin.directions)
    return wall
