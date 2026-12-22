"""Resolve bone overlap introduced by the atlas or by the neutral blend.

Work once on the material mesh, before measuring rest edges and volumes.
Only a labelled attachment to a registered, closed long bone is evidence
for a contact. Never infer contacts between unrelated limbs in neutral.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.sparse import csr_matrix, eye
from scipy.sparse.linalg import spsolve

from .lab_envelope import _closed
from .lab_femur import _interior
from .lab_tissue import lengths, model_scale


def _inside(vertices, faces, samples):
    """Smooth, inward-positive distance and a bounded outward direction."""
    extent = np.ptp(vertices, axis=0)
    # Resolve the narrow shafts, but cap voxel count for bulky segments.
    step = max(extent.max()/160, np.cbrt(extent.prod()/400_000))
    if not np.isfinite(step) or step < 1.e-8 or not _closed(faces.astype("i8"), len(vertices)):
        return None
    origin = vertices.min(axis=0) - 4*step
    mesh = (vertices-origin)/step
    mask = _interior(mesh, faces, np.ceil(mesh.max(axis=0)).astype(int)+5)
    if not mask.any():
        return None
    depth = gaussian_filter(distance_transform_edt(mask)-distance_transform_edt(~mask), .8)
    coords = (samples-origin).T/step
    value = map_coordinates(depth, coords, order=1)
    ids = np.flatnonzero(value > 0.)
    if not len(ids):
        return None
    g = np.column_stack([map_coordinates(row, coords[:, ids], order=1) for row in np.gradient(depth)])
    # At the medial axis an ambiguous direction should exert less influence.
    delta = -g*(step*value[ids]/np.maximum(lengths(g), .35))[:, None]
    return ids, delta


def _volume_gradient(x, faces, owners, parts):
    """First variation of six times signed volume for closed pieces only."""
    gradient = np.zeros_like(x, dtype=float)
    for part in parts:
        first, last = np.searchsorted(owners, [part, part+1])
        f = faces[first:last].astype("i8")
        if not _closed(f, len(x)):
            continue
        a, b, c = x[f.T].astype(float)
        area = np.cross(b-a, c-a)
        for col in f.T:
            np.add.at(gradient, col, area)
    return gradient


def _relax(skin, owner, fixed, target, radius):
    """Fit a smooth shift with zero motion at the attachment and patch rim."""
    x, faces = skin.neutral, skin.faces
    active = np.any(target != 0., axis=1) & ~fixed
    if not active.any():
        return None
    for _ in range(2):
        active[faces[active[faces].any(axis=1)]] = True
        active[fixed] = False
    ids = np.flatnonzero(active)
    f = faces[active[faces].any(axis=1)]
    a, b, c = x[f.T].astype(float)
    n = np.cross(b-a, c-a)
    area2 = np.einsum("ij,ij->i", n, n)
    # A scalar basis at each corner has its surface gradient perpendicular
    # to the opposite edge. Edge lengths alone miss very slender triangles.
    grad = np.cross(n[:, None], np.stack((c-b, a-c, b-a), axis=1)).transpose(0, 2, 1)
    grad /= np.maximum(area2, 1.e-28)[:, None, None]
    op = csr_matrix((grad.ravel(), np.repeat(f, 3, axis=0).ravel(), np.arange(0, f.size*3+1, 3)),
                    shape=(3*len(f), len(x)))[:, ids]
    parts = owner[ids]
    g = _volume_gradient(x, faces, skin.owners, np.unique(parts))[ids]
    system = eye(len(ids), format="csc") + (op.T @ op)*radius**2
    # Project the solution off the volume gradient in the same metric.
    # Mesh connectivity makes this one independent solve per tissue.
    solution = spsolve(system, np.column_stack((target[ids], g)))
    shift, pressure = np.split(solution, 2, axis=1)
    numerator = np.bincount(parts, np.einsum("ij,ij->i", g, shift))
    denominator = np.bincount(parts, np.einsum("ij,ij->i", g, pressure))
    shift -= pressure*(numerator/np.maximum(denominator, 1.e-20))[parts, None]
    # A displacement gradient smaller than one cannot fold the patch.
    # Leave a margin and attenuate the whole part to preserve volume balance.
    slope = np.linalg.norm((op @ shift).reshape(-1, 3, 3), axis=(1, 2))
    slope[area2 < 1.e-28] = np.inf
    peak = np.full(len(numerator), .5)
    np.maximum.at(peak, owner[f[:, 0]], slope)
    return ids, shift*(.5/peak[parts])[:, None]


def _apply(skin, ids, shift):
    """Check rounded positions and refresh normals over the whole one-ring."""
    if not np.all(np.isfinite(shift)):
        return
    x = skin.neutral
    moved = np.zeros(len(x), bool)
    moved[ids] = True
    f = skin.faces[moved[skin.faces].any(axis=1)]
    trial = x.copy()
    trial[ids] += shift
    a, b, c = x[f.T]
    u, v, w = trial[f.T]
    dot = np.einsum("ij,ij->i", np.cross(b-a, c-a), np.cross(v-u, w-u))
    if np.any((dot <= 0) & np.any(trial[f] != x[f], axis=(1, 2))):
        return
    x[ids] = trial[ids]
    touched = np.unique(f)
    moved[touched] = True
    ring = skin.faces[moved[skin.faces].any(axis=1)]
    a, b, c = x[ring.T]
    area = np.cross(b-a, c-a)
    normals = np.zeros_like(x)
    for col in ring.T:
        np.add.at(normals, col, area)
    norm = lengths(normals[touched])
    ok = norm > 1.e-12
    skin.directions[touched[ok]] = normals[touched[ok]]/norm[ok, None]


def _targets(points, surfaces, stop):
    """Sample independent fields in parallel, resolving ties in atlas order."""
    target = np.zeros_like(points, dtype=float)
    if not surfaces:
        return target

    def sample(surface):
        if stop.is_set():
            return None
        idx, vertices, faces = surface
        return _inside(vertices, faces, points[idx])

    # Distance transforms allocate several temporary volumes per worker.
    workers = max(1, min(4, (os.cpu_count() or 1)//2, len(surfaces)))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="bone") as pool:
        for (idx, _, _), hit in zip(surfaces, pool.map(sample, surfaces)):
            if hit is not None:
                rows, delta = hit
                ids = idx[rows]
                keep = lengths(delta) > lengths(target[ids])
                target[ids[keep]] = delta[keep]
    return target


def relieve(skin, tissues, owner, fixed, stop):
    from .lab_bone_atlas import neutral_surface

    tracks = skin.tracks
    if "bone_joint_centers" not in tracks or "bone_joint_names" not in tracks:
        return
    surfaces = []
    for side in "rl":
        for bone in ("Femur", "Tibia", "Fibula", "Humerus", "Radius", "Ulna"):
            if stop.is_set():
                return
            key = bone + "." + side
            parts = [i for i, t in tissues.items() if any(parent == key for _, parent, _ in t.anchors)]
            if not parts:
                continue
            idx = np.flatnonzero(np.isin(owner, parts) & ~fixed)
            if not len(idx):
                continue
            try:
                vertices, faces, _ = neutral_surface(tracks, key)
            except (KeyError, ValueError, IndexError, np.linalg.LinAlgError):
                continue
            surfaces.append((idx, vertices, faces))
    target = _targets(skin.neutral, surfaces, stop)
    if stop.is_set():
        return
    result = _relax(skin, owner, fixed, target, .0025*model_scale(skin))
    if result is not None and not stop.is_set():
        _apply(skin, *result)
