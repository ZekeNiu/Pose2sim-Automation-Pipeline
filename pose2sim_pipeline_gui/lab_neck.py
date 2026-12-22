"""Neutral drape and optional shoulder motion for superficial neck sheets."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from .lab_bone_contact import _inside


def _surface(atlas, key):
    indices = np.flatnonzero(atlas["keys"] == key)
    if len(indices) != 1 or atlas["kinds"][indices[0]] != "bone":
        return None
    i = indices[0]
    start, end = atlas["vertex_bounds"][i]
    vertices = atlas["vertices"][start:end]
    faces = atlas["faces"][slice(*atlas["face_bounds"][i])] - start
    if not len(vertices) or not len(faces):
        return None
    samples = np.vstack((vertices, vertices[faces].mean(axis=1)))
    return vertices, faces, cKDTree(samples)


def _lift(points, vertices, faces):
    """Ease shallow overlaps already present at the crest of the collar."""
    contact = _inside(vertices, faces, points)
    if contact is None:
        return
    ids, shift = contact
    depth = np.linalg.norm(shift, axis=1)
    if depth.max() < 1.e-8:
        return
    # Carry both sides of the thin sheet together. Weight by depth so
    # shallow neighbours do not cancel the correction at a narrow ridge.
    width = .10 * np.linalg.norm(np.ptp(vertices, axis=0))
    distance = cdist(points, points[ids], "sqeuclidean")
    influence = np.exp(-distance / width**2) * depth
    points += (influence @ shift) / np.maximum(influence.sum(axis=1, keepdims=True), depth.max())


def _head_share(points, collar, jaw):
    """Fit a single affine coordinate across the two oblique end patches.

    Closest-bone weights can change abruptly through the thickness of
    a sheet. The shared gradient keeps the two faces turning together.
    """
    from .lab_atlas import _ramp

    ends = collar | jaw
    plane = np.column_stack((points, np.ones(len(points))))
    coeff, _, rank, _ = np.linalg.lstsq(plane[ends], jaw[ends].astype(float), rcond=None)
    if rank < 4:
        return None
    return _ramp(plane @ coeff)


def register(fit, atlas, ids, xyz, fitted, weights, bones, girdle):
    """Use source surface proximity only for sheets without labelled ends."""
    from .lab_atlas import _ramp

    if girdle is None or "torso" not in fit.fits or "head" not in bones or "torso" not in bones:
        return
    jaw = _surface(atlas, "Mandible")
    if jaw is None:
        return
    matrix, origin = fit.fits["torso"]
    head, torso = bones.index("head"), bones.index("torso")
    marked = {k.rpartition(".")[0] for k in atlas["attachment_keys"]}
    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    for i, lo, hi in zip(ids, np.cumsum(counts) - counts, np.cumsum(counts)):
        if (atlas["regions"][i] != "头颈" or atlas["layers"][i] != "浅层"
                or atlas["kinds"][i] != "muscle" or atlas["names_en"][i] in marked):
            continue
        side = atlas["sides"][i]
        key = "clavicle_" + side
        if side not in ("r", "l") or key not in girdle.deltas or key not in fit.shoulder:
            continue
        part = slice(lo, hi)
        weight = weights[part, torso]
        if (not len(weight) or not weight.min() < .5 < weight.max()
                or not np.allclose(weight + weights[part, head], 1.)):
            continue
        bone = "Clavicle." + side
        collar = _surface(atlas, bone)
        if collar is None:
            continue
        clavicle, faces, tree = collar
        span = np.ptp(clavicle[:, 2])
        p = xyz[part]
        lower, upper = tree.query(p)[0], jaw[2].query(p)[0]
        # Require a patch at both ends within the source atlas' 8 mm
        # attachment tolerance. A single passing vertex is insufficient.
        low, high = lower < .008, upper < .008
        if span < 1.e-8 or min(low.sum(), high.sum()) < 3 or np.any(low & high):
            continue

        # Fit the drape from the jaw to the collar. Use the unmodified
        # torso frame since the rib support field extends above the ribs.
        t = _head_share(p, low, high)
        if t is None:
            continue
        bare = p @ matrix.T + origin
        support = fit(bone, p)
        blend = _ramp(upper / np.maximum(lower + upper, 1.e-8))
        # Near the sternum share the neutral fit with the torso and keep
        # the midline lateral coordinate. Further out, use the collar's
        # own fitted frame, retaining the atlas clearance above the bone.
        medial = np.abs(p[:, 2])
        lateral = _ramp(medial / (.5 * span))
        support[:, 2] += (bare[:, 2] - support[:, 2]) * (1. - lateral)
        blend *= .5 * (1. + lateral)
        new = bare + (support - bare) * blend[:, None]
        new += (fit("Mandible", p) - new) * t[:, None]
        if not np.isfinite(new).all():
            continue
        _lift(new, fit(bone, clavicle), faces)
        # Subject-specific scaling can alter the distance and angle
        # between the two ends. Measure rotation weights in this frame.
        share = _head_share(new, low, high)
        if share is None:
            continue
        fitted[part] = new
        weights[part, head] = share
        weights[part, torso] = 1. - share
        # Only the torso share may follow the optional shoulder delta.
        # Let the sheet slide away from the collar and across the midline.
        free = _ramp(medial / np.maximum(medial + lower, 1.e-8))
        follow = (weights[part, torso] * blend * free).astype("f4")[:, None]
        girdle.bindings += ((part, key, follow),)
