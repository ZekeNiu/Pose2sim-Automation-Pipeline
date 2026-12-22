"""Register the posterior soft tissues to the displayed cervicothoracic spine.

The torso transform positions the ribs. It cannot recover the depth or pitch
of the spinous processes. Use the two posterior profiles as a material frame
once at rest, retaining signed atlas offsets, including gaps at the midline.
"""
from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d


# Ascending anatomical order. The atlas and axis have distinct names and
# the atlas has a posterior arch, not a spinous process.
_LEVELS = (
    *((f"Vertebra T{j}", f"thoracic{j}_s.vtp", 424) for j in range(12, 0, -1)),
    ("Vertebra C7", "cerv7.vtp", 424),
    *((f"Vertebra C{j}", f"cerv{j}sm.vtp", 288) for j in range(6, 2, -1)),
    ("Axis (C2)", "cerv2sm.vtp", 288), ("Atlas (C1)", "cerv1sm.vtp", 628),
)


def _profile(points):
    """Use an actual posterior extremum and the height of its small cap."""
    p = np.unique(points.reshape(-1, 3), axis=0)
    if not np.isfinite(p).all() or not len(p):
        raise ValueError("Invalid vertebral mesh")
    depth, height, width = np.ptp(p, axis=0)
    x = p[:, 0].min()
    cap = p[p[:, 0] < x + .03*depth]
    if min(depth, height, width) <= 0 or abs(cap[:, 2].mean()) > .2*width:
        raise ValueError("Missing midline landmark")
    return cap[:, 1].mean(), x, depth, width


def _profiles(rig, tracks, atlas):
    """Accept a complete, ordered set of matching rigid torso meshes only."""
    for key in ("rig_names", "rig_neutral", "rig_bounds", "times", "rig_moves"):
        if not np.array_equal(rig[key], tracks[key]):
            return None
    j = list(tracks["rig_names"]).index("torso")
    motion = tracks["rig_moves"][0, j].astype(float)
    if motion.shape != (3, 4) or not np.isfinite(motion).all():
        return None
    src, dst = [], []
    for key, mesh, size in _LEVELS:
        i, = np.flatnonzero(atlas["keys"] == key)
        k, = np.flatnonzero(rig["bone_mesh_names"] == mesh)
        lo, hi = rig["bone_mesh_bounds"][k]
        if (rig["bone_mesh_bodies"][k] != "torso" or hi-lo != size
                or not 0 <= lo < hi <= len(rig["vertices"])):
            return None
        groups = rig["group"][lo:hi]
        frame = groups[0]
        if len(groups) != size or not np.all(groups == frame) or not 0 <= frame < rig["poses"].shape[1]:
            return None
        pose = rig["poses"][0, frame].astype(float)
        rot = motion[:, :3].T @ pose[:, :3]
        offset = motion[:, :3].T @ (pose[:, 3] - motion[:, 3])
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5) or np.linalg.det(rot) <= 0:
            return None
        source = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
        target = rig["vertices"][lo:hi] @ rot.T + offset
        src.append(_profile(source))
        dst.append(_profile(target))
    src, dst = np.asarray(src).T, np.asarray(dst).T
    for y, x, depth, width in (src, dst):
        if np.any(np.diff(y) <= 0) or np.max(np.diff(y)) > np.median(width):
            return None
    ratios = dst[2:] / src[2:]
    if ratios.min() < .4 or ratios.max() > 2.:
        return None
    return src, dst


def _protect(atlas, ids, xyz, counts, fixed):
    """Keep annotated off-spine attachments in the parent registration."""
    sections = {atlas["keys"][i]: slice(lo, lo+n)
                for i, lo, n in zip(ids, np.cumsum(counts)-counts, counts)}
    spinal = {key for key, _, _ in _LEVELS}
    for k, parent, box in zip(atlas["attachment_keys"], atlas["attachment_bones"],
                              atlas["attachment_bounds"]):
        match = re.fullmatch(r"(.+)\.[oe]\d*([rl])", k)
        if not match or parent in spinal:
            continue
        side = parent[-1] if parent.endswith((".r", ".l")) else match[2]
        s = sections.get(match[1]+"."+side)
        if s is not None and not fixed[s].all():
            fixed[s] |= ((xyz[s] >= box[0]-.004) & (xyz[s] <= box[1]+.004)).all(axis=1)


def _curve(y, values, query):
    # Individual thin tips have very different slopes in the two atlases.
    # Smooth over neighbouring levels and never extrapolate at the ends.
    return PchipInterpolator(y, gaussian_filter1d(values, .8))(query.clip(y[0], y[-1]))


def _head_blend(atlas, bones, ids, counts, xyz, fitted, weights, fixed, sy, span, radius):
    """Limit sharp head-weight changes across thin posterior sheets.

    A few millimetres of material can span markedly different nearest-bone
    weights. At a new distance from the skull pivot this may collapse a face.
    Average on the same tissue only, leaving all other body shares intact.
    """
    from scipy.spatial import cKDTree
    from .lab_atlas import _ramp

    if "head" not in bones or "torso" not in bones or "layers" not in atlas:
        return
    head, torso = bones.index("head"), bones.index("torso")
    for i, lo, n in zip(ids, np.cumsum(counts)-counts, counts):
        part = slice(lo, lo+n)
        if atlas["layers"][i] != "浅层" or fixed[part].all():
            continue
        values = weights[part, head]
        total = values + weights[part, torso]
        if not values.min() < .5 < values.max() or not np.allclose(total, 1.):
            continue
        # Feather from C7, then back to the original cranial attachment.
        y = xyz[part, 1]
        blend = _ramp((y-sy[-7])/span) * _ramp((sy[-1]+.4*span-y)/(.35*span))
        use = np.flatnonzero((blend > 0) & ~fixed[part])
        if not len(use):
            continue
        tree = cKDTree(fitted[part])
        kernel = tree.sparse_distance_matrix(tree, 3*radius, output_type="coo_matrix").tocsr()
        kernel.data = np.exp(-.5*(kernel.data/radius)**2)
        smooth = (kernel @ values) / (kernel @ total)
        new = values[use] + blend[use]*(smooth[use]*total[use] - values[use])
        values[use] = np.clip(new, 0., total[use])
        weights[lo+use, torso] = total[use] - values[use]


def register_spine(rig, tracks, atlas, ids, xyz, fitted, directions, faces, owners, *, weights=None):
    from .lab_atlas import _ramp
    from .lab_bone_contact import _apply, _relax

    try:
        profiles = _profiles(rig, tracks, atlas)
    except (KeyError, ValueError, TypeError, IndexError, AttributeError):
        return
    if profiles is None:
        return
    (sy, sx, sd, sw), (dy, dx, dd, dw) = profiles
    span = np.median(sw)
    scale = np.median(dd/sd)
    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    owner = np.repeat(ids, counts)
    x, y, z = xyz.T
    # Taper towards lumbar and cranial registrations. Require the tissue
    # itself to enter the paraspinal core before allowing a wider blend.
    idx = np.flatnonzero((y > sy[0]-.6*span) & (y < sy[-1]+.4*span) & (abs(z) < span))
    offset = x[idx] - _curve(sy, sx, y[idx])
    core = ((abs(z[idx]) < .5*span) & (abs(offset) < .25*span)
            & (y[idx] >= sy[0]) & (y[idx] <= sy[-1]))
    near = (abs(offset) < .75*span) & np.isin(owner[idx], np.unique(owner[idx[core]]))
    idx, offset = idx[near], offset[near]
    if not len(idx):
        return
    q = y[idx]
    weight = (_ramp((q-sy[0]+.6*span)/(.9*span)) * _ramp((sy[-1]+.4*span-q)/span)
              * _ramp(1-offset/(.75*span)) * _ramp((span-abs(z[idx]))/(.93*span)))
    height = q + _curve(sy, dy-sy, q)
    depth = _curve(dy, dx, height) + scale*offset
    delta = np.column_stack((depth, height)) - fitted[idx, :2]
    if not np.isfinite(delta).all() or np.max(np.abs(delta)) > span:
        return
    target = np.zeros_like(fitted)
    target[idx, :2] = weight[:, None]*delta
    fixed = ~np.any(target, axis=1)
    _protect(atlas, ids, xyz, counts, fixed)
    skin = SimpleNamespace(neutral=fitted, directions=directions, faces=faces, owners=owners)
    # Use the same first-order volume constraint, gradient bound and
    # rounded orientation check as other local neutral corrections.
    result = _relax(skin, owner, fixed, target, .15*np.median(dw))
    if result is not None:
        before = fitted[result[0]].copy()
        _apply(skin, *result)
        if weights is not None and not np.array_equal(fitted[result[0]], before):
            _head_blend(atlas, list(tracks["rig_names"]), ids, counts, xyz, fitted, weights,
                        fixed, sy, span, .1*np.median(dw))
