"""Display shoulder girdle in the existing neutral-ground coordinate convention.

No OpenSim coordinate or input is modified. See docs/肌群扩展试验.md.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation


# Sphere fits to the superior-medial humeral articular surfaces, metres.
GH_CENTERS = {
    "r": np.array([-.02625144, 1.38245834, .16723204]),
    "l": np.array([-.02625265, 1.38242877, -.16722846]),
}
_AC = np.array([-.03742897, 1.41465944, .15087774])
_SC = np.array([.03160996, 1.39763533, .01401737])
# Static rigid registration of the atlas scapula relative to hat_ribs_scap.
_REST = Rotation.from_euler("YXZ", [12., -13., 6.], degrees=True).as_matrix()
_COUPLING = .45


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def _align(source, destination):
    """Shortest rigid rotation between non-opposed joint rays."""
    u, v = _unit(source), _unit(destination)
    vectors = np.cross(u, v)
    cosine = (u * v).sum(axis=-1, keepdims=True)
    if np.any(cosine < -.999999):
        raise ValueError("无法确定肩带轴向")
    return Rotation.from_quat(np.concatenate((vectors, 1 + cosine), axis=-1)).as_matrix()


def _affine(matrix, centre, point):
    offset = point - matrix @ centre
    return np.concatenate((matrix, offset[..., None]), axis=-1)


def _mirror(side):
    return np.array([1., 1., 1. if side == "r" else -1.])


def shoulder_neutral(tracks, atlas=None):
    """Native atlas coordinates to fitted neutral ground, in metres."""
    names = list(tracks["rig_names"])
    if "torso" not in names:
        return {}
    lo, hi = tracks["rig_bounds"][names.index("torso")]
    result = {}
    for side in ("r", "l"):
        if "humerus_" + side not in names:
            continue
        i = names.index("humerus_" + side)
        gh = tracks["rig_neutral"][i, :, 3]
        scale = np.diff(tracks["rig_bounds"][i, :, 1])[0] / .31771
        mirror = _mirror(side)
        turn = _REST * mirror[:, None] * mirror[None, :]
        scapula = _affine(scale * turn, GH_CENTERS[side], gh)
        ac = scapula[:, :3] @ (_AC * mirror) + scapula[:, 3]
        # The sternoclavicular facet relative to the original combined
        # hat_ribs_scap bounding box, independent of per-axis model scale.
        sc = lo + (hi - lo) * np.array([.5606, .86424, .5 + mirror[2] * .05431])
        ray = (_AC - _SC) * mirror
        size = np.linalg.norm(ac - sc) / np.linalg.norm(ray)
        clavicle = _affine(size * _align(ray, ac - sc), _SC * mirror, sc)
        result["scapula_" + side] = scapula
        result["clavicle_" + side] = clavicle
    return result


def _rotate_girdle(phase, gh, ac, sc):
    """Right-sided solution in the neutral thorax, with a fixed GH centre.

    The acromioclavicular (AC) joint must stay on both the glenohumeral
    and sternoclavicular spheres. Their intersection is a circle. Project
    the upward rotation prior onto this circle, then use the smallest
    correction that brings the scapula to the chosen point.
    """
    rest = _REST @ Rotation.from_euler("YXZ", [37., -11., -13.], degrees=True).as_matrix()
    zero = Rotation.from_matrix(rest).as_euler("YXZ", degrees=True)
    goal = zero + phase[:, None] * [-2., -39., 0.]
    prior = Rotation.from_euler("YXZ", goal, degrees=True).as_matrix() @ rest.T
    axis = _unit(sc - gh)
    u = ac - gh
    v = prior @ u
    start = u - axis * (axis @ u)
    end = v - (v @ axis)[:, None] * axis
    if min(np.linalg.norm(start), np.linalg.norm(end, axis=1).min()) < 1e-6:
        raise ValueError("肩带参考轴退化")
    angle = np.arctan2(np.cross(start, end) @ axis, end @ start)
    # With the model's shoulder centre fixed, full population-average
    # rotation would force the lateral clavicle down and into the ribs.
    # Regularise travel around the closure circle. Posterior tilt is a
    # consequence of closure, not a second unconstrained rotation.
    constrained = Rotation.from_rotvec((_COUPLING * angle)[:, None] * axis).apply(u)
    scap = _align(v, constrained) @ prior
    ray = gh + constrained - sc
    clav = _align(ac - sc, ray)
    spin = np.deg2rad(31. * _COUPLING * phase)
    clav = Rotation.from_rotvec(_unit(ray) * spin[:, None]).as_matrix() @ clav
    return scap, clav


def _phase(torso, arm, mirror, clavicle):
    # Measure the arm in its own thorax, mirroring left into right.
    relative = torso[:, :, :3].transpose(0, 2, 1) @ arm[:, :, :3]
    relative = relative * mirror[:, None] * mirror[None, :]
    down = -relative[:, :, 1]
    elevation = np.arctan2(np.hypot(down[:, 0], down[:, 2]), -down[:, 1])
    # Reserve some of the closed AC trajectory for the final overhead
    # sector. A hard stop at 120 degrees left all remaining excursion to
    # the humerus. Ease into the upper limit only at full elevation.
    t = elevation / np.pi
    anterior = np.hypot(np.maximum(down[:, 0], 0), np.maximum(down[:, 2], 0))
    plane = anterior / np.maximum(np.hypot(down[:, 0], down[:, 2]), 1e-9)
    t *= plane + (1 - plane) * np.clip((t - 1/3) * 6., 0., 1.)
    t += .4 * t * (1 - t)
    t = t * t * (3 - 2 * t)
    # Bound the display prior within the same tested AC closure trajectory.
    # The fitted SC->AC ray distinguishes forward from lateral elevation.
    lateral = _unit((clavicle * mirror)[[0, 2]])
    forward = lateral[::-1] * [1., -1.]
    plane_bias = down[:, [0, 2]] @ (lateral - forward) / np.sqrt(2.)
    # Sine of twist around the neutral shaft after removing swing. Twist
    # becomes indeterminate at full elevation, so taper it beforehand.
    twist = (relative[:, 0, 2] - relative[:, 2, 0]) / np.maximum(1 + relative[:, 1, 1], .25)
    return t + t * (1 - t) * (.16 * plane_bias + .10 * twist)


@lru_cache(maxsize=1)
def _blade_vertices():
    """Use the same compact registration proxy in both display layers."""
    with np.load(Path(__file__).with_name("atlas") / "anatomy_atlas.npz", allow_pickle=False) as data:
        keys = list(data["keys"])
        vertices, bounds = data["vertices"], data["vertex_bounds"]
        return {s: vertices[slice(*bounds[keys.index("Scapula." + s)])].copy() for s in ("r", "l")}


def _rib_clearance(hull, side, fit, gh, ac, sc):
    """Conservative sampled half-space check over the complete driver range."""
    m = _mirror(side)
    r, _ = _rotate_girdle(np.linspace(0., 1., 13), gh * m, ac * m, sc * m)
    r = r * m[:, None] * m[None, :]
    points = _blade_vertices()[side] @ fit[:, :3].T + fit[:, 3]
    tests = ((points - gh) @ r.transpose(0, 2, 1) + gh).reshape(-1, 3)
    # The maximum over a subset of the supporting planes is a lower
    # bound. Recheck only borderline values against all planes.
    centres = hull.points[hull.simplices].mean(axis=1)
    near = hull.equations[cKDTree(centres).query(tests, k=5)[1]]
    bound = (np.einsum("ijk,ik->ij", near[:, :, :3], tests) + near[:, :, 3]).max(axis=1)
    close = bound < .005
    if close.any():
        planes = hull.equations
        bound[close] = (np.einsum("ik,jk->ij", tests[close], planes[:, :3]) + planes[:, 3]).max(axis=1)
    return float(bound.min())


def shoulder_motion(tracks, atlas=None, *, clearance_cache=None):
    """Return neutral-ground to current-ground transforms and per-side checks.

    This supplemental motion drives the display only. Inputs are read-only,
    and a failed side follows the torso throughout, without frame switches.
    """
    names = list(tracks["rig_names"])
    rest = shoulder_neutral(tracks, atlas)
    moves = {}
    quality = {s: {"usable": False} for s in ("r", "l")}
    if not rest:
        return moves, quality
    torso = tracks["rig_moves"][:, names.index("torso")].astype(float)
    ribs = tracks.get("rig_ribs")
    try:
        hull = None if ribs is None else ConvexHull(ribs)
    except (QhullError, ValueError):
        return {k: torso.copy() for k in rest}, quality
    for side in ("r", "l"):
        ks, kc = "scapula_" + side, "clavicle_" + side
        if ks not in rest:
            continue
        moves[ks], moves[kc] = torso.copy(), torso.copy()
        if not len(torso):
            continue
        arm = tracks["rig_moves"][:, names.index("humerus_" + side)].astype(float)
        m = _mirror(side)
        gh = rest[ks] @ np.append(GH_CENTERS[side], 1.)
        ac = rest[ks] @ np.append(_AC * m, 1.)
        sc = rest[kc] @ np.append(_SC * m, 1.)
        if not np.isfinite([*gh, *ac, *sc]).all() or not np.isfinite(arm).all():
            continue
        if not np.isfinite(torso).all() or min(np.linalg.norm(ac - gh), np.linalg.norm(ac - sc)) < 1e-5:
            continue
        try:
            if hull is not None:
                if clearance_cache is None:
                    gap = _rib_clearance(hull, side, rest[ks], gh, ac, sc)
                else:
                    # A live worker reuses only this neutral-template test. Key
                    # by geometry, not object identity. AC/GH checks stay live.
                    key = tuple((a.shape, a.dtype.str, a.tobytes()) for a in
                                (hull.points, rest[ks], gh, ac, sc, _blade_vertices()[side]))
                    if clearance_cache.get(side, (None,))[0] != key:
                        clearance_cache[side] = (key, _rib_clearance(hull, side, rest[ks], gh, ac, sc))
                    gap = clearance_cache[side][1]
                quality[side]["rib_clearance_m"] = gap
                if gap < .001:
                    continue
            phase = _phase(torso, arm, m, ac - sc)
            scap, clav = _rotate_girdle(phase, gh * m, ac * m, sc * m)
            scap = scap * m[:, None] * m[None, :]
            clav = clav * m[:, None] * m[None, :]
            local_s = _affine(scap, gh, gh)
            local_c = _affine(clav, sc, sc)
            ac_ray = np.append(ac, 1.)
            gap = np.linalg.norm(local_s @ ac_ray - local_c @ ac_ray, axis=1).max()
            gh_gap = np.linalg.norm((arm - torso) @ np.append(gh, 1.), axis=1).max()
            if not max(gap, gh_gap) < 1e-5:
                continue
            for key, local in ((ks, local_s), (kc, local_c)):
                world = torso[:, :, :3] @ local
                world[:, :, 3] += torso[:, :, 3]
                moves[key] = world
            quality[side].update(usable=True, ac_error_m=float(gap), gh_error_m=float(gh_gap))
        except (ValueError, OSError, KeyError, np.linalg.LinAlgError):
            continue
    return moves, quality


def shoulder_moves(tracks, atlas=None):
    return shoulder_motion(tracks, atlas)[0]
