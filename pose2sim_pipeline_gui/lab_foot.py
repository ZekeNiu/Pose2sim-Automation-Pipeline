"""Register foot soft tissues against the actual neutral display meshes.

The native hindfoot mesh includes *all* the metatarsals. Each foot has a
single toe joint, but each slip of a tendon may end on a different phalanx.
All computations here take place once, before building the control lattice.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist


# Component order is defined by the minimum forward coordinate in each
# original mesh, before the frame pose is applied. Validate the component
# topology and medial/lateral order before assigning anatomical identities.
_FOOT = ("Calcaneus", "Cuboid bone", "Fifth metatarsal bone", "Navicular bone",
         "Lateral cuneiform bone", "Fourth metatarsal bone", "Intermediate cuneiform bone",
         "Medial cuneiform bone", "Third metatarsal bone", "Second metatarsal bone",
         "First metatarsal bone")
_RAYS = ("first", "second", "third", "fourth", "fifth")
_TOES = tuple({"P": "Proximal", "M": "Middle", "D": "Distal"}[level] +
              " phalanx of " + _RAYS[int(ray)-1] + " finger of foot"
              for level, ray in "P5 P4 P3 M5 P2 P1 D5 M4 D4 M3 D3 M2 D1 D2".split())
_SHAPES = {
    "calcn": (_FOOT, (331, 118, 220, 122, 88, 220, 80, 116, 220, 220, 220)),
    "toes": (_TOES, tuple(120 if k.startswith("Distal") else 140 for k in _TOES)),
    "talus": (("Talus",), (916,)),
}


def _parts(triangles, kind, side):
    names, sizes = _SHAPES[kind]
    if triangles.shape != (sum(sizes), 3, 3) or not np.isfinite(triangles).all():
        return None
    v, inv = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    f = inv.reshape(-1, 3)
    edges = f.ravel(), np.roll(f, 1, axis=1).ravel()
    graph = csr_matrix((np.ones(f.size), edges), shape=(len(v), len(v)))
    count, component = connected_components(graph, directed=False)
    labels = component[f[:, 0]]
    if count != len(names) or tuple(np.bincount(labels)) != sizes:
        return None
    # np.unique sorts vertices by x. Check the transverse order separately
    # to avoid swapping two similar bones of a different foot mesh.
    groups = {name: triangles[labels == k] for k, name in enumerate(names)}
    sign = 1 if side == "r" else -1
    for prefix in ("Proximal", "Middle", "Distal", "metatarsal"):
        centers = []
        for ray in _RAYS:
            key = (f"{ray.title()} metatarsal bone" if prefix == "metatarsal"
                   else f"{prefix} phalanx of {ray} finger of foot")
            if key in groups:
                centers.append(sign * groups[key][:, :, 2].mean())
        if np.any(np.diff(centers) <= 0):
            return None
    return groups


def _surfaces(rig, tracks, side):
    """Recover each segment at rest from its own mesh and frame transforms."""
    result, landmarks = {}, []
    for kind in _SHAPES:
        name = kind + "_" + side
        matches = np.flatnonzero(rig["bone_mesh_bodies"] == name)
        if len(matches) != 1:
            return None
        k = matches[0]
        lo, hi = rig["bone_mesh_bounds"][k]
        if not 0 <= lo < hi <= len(rig["vertices"]):
            return None
        frame = rig["group"][lo]
        if not 0 <= frame < rig["poses"].shape[1] or not np.all(rig["group"][lo:hi] == frame):
            return None
        pieces = _parts(rig["vertices"][lo:hi], kind, side)
        if not pieces:
            return None
        pose = rig["poses"][0, frame].astype(float)
        motion = rig["rig_moves"][0, list(rig["rig_names"]).index(name)].astype(float)
        j = list(tracks["rig_names"]).index(name)
        if not np.allclose(motion, tracks["rig_moves"][0, j], rtol=0, atol=1.e-5):
            return None
        rot = motion[:, :3].T @ pose[:, :3]
        offset = motion[:, :3].T @ (pose[:, 3] - motion[:, 3])
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1.e-5) or np.linalg.det(rot) <= 0:
            return None
        points = rig["vertices"][lo:hi].reshape(-1, 3) @ rot.T + offset
        if not np.allclose([points.min(0), points.max(0)], tracks["rig_bounds"][j], rtol=0, atol=1.e-5):
            return None
        for label, tri in pieces.items():
            result[label + "." + side] = tri @ rot.T + offset
            landmarks.append(_landmarks(tri.reshape(-1, 3)) @ rot.T + offset)
    return result, np.vstack(landmarks)


def _landmarks(points):
    lo, hi = points.min(0), points.max(0)
    # Stay inside the box. Full extents of neighbouring bones overlap.
    delta = np.diag((hi-lo)/3)
    return (lo+hi)*.5 + np.vstack((delta, -delta))


def _closest(p, tri):
    """Closest points including all boundary segments and degenerate triangles."""
    p = np.asarray(p)
    points = p.reshape(-1, 1, 3)
    a, b, c = tri.transpose(1, 0, 2)
    n = np.cross(b-a, c-a)

    def dot(u, v):
        return np.einsum("...i,...i->...", u, v)

    n2 = dot(n, n)
    good = np.broadcast_to(n2 > 1.e-30, (len(points), len(a))).copy()
    candidates = []
    for v, w in ((a, b), (b, c), (c, a)):
        e = w-v
        good &= dot(np.cross(e, points-v), n) >= 0
        t = np.clip(dot(points-v, e) / np.maximum(dot(e, e), 1.e-30), 0., 1.)
        candidates.append(v + t[..., None]*e)
    h = dot(points-a, n) / np.maximum(n2, 1.e-30)
    candidates.append(points - h[..., None]*n)
    xyz = np.concatenate(candidates, axis=1)
    diff = points-xyz
    distance = dot(diff, diff)
    # Exclude invalid projections without changing the edge/face tie order.
    distance[:, -len(a):][~good] = np.inf
    return xyz[np.arange(len(points)), distance.argmin(axis=1)].reshape(p.shape)


def _smooth(x, centers, delta):
    # Bound the gradient of the displacement. A free tendon can follow the
    # corrected attachment without collapsing to the bone surface itself.
    radius = np.maximum(.012, 4*np.linalg.norm(delta, axis=1))
    d = cdist(x, centers, "sqeuclidean") / radius**2
    w = np.maximum(0., 1-d)**2
    return (w @ delta)/np.maximum(w.sum(axis=1, keepdims=True), 1)


def _clearance(x, surfaces):
    """Ease material buried by differences in the shape of individual bones."""
    centers, delta = [], []
    for tri in surfaces.values():
        lo, hi = tri.min(axis=(0, 1)), tri.max(axis=(0, 1))
        inside = x[np.all((x > lo+.002) & (x < hi-.002), axis=1)]
        # Limit point/triangle temporaries even when many points overlap.
        batch = max(1, 16384//len(tri))
        for start in range(0, len(inside), batch):
            points = inside[start:start+batch]
            # Require an almost complete signed solid angle. This also avoids
            # treating a nearby gap between separate bones as an interior.
            d = tri[None]-points[:, None, None]
            a, b, c = (d/np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1.e-12)).transpose(2, 0, 1, 3)
            angle = np.arctan2((a*np.cross(b, c)).sum(axis=2), 1+(a*b+b*c+c*a).sum(axis=2))
            p = points[np.abs(angle.sum(axis=1)) > .95*2*np.pi]
            if not len(p):
                continue
            for center, v in zip(p, _closest(p, tri)-p):
                depth = np.linalg.norm(v)
                if depth > .002:
                    centers.append(center)
                    delta.append(v*(1-.002/depth))
    if centers:
        x += _smooth(x, np.array(centers), np.array(delta))
    return x


def _bindings(markers, ref, side):
    """Use labelled insertions first. Return inferred positions separately.

    The atlas only labels one side of some paired intrinsic muscles. Other
    multi-slip structures have a missing label between two adjacent rays.
    Both cases still require a local material patch on the named bone.
    """
    series = {}
    for label, (parent, p) in markers.items():
        name, _, role = label.rpartition(".")
        if not role or role[0] not in "oe":
            continue
        if parent not in ref:
            if (parent.endswith((".l", ".r")) and parent[-1] != side and
                    parent[:-1]+side in ref and label[:-1]+side not in markers):
                yield name, role[0], parent[:-1]+side, p*[1., 1., -1.], True
            continue
        yield name, role[0], parent, p, False
        if " phalanx " not in parent or role[0] != "e":
            continue
        kind, _, tail = parent.partition(" phalanx of ")
        ray = _RAYS.index(tail.split()[0])
        v = ref[parent]
        series.setdefault((name, kind), {})[ray] = (p-v.min(0))/np.ptp(v, axis=0)
    for (name, kind), rows in series.items():
        for ray in range(1, len(_RAYS)-1):
            if ray in rows or ray-1 not in rows or ray+1 not in rows:
                continue
            target = f"{kind} phalanx of {_RAYS[ray]} finger of foot.{side}"
            if target in ref:
                v = ref[target]
                p = v.min(0) + np.ptp(v, axis=0)*.5*(rows[ray-1]+rows[ray+1])
                yield name, "e", target, p, True


def _contacts(atlas, bindings, sections, source, surfaces, xyz, fitted, patches):
    """Move labelled material tips, leaving adjacent free tendon mobile."""
    shared = {"Triceps surae muscle": "Calcaneal tendon",
              "Extensor digitorum longus": "Tendon of extensor digitorum longus"}
    shifts = {}
    for name, role, parent, marker, inferred in bindings:
        separate = role == "e" and name in shared
        if separate:
            name = shared[name]
        section = sections.get(name + "." + parent[-1])
        if section is None:
            continue
        i, sl = section
        p = xyz[sl]
        distance = np.linalg.norm(p-marker, axis=1)
        nearest = int(distance.argmin())
        if distance[nearest] > (.005 if inferred else .008):
            continue
        # A long marker can lie far from the material or refer to a
        # different slip. Require proximity to the named atlas bone too.
        b = source[parent]
        tri = atlas["vertices"][atlas["faces"][slice(*atlas["face_bounds"][b])]].astype(float)
        if np.linalg.norm(_closest(p[nearest], tri) - p[nearest]) > .004:
            continue
        center = fitted[sl][nearest]
        delta = _closest(center, surfaces[parent]) - center
        if np.linalg.norm(delta) > .010:
            continue
        # Direct labels are already transported by lab_tissue.describe.
        if separate or inferred:
            patch = np.flatnonzero(distance <= min(distance[nearest]+.0015, .008))
            patches.setdefault(i, []).append((role, parent, patch+sl.start))
        shifts.setdefault(sl.start, []).append((p, nearest, delta))
    for start, rows in shifts.items():
        p = rows[0][0]
        indices = [index for _, index, _ in rows]
        delta = np.array([d for _, _, d in rows])
        fitted[start:start+len(p)] += _smooth(p, p[indices], delta)


def _drive(ref, side, span, xyz, idx, weights, bones):
    """Blend over the curved metatarsal head line in atlas coordinates.

    Proximity to a phalanx alone lets the toe joint pull the plantar arch
    into the metatarsals. Transition across the heads and fade back into
    the original shank and ankle weights above the bottom of the talus.
    """
    from .lab_atlas import _ramp
    sign = 1 if side == "r" else -1
    heads = []
    for ray in _RAYS:
        v = ref[f"{ray.title()} metatarsal bone.{side}"]
        heads.append(v[v[:, 0] > v[:, 0].max() - .05*span].mean(0))
    heads = np.array(heads)
    lateral = heads[:, 2]*sign
    if np.any(np.diff(lateral) <= 0):
        return
    p = xyz[idx]
    hinge = np.interp(p[:, 2]*sign, lateral, heads[:, 0])
    height = ref["Talus."+side][:, 1].min()
    below = _ramp((height + .15*span - p[:, 1])/(.17*span))
    onto = _ramp(.5 + (p[:, 0]-hinge)/(.27*span))
    weights[idx] *= 1-below[:, None]
    weights[idx, bones.index("calcn_"+side)] += below*(1-onto)
    weights[idx, bones.index("toes_"+side)] += below*onto


def register_feet(rig, tracks, atlas, ids, xyz, fitted, weights, bones, patches):
    from .lab_atlas import _binding_markers, _ramp
    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    sections = {atlas["keys"][i]: (i, slice(lo, lo+n))
                for i, lo, n in zip(ids, np.cumsum(counts)-counts, counts)}
    source = {atlas["keys"][i]: i for i in np.flatnonzero(atlas["kinds"] == "bone")}
    markers = _binding_markers(atlas)
    for side in ("r", "l"):
        names = [kind+"_"+side for kind in _SHAPES]
        if not set(names) <= set(bones):
            continue
        try:
            result = _surfaces(rig, tracks, side)
        except (KeyError, ValueError, TypeError, IndexError, AttributeError):
            continue
        if result is None:
            continue
        surfaces, y = result
        if not surfaces.keys() <= source.keys():
            continue
        ref = {k: atlas["vertices"][slice(*atlas["vertex_bounds"][source[k]])] for k in surfaces}
        # Use one field through every bone and slip. The two independent
        # OpenSim body boxes cannot encode the arch or individual toe rays.
        x = np.vstack([_landmarks(v) for v in ref.values()])
        span = np.ptp(x[:, 0])
        if span <= 0:
            continue
        talus = ref["Talus."+side]
        height = talus[:, 1].mean()
        # Do not crop at the last non-zero weight. Crossing that threshold
        # on opposite ends of an edge would make the neutral map discontinuous.
        distal = np.repeat((atlas["sides"][ids] == side) & (atlas["regions"][ids] == "下肢"), counts)
        idx = np.flatnonzero(distal & (xyz[:, 1] < height + .4*span))
        if not len(idx):
            continue
        blend = 1-_ramp((xyz[idx, 1:2]-height)/(.4*span))
        # The foot spline has no control points above the ankle. Limit its
        # extrapolation by the existing, smoothly varying shank influence.
        shank = "tibia_"+side
        if shank in bones:
            blend *= np.clip(1-weights[idx, bones.index(shank), None], 0., 1.)
        spline = RBFInterpolator(x/span, y, smoothing=.05**2)
        fitted[idx] += blend*(spline(xyz[idx]/span)-fitted[idx])
        fitted[idx] = _clearance(fitted[idx], surfaces)
        _contacts(atlas, _bindings(markers, ref, side), sections, source, surfaces, xyz, fitted, patches)
        _drive(ref, side, span, xyz, idx, weights, bones)
