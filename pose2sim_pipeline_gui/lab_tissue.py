"""Per-trial tissue bindings. All locations in neutral ground, in metres.

Keep the atlas topology for rendering and picking. The coarser graph uses
only connected patches of the same piece and never merges adjacent sheets.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import re

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import cKDTree

from .lab_anatomy import TRACK_GROUPS, available


def lengths(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


@dataclass(frozen=True)
class Tissue:
    key: str
    vertices: slice
    family: str
    parents: tuple
    paths: tuple
    anchors: tuple
    axis: np.ndarray
    tendon_faces: int


def _family(name, rigid, tendon):
    if rigid:
        return "rigid"
    if tendon:
        return "membrane" if re.search("aponeurosis|tract|alba", name, re.I) else "tendon"
    if re.search("rectus femoris|vastus|deltoid|gastrocnemius|soleus|interosseous|pennate", name, re.I):
        return "pennate"
    if re.search("abdom|latissimus|pectoralis|serratus|trapezius|gluteus|oblique|platysma|"
                 "diaphragm|rhomboid|infraspinatus|subscapularis|iliacus", name, re.I):
        return "sheet"
    return "bundle"


def limb_patches(atlas, ids, xyz, weights, bones):
    """Identify material contacts on long bones in the *unposed* atlas.

    A common tendon may have several meshes but only one marker. Conversely
    the centre of a long insertion can lie well inside the free muscle belly.
    Restrict candidates by label, side, region and proximity to samples on
    the labelled bone. The fitted muscle and bone then share the same map.
    """
    from .lab_atlas import _frame, _ramp
    from .lab_bone_atlas import load_bones

    if "attachment_bounds" not in atlas:
        return {}
    origins = {
        "Common extensor tendon": ("Extensor carpi radialis brevis", "Extensor digitorum",
                                   "Extensor digiti minimi", "Humeral head of extensor carpi ulnaris"),
        "Common flexor tendon": ("Humeral head of flexor carpi ulnaris", "Flexor carpi radialis",
                                 "Palmaris longus muscle", "Humero-ulnar head of flexor digitorum superficialis"),
        "Pronator teres": ("Superficial head of pronator teres",),
        "Extensor carpi ulnaris": ("Ulnar head of extensor carpi ulnaris",),
    }
    meshes = load_bones()
    trees, patches = {}, {}
    centers = dict(zip(atlas["attachment_keys"], atlas["attachment_centers"]))
    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    sections = {atlas["keys"][i]: (i, slice(lo, lo+n))
                for i, lo, n in zip(ids, np.cumsum(counts)-counts, counts)}
    for key, parent, bounds in zip(atlas["attachment_keys"], atlas["attachment_bones"], atlas["attachment_bounds"]):
        name, _, label = key.rpartition(".")
        body, _, side = parent.rpartition(".")
        if parent not in meshes or body not in ("Femur", "Tibia", "Fibula", "Humerus", "Radius", "Ulna"):
            continue
        frame = _frame(body, side)
        if frame not in bones or not label:
            continue
        # Only the short epicondylar origins can override the initial
        # blend. A humeral shaft label can approach the olecranon. Its
        # falloff must not pull the distal triceps off the fitted ulna.
        span = np.ptp(bounds, axis=0).max()
        elbow = body == "Humerus" and label[0] == "o" and span < .100
        if not elbow and span < .045:
            continue
        j = bones.index(frame)
        for target in origins.get(name, (name,)) if label[0] == "o" else (name,):
            section = sections.get(target + "." + side)
            if section is None:
                continue
            i, sl = section
            q, w = xyz[sl], weights[sl]
            if not np.any(w[:, j]):
                continue
            if parent not in trees:
                v, f, _ = meshes[parent]
                trees[parent] = cKDTree(np.vstack((v, v[f].mean(axis=1))))
            # Margins in metres in the fixed source atlas. Adjacent slips
            # may end above the small common epicondylar label.
            margin = .012 if elbow else .004
            region = np.all((q >= bounds[0]-margin) & (q <= bounds[1]+margin), axis=1)
            if elbow and name in origins:
                region = (q[:, 1] >= bounds[0, 1]-.004) & (lengths(q-bounds.mean(axis=0)) < .036)
            fan = name == "Adductor magnus" and body == "Femur"
            if not elbow and not fan:
                # Where two bones meet, proximity to a shaft alone cannot
                # distinguish an attachment from a sliding tendon.
                region &= w[:, j] > .995
            core = np.flatnonzero(region & (trees[parent].query(q)[0] <= .0035))
            if not len(core):
                continue
            if fan:
                # The fan spans most of the shaft. Measure both distances
                # along its mesh so adjacent folds do not short-circuit
                # the transfer. Keep disconnected pieces on their old map.
                marker = centers.get(name + ".o" + side)
                if marker is None:
                    continue
                faces = atlas["faces"][slice(*atlas["face_bounds"][i])] - atlas["vertex_bounds"][i, 0]
                u, v = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
                u, v = np.unique(np.sort(np.column_stack((u, v)), axis=1), axis=0).T
                graph = csr_matrix((lengths(q[u]-q[v]), (u, v)), shape=(len(q), len(q)))
                distance = lengths(q-marker)
                ends = np.flatnonzero(distance <= distance.min()+.0015)
                d = dijkstra(graph, directed=False, indices=ends, min_only=True)
                r = dijkstra(graph, directed=False, indices=core, min_only=True)
                gain = np.divide(d, r+d, out=np.zeros_like(r), where=np.isfinite(r+d) & (r+d > 0))
                gain[core] = 1.
            else:
                r = cKDTree(q[core]).query(q)[0]
                gain = 1 - _ramp(r/.048)
                if not elbow:
                    gain *= _ramp((w[:, j]-.85)/.145)
            w *= 1-gain[:, None]
            w[:, j] += gain
            patches.setdefault(i, []).append((label[0], parent, core+sl.start))
    return patches


def describe(skin, ids, xyz, weights, bones, motion, girdle):
    """Resolve anatomical labels, mesh material, drive bones and attachment areas.

    A label on another bone, or one far from this surface, cannot pin it.
    Missing material stays unlabelled. Rigid here means a single tracked body.
    """
    from .lab_atlas import _binding_markers, _frame

    atlas = skin.atlas
    markers = _binding_markers(atlas)
    bounds = dict(zip(atlas["attachment_keys"], atlas.get("attachment_bounds", ())))
    by_key = {}
    for label, (parent, point) in markers.items():
        match = re.fullmatch(r"(.+)\.([oe])\d*([rl])", label)
        if match:
            name, role, side = match.groups()
            by_key.setdefault(name + "." + side, []).append((role, parent, point, bounds.get(label)))
    groups = {}
    for unit in available(skin.tracks):
        groups.setdefault((unit.group, unit.side), []).append(unit.key)
    # Transporting a footprint is the responsibility of the predictor. The
    # constraint solver has zero inverse mass there, including shared ends.
    fixed = np.zeros(len(xyz), bool)
    moving = set()
    if motion:
        for part, _, _, _, w in motion.bindings:
            fixed[part] |= w[:, 0] >= .99999
            moving.add(part.start)
    if girdle:
        for part, _, w in girdle.bindings:
            fixed[part] |= w[:, 0] >= .99999
            moving.add(part.start)
    if skin.upper is not None:
        fixed[skin.upper.fixed] = True
    data = {}
    start = face = 0
    tendon = np.zeros(len(xyz), bool)
    tendon[skin.faces[skin.tendon]] = True
    for i in ids:
        n = int(np.diff(atlas["vertex_bounds"][i])[0])
        nf = int(np.diff(atlas["face_bounds"][i])[0])
        section = slice(start, start+n)
        name, key, side = (str(atlas[k][i]) for k in ("names_en", "keys", "sides"))
        p = xyz[section]
        w = weights[section]
        parents = tuple(str(bones[k]) for k in np.flatnonzero(w.max(axis=0) >= .002))
        routes = tuple(groups.get((TRACK_GROUPS.get(name), side), ()))
        anchors = list((skin.limb_patches or {}).get(i, ()))
        if name == "Rectus abdominis muscle" and "pelvis" in parents:
            # The long seam label is not a pubic insertion. Resolve the
            # tendon tip against the ipsilateral hip in the source atlas.
            parent = "Hip bone." + side
            hip = np.flatnonzero(atlas["keys"] == parent)
            if len(hip) == 1:
                surface = atlas["vertices"][slice(*atlas["vertex_bounds"][hip[0]])]
                faces = atlas["faces"][slice(*atlas["face_bounds"][hip[0]])]
                tree = cKDTree(np.vstack((surface, atlas["vertices"][faces].mean(axis=1))))
                tip = np.flatnonzero((p[:, 1] < p[:, 1].min() + .025) & tendon[section])
                patch = tip[tree.query(p[tip])[0] < .006]
                if len(patch):
                    anchors.append(("e", parent, start + patch))
        for _, _, vertices in anchors:
            fixed[vertices] = True
        endpoints = {}
        labels = list(by_key.get(key, ()))
        for shared in ("Biceps brachii muscle", "Triceps brachii muscle", "Deltoid muscle"):
            if shared.split(" muscle")[0].lower() in name.lower():
                labels.extend(item for item in by_key.get(shared + "." + side, ()) if item[0] == "e")
        for role, parent, point, region in labels:
            # A longitudinal seam spanning the full muscle is not a point
            # insertion. Its centroid can lie in the freely moving belly.
            if region is not None and np.any(np.ptp(region, axis=0) >= .90*np.max(np.ptp(p, axis=0))):
                continue
            distance = lengths(p-point)
            if distance.min() > .018:
                continue
            body = _frame(parent.removesuffix("." + side), side)
            if body not in parents and not parent.startswith(("Clavicle.", "Scapula.")):
                continue
            # Do not infer a rigid contact from a remote marker on a
            # composite belly. Pin the small material patch, not its tendon.
            patch = np.flatnonzero((distance <= distance.min() + .0015) & (distance <= .008))
            if len(patch):
                fixed[start + patch] = True
                anchors.append((role, parent, start + patch))
            endpoints.setdefault(role, []).append(skin.neutral[start + int(distance.argmin())])
        # Use both labelled ends if possible. The long principal axis gives
        # only a deformation direction where no independent path was captured.
        q = skin.neutral[section]
        if "o" in endpoints and "e" in endpoints:
            axis = np.mean(endpoints["e"], axis=0) - np.mean(endpoints["o"], axis=0)
        else:
            axis = np.zeros(3)
        if np.linalg.norm(axis) < .005:
            centered = q-q.mean(axis=0)
            axis = np.linalg.eigh(centered.T @ centered)[1][:, -1]
        axis = np.asarray(axis / np.linalg.norm(axis), dtype="f4")
        nt = int(skin.tendon[face:face+nf].sum())
        family = _family(name, len(parents) == 1 and start not in moving, nt == nf)
        if family == "rigid" or key == "Linea alba":
            fixed[section] = True
        data[int(i)] = Tissue(key, section, family, parents, routes, tuple(anchors), axis, nt)
        start += n
        face += nf
    return data, tendon, fixed


@dataclass
class Footprints:
    indices: np.ndarray
    frames: np.ndarray
    local: np.ndarray
    affected: np.ndarray
    transfer: csr_matrix

    @classmethod
    def prepare(cls, skin, tissues):
        from .lab_atlas import _frame
        names = list(skin.tracks["rig_names"])
        locked = np.zeros(len(skin.neutral), bool)
        if skin.upper is not None:
            locked[skin.upper.fixed] = True
        pins, parents, vertices, offsets, weights = [], [], [], [], []
        for i, tissue in tissues.items():
            if not tissue.anchors or tissue.family == "rigid":
                continue
            side = skin.atlas["sides"][i]
            attachments = {}
            for _, parent, patch in tissue.anchors:
                # The shoulder predictor already moves scapular and
                # clavicular points in their own supplementary frames.
                if parent.startswith(("Clavicle.", "Scapula.")):
                    continue
                frame = _frame(parent.removesuffix("." + side), side)
                if frame in names:
                    for p in patch:
                        if not locked[p]:
                            attachments[p] = names.index(frame)
            if not attachments:
                continue
            ids = np.array(list(attachments))
            section = tissue.vertices
            x = skin.neutral[section]
            radius = np.clip(np.ptp(x, axis=0).max()*.32, .012, .05)
            distance, near = cKDTree(skin.neutral[ids]).query(x, k=[1,2,3,4])
            # Compact, interpolating partition. The correction equals the
            # exact parent error at each pin, with a smooth falloff.
            w = np.clip(1-(distance/radius)**2, 0., 1.)**2 / np.maximum(distance, 1.e-7)**2
            w /= (w.sum(axis=1, keepdims=True) + 4./radius**2)
            w[locked[section]] = 0.
            row, col = np.nonzero(w)
            vertices.extend(row+section.start)
            offsets.extend(near[row,col]+len(pins))
            weights.extend(w[row,col])
            pins.extend(ids)
            parents.extend(attachments.values())
        if not pins:
            return None
        active, rows = np.unique(vertices, return_inverse=True)
        transfer = csr_matrix((np.asarray(weights, "f4"), (rows.ravel(), offsets)),
                              shape=(len(active),len(pins)))
        local = np.column_stack((skin.neutral[pins], np.ones(len(pins),"f4")))
        return cls(np.asarray(pins), np.asarray(parents), local, active, transfer)

    def apply(self, moves, p):
        target = np.einsum("ijk,ik->ij", moves[self.frames], self.local)
        p[self.affected] += self.transfer @ (target-p[self.indices])
        p[self.indices] = target


def _unique_links(a, b, n):
    keys = np.minimum(a, b).astype("i8") * n + np.maximum(a, b)
    keys = np.unique(keys[a != b])
    return np.column_stack((keys//n, keys % n)).astype("i4")


def _struts(points, groups, kinds, tendon):
    """Interior ties and closed tetrahedral controls from transverse sections.

    Build independent bundles within each component. Wide sheets retain
    shear links along the triangulation rather than a fictitious solid core.
    Pennate fibres tie into nearby tendon controls when a tendon is labelled.
    """
    ties, volumes = [], []
    order = np.argsort(groups, kind="stable")
    for js in np.split(order, np.flatnonzero(np.diff(groups[order])) + 1):
        if len(js) < 4:
            continue
        tissue = kinds[js[0]]
        if tissue.family not in ("pennate", "bundle"):
            continue
        q = points[js]
        if tissue.family == "pennate":
            ts, muscle = js[tendon[js]], js[~tendon[js]]
            if len(ts) and len(muscle):
                d, ii = cKDTree(points[ts]).query(points[muscle])
                ok = d < .048
                ties.extend(zip(muscle[ok], ts[ii[ok]]))
        proj = q @ tissue.axis
        bins = ((proj-proj.min()) / .032).astype(int)
        for b in np.unique(bins):
            ring = js[bins == b]
            if len(ring) < 3:
                continue
            r = points[ring]
            a = ring[np.argmax(lengths(r-r.mean(axis=0)))]
            c = ring[np.argmax(lengths(r-points[a]))]
            normal = np.cross(points[c]-points[a], r-points[a])
            area = lengths(normal)
            if area.max() < .000060:
                continue
            k = area.argmax()
            h = normal[k] / area[k]
            near = js[np.abs(bins-b) == 1]
            if len(near) == 0:
                continue
            height = (points[near]-points[a]) @ h
            j = np.argmax(abs(height))
            if abs(height[j]) < .006:
                continue
            i, last = ring[k], near[j]
            volumes.append((a, c, i, last) if height[j] > 0 else (a, i, c, last))
            ties.extend(((a, c), (a, i), (i, c)))
    return np.asarray(ties, dtype="i4").reshape(-1, 2), np.asarray(volumes, dtype="i4").reshape(-1, 4)


def query_workers(rows):
    """Leave capacity for replay and avoid splitting small query batches."""
    return max(1, min(4, (os.cpu_count() or 1)//2, rows//8192))


def _embedding(vertices, groups, control, members, fixed, scale):
    """Partition of unity with a physical fade at immobile footprints.

    A one-edge transition can be a fraction of a millimetre in a tendon or
    centimetres in a broad belly. Derive both radii in fitted model space.
    Equal distances use a compact kernel that vanishes at the last neighbour.
    """
    coords = np.column_stack((vertices, groups * 4.))
    cells = np.column_stack((control, members * 4.))
    movable = np.flatnonzero(~fixed)
    workers = query_workers(len(movable))
    clearance = np.ones(len(movable))
    if fixed.any():
        dist = cKDTree(coords[fixed]).query(coords[movable], k=1, distance_upper_bound=.032*scale,
                                          workers=workers)[0]
        clearance = np.minimum(1., dist/(.032*scale))
        clearance = clearance**2 * (3-2*clearance)
    dist, near = cKDTree(cells).query(coords[movable], k=13, workers=workers)
    # Supports with fewer than 12 controls have zero weight at missing neighbours.
    near = np.minimum(near, len(cells)-1)
    radius = np.minimum(np.maximum(.032 * scale, dist[:, 0]+.014*scale), dist[:, -1]+1.e-8)
    w = np.maximum(0., 1.-(dist[:, :-1]/radius[:, None])**2)**2
    w *= (clearance/w.sum(axis=1))[:, None]
    transfer = csr_matrix((w.ravel().astype("f4"), (np.repeat(movable, 12), near[:, :-1].ravel())),
                          shape=(len(vertices), len(control)))
    transfer.eliminate_zeros()
    return transfer


@dataclass
class Lattice:
    sample: csr_matrix
    spread: csr_matrix
    location: np.ndarray
    owner: np.ndarray
    movable: np.ndarray
    tendon: np.ndarray
    links: np.ndarray
    material: np.ndarray
    volumes: np.ndarray
    scale: float
    contact: np.ndarray


def _model_extent(skin):
    bounds = getattr(skin, "tracks", {}).get("rig_bounds")
    if (bounds is None or bounds.ndim != 3 or bounds.shape[1:] != (2, 3)
            or not len(bounds) or not np.isfinite(bounds).all() or np.ptp(bounds[..., 1]) <= 0):
        return skin.neutral
    return bounds.reshape(-1, 3)


def model_scale(skin):
    return float(np.clip(np.ptp(_model_extent(skin)[:, 1])/1.65, .52, 1.65))


def _grid(skin, scale):
    # Register the sampling grid to the skeleton. Correcting one tendon
    # should not repartition the control cells of every other tissue.
    origin = _model_extent(skin).min(axis=0)
    cells = np.floor((skin.neutral - origin) / (.025 * scale)).astype("i8")
    # Soft tissue can extend beyond the skeleton. Translate integer labels
    # only, keeping the partition fixed and all mixed-radix digits positive or zero.
    return cells - cells.min(axis=0)


def lattice(skin, tissues, owner, tendon, fixed):
    """Restrict the predictor to material cells. Prolong *displacements* only."""
    x, faces = skin.neutral, skin.faces
    i, j = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    adjacency = coo_matrix((np.ones(len(i), "f4"), (i, j)), shape=(len(x),)*2).tocsr()
    adjacency += adjacency.T
    _, component = connected_components(adjacency, directed=False)
    scale = model_scale(skin)
    grid = _grid(skin, scale)
    cell = component.astype("i8")
    for col in grid.T:
        cell = cell * (col.max()+1) + col
    # Separate tendon and belly controls even for the same spatial cell.
    _, first, index = np.unique(cell*2 + tendon, return_index=True, return_inverse=True)
    index = index.ravel()
    n = len(first)
    vertices = np.arange(len(x), dtype="i4")
    sample = csr_matrix((np.ones(len(x), "f4"), (index, vertices)), shape=(n, len(x)))
    sample = diags((1./np.bincount(index)).astype("f4")) @ sample
    positions = sample @ x
    free = (sample @ (~fixed).astype("f4")).clip(0, 1)
    members = owner[first]
    labels = [tissues[int(i)] for i in members]
    mask = tendon[first]
    ties, volume = _struts(positions, component[first], labels, mask)
    pairs = _unique_links(np.r_[index[i], ties[:, 0]], np.r_[index[j], ties[:, 1]], n)
    a, b = pairs.T
    delta = positions[a] - positions[b]
    rest = lengths(delta)
    ok = (rest > .001) & ((free[a]+free[b]) > .001)
    a, b, rest = a[ok], b[ok], rest[ok]
    axis = np.array([t.axis for t in labels])
    axial = np.abs((delta[ok]*axis[a]).sum(axis=1)) / rest
    # Dimensionless compliance for a static solve (fixed pseudo-step).
    # Tendon resists tension much more than buckling. Transverse links
    # permit belly expansion. The fibre axis is a material direction.
    sheet = np.array([t.family in ("sheet", "membrane") for t in labels])
    tendon_edge = mask[a] & mask[b]
    material = np.column_stack((rest, np.where(tendon_edge, .012,
                                np.where(sheet[a], .26, .8-.55*axial)), tendon_edge)).astype("f4")
    transfer = _embedding(x, component, positions, component[first], fixed, scale)
    # The alba is reconstructed from the final wall and cannot exert
    # independent contact forces on its own drivers.
    contact = np.array([item.key != "Linea alba" for item in labels])
    return Lattice(sample, transfer, positions, members, free, mask, pairs[ok], material, volume, float(scale), contact)
