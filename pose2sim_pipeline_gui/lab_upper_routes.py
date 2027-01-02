"""Display-space shoulder guides. The measured path arrays are read only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .lab_atlas import _binding_markers, _ramp, make_fitter
from .lab_route_guides import resample
from .lab_shoulder import shoulder_motion


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _unit(x):
    return x / np.maximum(_norm(x)[..., None], 1.e-10)


def _edges(faces):
    pairs = np.stack((faces, np.roll(faces, 1, axis=1)), axis=-1).reshape(-1, 2)
    return np.unique(np.sort(pairs, axis=1), axis=0).T


@dataclass
class _Tendon:
    part: np.ndarray
    samples: np.ndarray
    mobility: np.ndarray

    def apply(self, frame, points):
        points[self.part] = self.samples[frame]


def _long_head(side, part, faces, source, neutral, marker, fitter, centre, arm, scapula, stop):
    """Slide the tendon around the head, grading rotation by mesh distance.

    Axial projection alone gives almost the entire proximal tendon the
    excursion of its scapular origin. The atlas itself supplies the turn
    across the articular head and the descending groove on this humerus.
    """
    i, j = _edges(faces)
    graph = csr_matrix((_norm(source[i] - source[j]), (i, j)), shape=(len(source),) * 2)
    start = _norm(source - marker).argmin()
    distance = dijkstra(graph, directed=False, indices=start)
    if _norm(source[start] - marker) > .010 or not np.isfinite(distance).all() or distance.max() < .14:
        return None
    keep = np.flatnonzero(distance < .14)
    s = distance[keep, None]
    tip = _ramp((.030 - s) / .023)
    wrap = _ramp((.100 - s) / .095)
    fade = _ramp((.140 - s) / .05)
    # Express both endpoints in the same fitted arm frame. The unwrapped
    # part of the tendon and the forearm retain the regular skinning.
    humerus, blade = "Humerus." + side, "Scapula." + side
    h = fitter(humerus, source[keep]) - centre
    a = fitter(humerus, marker) - centre
    lead = fitter(blade, marker)
    attachment = fitter(blade, source[keep])
    turn = arm[:, :, :3].transpose(0, 2, 1) @ scapula[:, :, :3]
    # Both rotations leave the same GH centre fixed (shoulder_motion).
    b = turn @ (lead - centre)
    if not .010 < _norm(a) < .050 or not .010 < _norm(lead - centre) < .050:
        return None
    u, v = _unit(a), _unit(b)
    cosine = np.clip(v @ u, -1., 1.)
    if np.any(cosine < -.9999):
        # The side of the sphere to travel around would be ambiguous.
        return None
    axis = _unit(np.cross(u, v))
    angle = np.arccos(cosine)
    samples = np.empty((len(arm), len(keep), 3), np.float32)
    base = neutral[keep] - centre
    radius = _norm(h)[:, None] + wrap * (_norm(attachment - centre) - _norm(h))[:, None]
    groove = _norm(h[:, [0, 2]])
    for first in range(0, len(arm), 512):
        if stop.is_set():
            return None
        block = slice(first, first + 512)
        k = axis[block, None, :]
        phase = angle[block, None, None] * wrap
        cross = np.cross(k, h)
        arc = h + np.sin(phase) * cross + (1 - np.cos(phase)) * np.cross(k, cross)
        guide = _unit(arc) * radius
        # Below the articular head the guide changes from a sphere to
        # the fitted groove. Limit inward travel as the arm rotates.
        lateral = guide[:, :, [0, 2]]
        gain = _ramp((groove - _norm(lateral)) / .008) * _ramp(-guide[:, :, 1] / .012)
        guide[:, :, [0, 2]] += _unit(lateral) * (.004 * gain[..., None])
        exact = (attachment - centre) @ turn[block].transpose(0, 2, 1)
        local = base + fade * (guide + tip * (exact - guide) - base)
        samples[block] = ((local + centre) @ arm[block, :, :3].transpose(0, 2, 1)
                          + arm[block, :, 3][:, None, :])
    # A guide constrains the large-scale route, not every edge of a bend.
    # Keep the scapular footprint exact and gradually allow local strain
    # relief on the wrapped portion before the guide fades into the belly.
    mobility = .5 * (1. - tip[:, 0]) * fade[:, 0]
    return _Tendon(part.start + keep, samples, mobility.astype("f4"))


def _back_guides(tracks, side, centre, arm, torso, stop):
    """Use same-side LD paths as displacements, retaining the atlas offset."""
    if not all(k in tracks for k in ("anatomy_points", "anatomy_bounds", "anatomy_length_mm",
                                      "anatomy_neutral_points", "anatomy_neutral_bounds")):
        return None
    reference, movement = [], []
    mismatch = tracks.get("anatomy_wrap_disagreement_m")
    for row, name in enumerate(tracks.get("anatomy_keys", ())):
        if stop.is_set():
            return None
        if not name.startswith("LD_") or not name.endswith("_" + side):
            continue
        if mismatch is not None:
            from .lab_anatomy import _STATION_ATOL
            if row >= len(mismatch) or not mismatch[row] <= _STATION_ATOL:
                continue
        if not np.isfinite(tracks["anatomy_length_mm"][row]).all():
            continue
        bounds = tracks["anatomy_neutral_bounds"][row:row + 1]
        rest = resample(tracks["anatomy_neutral_points"], bounds, count=5)
        if rest is None:
            continue
        # Thoracic and lumbar paths in the same model can run in opposite
        # directions. Verify the endpoint against the actual moving arm.
        path = resample(tracks["anatomy_points"], tracks["anatomy_bounds"][row], count=5)
        if path is None or len(path) != len(arm):
            continue
        if _norm(rest[0, 0] - centre) > _norm(rest[0, -1] - centre):
            rest, path = rest[:, ::-1], path[:, ::-1]
        if _norm(rest[0, 0] - centre) > .09:
            continue
        error = _norm(path[:, 0] - arm @ np.append(rest[0, 0], 1.))
        if not np.all(error < .003):
            continue
        reference.append(rest[0])
        movement.append(path - (rest @ torso[:, :, :3].transpose(0, 2, 1)
                                + torso[:, :, 3][:, None, :]))
    if not reference:
        return None
    return np.concatenate(reference), np.concatenate(movement, axis=1)


@dataclass
class _Sheet:
    indices: np.ndarray
    influence: np.ndarray
    shifts: np.ndarray

    def apply(self, frame, points):
        points[self.indices] += self.influence @ self.shifts[frame]


def _sheet(part, faces, neutral, contact, slip, anchor, traction, blade, guides, arm, scapula, torso):
    """Transfer the fold to the back along adjacent fibres, without seams."""
    paths, motion = guides
    delta = neutral[:, None] - paths
    weights = np.exp(-np.einsum("ijk,ijk->ij", delta, delta) / .045**2)
    weights /= np.maximum(weights.sum(1, keepdims=True), 1.e-12)
    dist = _norm(neutral - anchor[traction.argmax(), :3])[:, None]
    blend = _ramp((.21 - dist) / .12) * _ramp((.85 - blade) / .7)
    blend[contact | slip] = 0.
    gain = np.clip(1 - (dist - .018) / .15, 0., 1.) ** 1.5
    # Keep lumbar/pelvic skinning. Replace only the arm and scapular
    # displacement terms already added by _ShoulderMotion and _Girdle.
    base = np.column_stack((anchor * traction, np.column_stack((neutral, np.ones(len(dist)))) * blade))
    field = np.column_stack((base * (1 - blend), weights * blend * (1 - gain)))
    field[:, :4] += anchor * (blend * gain)
    i, j = _edges(faces)
    adjacency = csr_matrix((1 / np.maximum(_norm(neutral[i] - neutral[j]), .001)**2,
                            (i, j)), shape=(len(dist),) * 2)
    adjacency += adjacency.T
    average = diags(1 / np.maximum(adjacency.sum(1).A1, 1)) @ adjacency
    free = _ramp((1 - np.maximum(traction, blade)) / .20) * _ramp((.18 - dist) / .055)
    free[contact | slip] = 0.
    # Diffuse the small linear basis at registration, never per frame.
    for _ in range(12):
        field += free * (average @ field - field)
    field[:, :8] -= base
    active = np.flatnonzero(np.any(field != 0., axis=1))
    shifts = np.concatenate(((arm - torso).transpose(0, 2, 1),
                             (scapula - torso).transpose(0, 2, 1), motion), axis=1)
    return _Sheet(part.start + active, field[active].astype("f4"), shifts.astype("f4"))


@dataclass
class _Deltoid:
    indices: np.ndarray
    centre: np.ndarray
    arm: np.ndarray
    free: np.ndarray
    surplus: np.ndarray
    profile: tuple

    def apply(self, frame, points):
        # A smooth radial guide in the moving humerus frame keeps the three
        # separate heads over the shaft. Do not drag either attachment.
        pose = self.arm[frame]
        local = (points[self.indices] - pose[:, 3]) @ pose[:, :3] - self.centre
        radial = local[:, [0, 2]]
        radius = np.sqrt(np.sum(radial**2, axis=1) + .004**2)
        shell = np.interp(local[:, 1], *self.profile, left=0., right=0.)
        pressure = .002 * _ramp((shell - radius) / .008)
        excess = self.surplus * _ramp((radius - shell - .008) / .020)
        offset = self.free * (pressure - excess) / radius
        points[self.indices] += (radial * offset[:, None]) @ pose[:, [0, 2]].T


def _deltoid(bands, bone, centre, arm):
    # Build a conservative cross-section profile of this fitted humerus.
    rel = bone - centre
    y = np.linspace(-.14, .035, 36)
    radial = _norm(rel[:, [0, 2]])
    radii = [np.percentile(r, 75) if len(r) else 0.
             for r in (radial[np.abs(rel[:, 1] - level) < .009] for level in y)]
    indices, free, surplus = map(np.concatenate, zip(*bands))
    return _Deltoid(indices, centre, arm, free, surplus, (y, radii))


@dataclass
class UpperRoutes:
    routes: tuple
    fixed: np.ndarray

    def surface_mobility(self, mobility):
        for route in self.routes:
            if isinstance(route, _Tendon):
                mobility[route.part] = route.mobility

    def apply(self, index, points, normals):
        # The combined tissue solve rebuilds normals after all motion.
        for route in self.routes:
            route.apply(index, points)


def prepare(skin, stop, *, shoulder=None):
    """Prepare only compatible same-side guides. A missing route leaves its skin intact."""
    if stop.is_set() or skin.girdle is None or skin.shoulders is None:
        return None
    data, atlas = skin.tracks, skin.atlas
    names = list(data["rig_names"])
    torso = data["rig_moves"][:, names.index("torso")]
    moves, checks = shoulder_motion(data) if shoulder is None else shoulder
    marks = _binding_markers(atlas)
    fitter = make_fitter(data, atlas)
    bindings = {p.start: (a, w) for p, _, _, a, w in skin.shoulders.bindings}
    girdle = {p.start: w for p, _, w in skin.girdle.bindings}
    ids = np.flatnonzero(atlas["kinds"] != "bone")
    lengths = np.diff(atlas["vertex_bounds"][ids]).ravel()
    lookup = {atlas["keys"][i]: (i, slice(end - n, end))
              for i, end, n in zip(ids, lengths.cumsum(), lengths)}
    routes, fixed = [], []
    for side in "rl":
        body = "humerus_" + side
        if not checks[side]["usable"] or body not in fitter.shared:
            continue
        centre = data["rig_neutral"][names.index(body), :, 3]
        arm = data["rig_moves"][:, names.index(body)]
        blade = moves["scapula_" + side]
        bone = "Humerus." + side
        shaft = atlas["vertices"][slice(*atlas["vertex_bounds"][list(atlas["keys"]).index(bone)])]
        tree = cKDTree(shaft)
        bands = []
        for root in ("Long head of biceps brachii", "Latissimus dorsi muscle",
                     "Acromial part of deltoid muscle", "Clavicular part of deltoid muscle",
                     "Scapular spinal part of deltoid muscle"):
            if stop.is_set():
                return None
            key = root + "." + side
            if key not in lookup:
                continue
            i, part = lookup[key]
            if part.start not in bindings or part.start not in girdle:
                continue
            anchor, w = bindings[part.start]
            source = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
            neutral = skin.neutral[part]
            lo, hi = np.searchsorted(skin.owners, [i, i + 1])
            faces = skin.faces[lo:hi] - part.start
            if "deltoid" in root:
                free = 4 * w[:, 0] * (1 - w[:, 0])
                keep = np.flatnonzero(free > .001)
                ref = fitter(bone, source[keep]) - centre
                mixed = neutral[keep] - centre
                extra = _norm(mixed[:, [0, 2]]) - _norm(ref[:, [0, 2]])
                bands.append((part.start + keep, free[keep], np.clip(extra * .4, 0., .004)))
                fixed.append(part.start + np.flatnonzero(free <= .001))
            elif root.startswith("Long"):
                origin = marks.get(root + ".o" + side)
                if origin is None or origin[0] != "Scapula." + side:
                    continue
                tendon = _long_head(side, part, faces, source, neutral, origin[1], fitter,
                                    centre, arm, blade, stop)
                if tendon is not None:
                    routes.append(tendon)
                    fixed.append(tendon.part)
            elif anchor.ndim == 2:
                guides = _back_guides(data, side, centre, arm, torso, stop)
                if guides is None:
                    continue
                contact = tree.query(source)[0] <= .005
                idx = list(atlas["keys"]).index("Scapula." + side)
                scapula = atlas["vertices"][slice(*atlas["vertex_bounds"][idx])]
                slip = cKDTree(scapula).query(source)[0] <= .005
                routes.append(_sheet(part, faces, neutral, contact, slip, anchor, w,
                                     girdle[part.start], guides, arm, blade, torso))
                fixed.append(part.start + np.flatnonzero(contact | slip))
        if bands:
            routes.append(_deltoid(bands, fitter(bone, shaft), centre, arm))
    if not routes or stop.is_set():
        return None
    return UpperRoutes(tuple(routes), np.concatenate(fixed).astype(np.intp))
