"""Quasi-static XPBD on a per-model, connected control graph.

Each frame starts at its own kinematic prediction. Lagrange multipliers persist
between iterations, never across seeks. Compliance is expressed for a unit
pseudo-step, independent of movie frame rate. No forces feed back to OpenSim.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree

from .lab_tissue import lengths


def _scatter(indices, n):
    return csr_matrix((np.ones(indices.size, "f4"),
                       (indices.ravel(), np.arange(indices.size))), shape=(n, indices.size))


def _cross(a, b):
    return np.cross(a, b)


def _volume(p, cells):
    # Six times the signed tetrahedral volume, positive at registration.
    a, b, c, d = p[cells.T]
    u, v, w = b-a, c-a, d-a
    gb, gc, gd = _cross(v, w), _cross(w, u), _cross(u, v)
    value = np.einsum("ij,ij->i", gb, u)
    return value, np.stack((-gb-gc-gd, gb, gc, gd), axis=1)


@dataclass
class Volumes:
    cells: np.ndarray
    rest: np.ndarray
    inverse: np.ndarray
    scatter: object
    compliance: np.ndarray

    @classmethod
    def prepare(cls, graph):
        ids = graph.volumes
        if not len(ids):
            return None
        rest, grad = _volume(graph.location, ids)
        inverse = graph.movable[ids]
        # Scale compliance with the squared area so different body sizes
        # and thin vs thick muscle sections receive comparable regularisation.
        # Only the free part of the gradient can change the volume.
        # Including pinned nodes here softens a cell near its attachment.
        alpha = .095*np.einsum("ijk,ijk,ij->i", grad, grad, inverse)
        gather = _scatter(ids, len(graph.location))
        count = np.maximum(np.asarray(gather.sum(axis=1)).ravel(), 1)
        return cls(ids, rest, inverse, diags(1/count) @ gather, alpha)

    def project(self, p, multiplier):
        volume, grad = _volume(p, self.cells)
        denom = np.einsum("ijk,ijk,ij->i", grad, grad, self.inverse) + self.compliance
        # Relax the multiplier and the displacement by the same factor.
        delta = .56*(self.rest-volume-self.compliance*multiplier) / np.maximum(denom, 1.e-18)
        multiplier += delta
        push = grad * (self.inverse * delta[:, None])[..., None]
        p += self.scatter @ push.reshape(-1, 3)


@dataclass
class Fibres:
    incidence: object
    accumulate: object
    rest: np.ndarray
    alpha: np.ndarray
    tendon: np.ndarray
    denominator: np.ndarray

    @classmethod
    def prepare(cls, graph):
        n = len(graph.location)
        pairs = graph.links
        a, b = pairs.T
        count = len(pairs)
        incidence = csr_matrix((np.tile(np.array([1, -1], dtype="f4"), count),
                                pairs.ravel(), np.arange(0, count*2 + 1, 2)), shape=(count, n))
        degree = np.maximum(np.bincount(pairs.ravel(), minlength=n), 1).astype("f4")
        acc = (diags(graph.movable/degree) @ incidence.T).tocsr()
        rest, alpha, tendon = graph.material.T
        return cls(incidence, acc, rest, alpha, tendon, graph.movable[a]+graph.movable[b]+alpha)

    def project(self, p, multiplier):
        difference = self.incidence @ p
        dist = lengths(difference)
        strain = dist-self.rest
        # The tensile response of a tendon is stiff. In shortening it may
        # go slack before its compressive response gradually takes over.
        slack = np.minimum(strain, 0) * self.tendon
        excess = strain - np.maximum(slack, -.09*self.rest)
        delta = -(excess+self.alpha*multiplier) / self.denominator
        multiplier += delta
        p += self.accumulate @ (difference*(delta/np.maximum(dist, 1.e-8))[:, None])


def contact_pairs(graph, prediction):
    # Broad phase at the current pose also sees previously distant tissues
    # (e.g. a crossing arm). Only repel, never link tangential sliding.
    nodes = np.flatnonzero(graph.contact)
    pairs = cKDTree(prediction[nodes]).query_pairs(.009*graph.scale, output_type="ndarray")
    a, b = nodes[pairs.T]
    active = (graph.owner[a] != graph.owner[b]) & ((graph.movable[a]+graph.movable[b]) > .01)
    a, b = a[active], b[active]
    clearance = np.minimum(.006*graph.scale, .85*lengths(graph.location[a]-graph.location[b]))
    return a, b, clearance


def separate(graph, p, pairs):
    a, b, clearance = pairs
    off = p[a]-p[b]
    distance = lengths(off)
    ok = (distance < clearance) & (distance > 1.e-7)
    if not np.any(ok):
        return
    a, b = a[ok], b[ok]
    wa, wb = graph.movable[a], graph.movable[b]
    delta = (clearance[ok]-distance[ok]) / ((wa+wb+.15)*distance[ok])
    push = off[ok]*delta[:, None]
    scatter = _scatter(np.r_[a, b], len(p))
    degree = np.bincount(np.r_[a, b], minlength=len(p)).astype("f4")
    p += (scatter @ np.vstack((push, -push))) * (.7*graph.movable/np.maximum(1, degree))[:, None]


def bone_proxies(skin, graph, tissues, stop):
    """Local displacement fields on fitted bones. Ignore open scan lines."""
    from .lab_femur import _field, FemurRelief
    from .lab_bone_atlas import neutral_surface
    t = skin.tracks
    if "bone_joint_names" not in t or "bone_joint_centers" not in t:
        return ()
    names = list(t["rig_names"])
    fields = []
    for side in ("r", "l"):
        for bone in ("Humerus", "Femur", "Tibia", "Fibula", "Radius", "Ulna", "Hip bone"):
            if stop.is_set():
                return ()
            body = ("pelvis" if bone == "Hip bone" else
                    ("tibia" if bone == "Fibula" else bone.lower())+"_"+side)
            if body not in names:
                continue
            parts = [i for i, item in tissues.items()
                     if body in item.parents and skin.atlas["sides"][i] in (side, "")]
            indices = np.flatnonzero(np.isin(graph.owner, parts) & (graph.movable > .01))
            if not len(indices):
                continue
            try:
                vertices, faces, _ = neutral_surface(t, bone+"."+side)
            except (KeyError, ValueError, IndexError, np.linalg.LinAlgError):
                continue
            field = _field(vertices, faces)
            if field is None:
                continue
            # A surface cell centroid may already be slightly inside bone
            # even when every original vertex is outside. Subtract that bias.
            proxy = FemurRelief(names.index(body), indices, graph.movable[indices, None], *field)
            neutral = graph.location.copy()
            proxy.apply(np.broadcast_to(np.eye(3, 4, dtype="f4"), (len(names), 3, 4)), neutral)
            fields.append((proxy, lengths(neutral[indices]-graph.location[indices])))
    return fields


def repel(fields, moves, p):
    for field, bias in fields:
        idx = field.indices
        before = p[idx]
        field.apply(moves, p)
        push = p[idx] - before
        gain = np.maximum(1-bias/np.maximum(lengths(push), 1.e-8), 0.)
        p[idx] = before + push*gain[:, None]


@dataclass
class Projector:
    graph: object
    fibres: Fibres
    volume: Volumes | None
    fields: tuple
    guides: object

    @classmethod
    def prepare(cls, skin, graph, tissues, stop):
        from .lab_route_guides import prepare
        return cls(graph, Fibres.prepare(graph), Volumes.prepare(graph),
                   bone_proxies(skin, graph, tissues, stop), prepare(skin, graph, tissues, stop))

    def solve(self, index, points, transforms, moves):
        graph = self.graph
        start = graph.sample @ points
        if not np.isfinite(start).all():
            raise ValueError("当前帧的骨骼变换无效。")
        p = start.copy()
        if self.guides:
            idx = self.guides.nodes
            p[idx] += self.guides.pull(index, transforms, p, graph.scale)*graph.movable[idx, None]
        contact = contact_pairs(graph, p)
        lam = np.zeros(len(graph.links), "f4")
        pressure = np.zeros(len(graph.volumes), "f4")
        for step in range(6):
            self.fibres.project(p, lam)
            if self.volume:
                self.volume.project(p, pressure)
            if step in (2, 5):
                separate(graph, p, contact)
            if step == 4:
                repel(self.fields, moves, p)
        # A failure in a control cell cannot poison adjacent structures or
        # the stored frame. Fall back locally to the kinematic prediction.
        displacement = p-start
        bad = ~np.isfinite(displacement).all(axis=1)
        if bad.any():
            displacement[np.isin(graph.owner, graph.owner[bad])] = 0.
        bound = .020*graph.scale
        return displacement * (bound/np.sqrt(bound**2+lengths(displacement)**2))[:, None]
