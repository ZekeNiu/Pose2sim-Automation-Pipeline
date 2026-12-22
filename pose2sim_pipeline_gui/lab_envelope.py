"""Resolve surface detail too fine to appear in the control lattice.

The volume differential below is valid only on consistently oriented closed
surfaces. Open sheets still get edge constraints, never a pressure term.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix

from .lab_tissue import lengths


def _volume(p, faces):
    a, b, c = p[faces.T].astype(float)
    area = np.cross(b-a, c-a)
    return np.einsum("ij,ij->", area, a-a[0]), area


def _closed(faces, n):
    a, b = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    forward = np.sort(a*n+b)
    return (np.array_equal(forward, np.sort(b*n+a))
            and np.all(np.diff(forward) > 0) and np.all(a != b))


@dataclass
class Envelope:
    edges: np.ndarray
    limits: np.ndarray
    mobility: np.ndarray
    parts: np.ndarray
    volumes: np.ndarray
    faces: np.ndarray
    scale: float

    def __post_init__(self):
        # A projection can activate a previously slack edge at either end.
        # Keep the full one-ring, including edges shorter than the controls.
        n, m = len(self.mobility), len(self.edges)
        self.incident = csr_matrix((np.ones(2*m, bool),
                                    (self.edges.ravel(), np.repeat(np.arange(m, dtype="i4"), 2))),
                                   shape=(n, m))
        # All lower bounds are 0.48 times the rest length.
        self.shortest = np.full(n, np.inf, "f4")
        for column in self.edges.T:
            np.minimum.at(self.shortest, column, self.limits[:, 0])

    @classmethod
    def prepare(cls, skin, tissues, graph, tendon):
        mobility = np.asarray(graph.spread.sum(axis=1)).ravel().astype("f4")
        if getattr(skin, "upper", None) is not None:
            skin.upper.surface_mobility(mobility)
        x, faces = skin.neutral, np.ascontiguousarray(skin.faces, dtype=np.int32)
        parts, volumes = [], []
        for i, item in tissues.items():
            sl = item.vertices
            if item.family == "rigid" or item.key == "Linea alba" or not mobility[sl].any():
                mobility[sl] = 0
                continue
            # Pressure should not pry apart thin sheets or fluid-free tendons.
            if item.family not in ("bundle", "pennate", "sheet"):
                continue
            first, last = np.searchsorted(skin.owners, [i, i+1])
            local = faces[first:last].astype(np.int64)-sl.start
            if not len(local) or not _closed(local, sl.stop-sl.start):
                continue
            v, _ = _volume(x[sl], local)
            if abs(v) > 6.e-7*graph.scale**3:
                parts.append((sl.start, sl.stop, first, last))
                volumes.append(v)
        i = faces.ravel().astype(np.int64)
        j = np.roll(faces, 1, axis=1).ravel()
        k = np.unique(np.minimum(i,j)*len(x)+np.maximum(i,j))
        a, b = k//len(x), k % len(x)
        rest = lengths(x[a]-x[b])
        ok = ((mobility[a]+mobility[b]) > 0) & (rest > 1.e-5)
        a, b, rest = a[ok], b[ok], rest[ok]
        # The lattice already solved bulk strain. Inequalities here are
        # numerical safeguards for local folds and narrow material seams.
        high = np.where(tendon[a] & tendon[b], 1.32, 1.72)
        limits = np.column_stack((.48*rest, high*rest)).astype("f4")
        return cls(np.column_stack((a,b)).astype("i4"), limits, mobility,
                   np.array(parts, dtype="i4").reshape(-1, 4), np.array(volumes), faces, graph.scale)

    def _pressure(self, p):
        for (start, stop, first, last), target in zip(self.parts, self.volumes):
            x = p[start:stop]
            f = self.faces[first:last]-start
            v, area = _volume(x, f)
            slack = .012*abs(target)
            if abs(v-target) <= slack:
                continue
            # For a closed piece, d(6V)/dx_i is the sum of incident area
            # vectors. Normalisation gives an approximately uniform pressure
            # displacement despite uneven triangulation.
            incidence = csr_matrix((np.ones(f.size), (f.ravel(), np.repeat(np.arange(len(f)), 3))),
                                   shape=(len(x), len(f)))
            gradient = incidence @ area
            norm = lengths(gradient)
            free = self.mobility[start:stop]
            strength = np.dot(norm, free)
            if strength < 1.e-12:
                continue
            residual = target-v-np.copysign(slack, target-v)
            distance = np.clip(.78*residual/strength, -.004*self.scale, .004*self.scale)
            x += gradient * (distance*free/np.maximum(norm, 1.e-12))[:, None]

    def _limit(self, p):
        free = self.mobility
        a, b = self.edges.T
        low, high = self.limits.T
        for step in range(6):
            d = p[a]-p[b]
            r = lengths(d)
            hit = np.flatnonzero((r < low) | (r > high))
            if not len(hit):
                return
            i, j, lo, r = a[hit], b[hit], low[hit], r[hit]
            error = np.clip(r, lo, high[hit])-r
            # Normalise relative strain continuously as each constraint
            # engages. A barely active short edge used to abruptly suppress
            # all corrections at that vertex, producing visible jumps.
            w = 1./lo
            degree = w*np.minimum(1., np.abs(error)/(.4*lo))
            rows, inverse = np.unique(np.r_[i, j], return_inverse=True)
            total = np.bincount(inverse, np.r_[degree, degree])
            shortest = self.shortest[rows]
            total = np.maximum(total, 1./shortest)
            # A collapsed edge has no reliable direction. Fade its
            # expansion with length so crossing zero cannot flip a
            # full-sized correction between consecutive poses.
            gain = w*error / (np.maximum(r, lo)*(free[i]+free[j]+.035))
            scatter = csr_matrix((np.r_[gain, -gain],
                                  (inverse, np.tile(np.arange(len(i)), 2))), shape=(len(rows), len(i)))
            shift = (scatter @ d[hit])*(.85*free[rows]/total)[:, None]
            # Limit the step relative to the shortest incident rest edge,
            # even if that edge is still inside its allowed strain range.
            p[rows] += shift*np.minimum(1., .65*shortest/np.maximum(lengths(shift), 1.e-9))[:, None]
            if step < 5:
                neighbours = np.unique(self.incident[rows].indices)
                a, b = self.edges[neighbours].T
                low, high = self.limits[neighbours].T

    def apply(self, points):
        from .lab_kernel import envelope
        if not envelope(self, points):
            for _ in range(2):
                self._pressure(points)
                self._limit(points)
