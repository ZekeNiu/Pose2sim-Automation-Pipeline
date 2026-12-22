"""Soft guides for atlas fibres from verified, trial-specific GeometryPaths."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from .lab_tissue import lengths


def resample(points, bounds, count=17):
    """Sample variable-length polylines independently by arc fraction.

    Global arc coordinates are offset between rows to prevent searchsorted
    from stepping across duplicate end points or a neighbouring wrap.
    """
    bounds = np.asarray(bounds)
    if (bounds.ndim != 2 or bounds.shape[1] != 2 or not len(bounds)
            or np.any(bounds[:, 1]-bounds[:, 0] < 2)
            or not np.array_equal(bounds[1:, 0], bounds[:-1, 1])
            or bounds[0, 0] < 0 or bounds[-1, 1] > len(points)):
        return None
    p = points[bounds[0, 0]:bounds[-1, 1]].astype(float)
    if not np.isfinite(p).all():
        return None
    starts, ends = (bounds-bounds[0, 0]).T
    arc = np.r_[0., lengths(np.diff(p, axis=0))]
    arc[starts] = 1.
    arc = np.cumsum(arc)
    span = arc[ends-1]-arc[starts]
    if np.any(span < 1.e-5):
        return None
    targets = arc[starts, None] + span[:, None]*np.linspace(0., 1., count)
    hi = np.clip(np.searchsorted(arc, targets), starts[:, None]+1, ends[:, None]-1)
    w = (targets-arc[hi-1]) / np.maximum(arc[hi]-arc[hi-1], 1.e-12)
    out = p[hi-1] + w[..., None]*(p[hi]-p[hi-1])
    out[:, 0], out[:, -1] = p[starts], p[ends-1]
    return out.astype("f4")


@dataclass
class Guides:
    nodes: np.ndarray
    indices: np.ndarray
    weight: np.ndarray
    off: np.ndarray
    path: np.ndarray
    rotations: object
    keys: tuple

    def pull(self, frame, transforms, predicted, scale):
        from .lab_atlas import _pose_block
        # Transport the transverse offset. Pulling the actual surface onto
        # the muscle's line of action would collapse its entire cross-section.
        _, offset = _pose_block(self.rotations @ transforms, self.off, self.off)
        station = self.path[frame, self.indices]
        target = (self.weight[:, :, None]*station).sum(axis=1)
        move = target+offset-predicted[self.nodes]
        limit = .010*scale
        return move * (.44*limit / np.sqrt(limit**2+lengths(move)**2))[:, None]


def prepare(skin, graph, tissues, stop):
    t = skin.tracks
    if not all(k in t for k in ("anatomy_bounds", "anatomy_points", "anatomy_neutral_bounds",
                                "anatomy_neutral_points")):
        return None
    keys = list(t["anatomy_keys"])
    nodes, off, indices, weight, paths, used = [], [], [], [], [], []
    base = 0
    for i, item in tissues.items():
        if stop.is_set():
            return None
        if (not item.paths or item.family == "rigid" or
                (skin.upper is not None and item.key.startswith("Latissimus dorsi"))):
            continue
        ids = np.flatnonzero((graph.owner == i) & (graph.movable > .01))
        if not len(ids):
            continue
        neutral, live = [], []
        for key in item.paths:
            row = keys.index(key)
            # Abdomen is not a driven mesh. Two endpoint paths through the
            # inside of the trunk cannot be treated as a curved wall.
            if item.family == "sheet" and "abdom" in item.key.lower():
                continue
            if np.any(~np.isfinite(t["anatomy_length_mm"][row])):
                continue
            rest = resample(t["anatomy_neutral_points"], t["anatomy_neutral_bounds"][row:row+1])
            if rest is None:
                continue
            # The exporter stores all frames of a given unit contiguously.
            samples = resample(t["anatomy_points"], t["anatomy_bounds"][row])
            if samples is None or len(samples) != len(t["times"]):
                continue
            neutral.append(rest[0])
            live.append(samples)
            used.append(key)
        if not live:
            continue
        rest = np.vstack(neutral)
        dist, nearest = cKDTree(rest).query(graph.location[ids], k=3)
        matched = dist[:, 0] < .048 * graph.scale
        if not matched.any():
            del used[-len(live):]
            continue
        ids, dist, nearest = ids[matched], dist[matched], nearest[matched]
        w = 1 / (.004**2+dist**2)
        w /= w.sum(axis=1, keepdims=True)
        nodes.append(ids)
        off.append(graph.location[ids] - (w[:, :, None]*rest[nearest]).sum(axis=1))
        weight.append(w)
        indices.append(base+nearest)
        paths.extend(live)
        base += len(rest)
    if not nodes:
        return None
    nodes = np.concatenate(nodes)
    return Guides(nodes, np.vstack(indices), np.vstack(weight).astype("f4"), np.vstack(off).astype("f4"),
                  np.concatenate(paths, axis=1), graph.sample[nodes] @ skin.weights, tuple(used))
