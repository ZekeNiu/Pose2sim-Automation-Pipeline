"""Surface coordinates attached to the registered rest mesh, in millimetres."""
from __future__ import annotations

import numpy as np


def material_coordinates(skin):
    """The local long axis only sets grain direction. Never use it as a fibre model.

    Tendon influence starts at shared vertices and diffuses over belly triangles
    only. Closely spaced surfaces cannot bleed into one another across an air gap.
    """
    from scipy.sparse import coo_matrix

    xyz = skin.neutral
    data = np.zeros((len(xyz), 4), np.float32)
    owners = np.full(len(xyz), -1, np.int32)
    owners[skin.faces] = skin.owners[:, None]
    order = np.argsort(owners, kind="stable")
    for ids in np.split(order, 1 + np.flatnonzero(np.diff(owners[order]))):
        if len(ids) < 3 or owners[ids[0]] < 0:
            continue
        p = xyz[ids].astype(float)
        p -= p.mean(axis=0)
        _, axes = np.linalg.eigh(p.T @ p)
        data[ids, :3] = 1000 * (p @ axes)

    belly = skin.faces[~skin.tendon]
    seam = data[:, 3]
    seam[skin.faces[skin.tendon]] = 1
    if len(belly) and seam.any():
        a = belly.ravel()
        b = np.roll(belly, 1, 1).ravel()
        # Shorter edges need more steps than long ones for the same distance.
        length = np.linalg.norm(xyz[a] - xyz[b], axis=1)
        w = 1 / np.maximum(.001, length)
        edges = coo_matrix((w, (a, b)), shape=(len(xyz),) * 2).tocsr()
        edges += edges.T
        den = np.maximum(np.asarray(edges.sum(axis=1)).ravel(), 1.e-6)
        for _ in range(4):
            seam[:] = np.maximum(seam, .78 * (edges @ seam) / den)
    return data
