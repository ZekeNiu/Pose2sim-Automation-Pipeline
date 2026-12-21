"""Register one anatomical atlas to one solved OpenSim motion.

The atlas skeleton supplies registration landmarks only. Its bones are never
drawn. All skinning transforms are measured from this motion's own model.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .lab_anatomy import TRACK_GROUPS, available

ATLAS = Path(__file__).with_name("atlas") / "anatomy_atlas.npz"


def tracks_for(data, key):
    name, _, side = key.rpartition(".")
    return tuple(unit for unit in available(data) if unit.group == TRACK_GROUPS.get(name) and unit.side == side)


def _frame(name, side):
    """Match bone identities before doing any nearest-surface queries."""
    pairs = {"Humerus": "humerus", "Ulna": "ulna", "Radius": "radius", "Femur": "femur",
             "Tibia": "tibia", "Fibula": "tibia", "Patella": "patella", "Talus": "talus"}
    if name in pairs:
        return pairs[name] + "_" + side
    if name == "Sacrum":
        return "sacrum"
    if name in ("Hip bone", "Coccyx"):
        return "pelvis"
    if name.startswith("Vertebra L"):
        return "lumbar" + name[-1]
    if (name.startswith("Vertebra") or name.endswith(("rib", "sternum"))
            or name in ("Scapula", "Clavicle", "Xiphoid process", "Atlas (C1)", "Axis (C2)")):
        return "torso"
    if "of foot" in name or "metatarsal" in name:
        return "toes_" + side
    if name in ("Calcaneus", "Cuboid bone", "Navicular bone") or "cuneiform" in name:
        return "calcn_" + side
    if ("of hand" in name or "metacarpal" in name or
            name in ("Capitate bone", "Hamate bone", "Lunate bone", "Pisiform bone", "Scaphoid bone",
                     "Trapezium bone", "Trapezoid bone", "Triquetrum bone")):
        return "hand_" + side
    return "head"


def _candidates(name, region, side):
    """Restrict skinning to the anatomical chain, especially at the flank, groin and wrists."""
    n = name.lower()
    if region == "头颈":
        return {"head", "torso"}
    spine = {"torso", "pelvis", *(f"lumbar{i}" for i in range(1, 6))}
    if region == "躯干":
        if "capitis" in n or "trapezius" in n or "colli" in n:
            spine.add("head")
        if "pectoralis major" in n or "latissimus" in n:
            spine.add("humerus_" + side)
        return spine
    if region == "上肢":
        group = {"humerus", "ulna", "radius", "hand"}
        if re.search("deltoid|scapular|spinatus|teres (major|minor)|coracobrachialis", n):
            return {"torso", "humerus_" + side}
        if "brachii" in n:
            group.discard("hand")
            if "biceps" in n:
                group.discard("ulna")
            else:
                group.discard("radius")
        if "brachialis" in n:
            group = {"humerus", "ulna"}
        frames = {k + "_" + side for k in group}
        if "biceps brachii" in n or "long head of triceps" in n:
            frames.add("torso")
        return frames
    if region == "下肢":
        if re.search("gluteus|piriformis|gemellus|obturator|quadratus femoris", n):
            return {"pelvis", "femur_" + side}
        frames = {k + "_" + side for k in ("femur", "tibia", "calcn", "talus", "toes")}
        if re.search("vastus|rectus femoris", n):
            frames.add("patella_" + side)
        if re.search("psoas|iliacus", n):
            return spine | {"femur_" + side}
        if not re.search("vastus|short head of biceps", n):
            frames.add("pelvis")
        return frames
    return set()


def _source_bones(atlas):
    grouped = {}
    for i in np.flatnonzero(atlas["kinds"] == "bone"):
        key = _frame(atlas["names_en"][i], atlas["sides"][i])
        grouped.setdefault(key, []).append(atlas["vertices"][slice(*atlas["vertex_bounds"][i])])
    return {name: np.concatenate(parts) for name, parts in grouped.items()}


def _shoulder_weights(atlas, names, starts, weights, xyz, bones, allowed):
    """Locate each cross-shoulder attachment once in the unposed atlas.

    Bone proximity alone is ambiguous here. The upper arm lies against the
    flank, while the back and chest muscles converge on the proximal humerus.
    Express all falloff distances as fractions of the atlas humeral length.
    """
    from scipy.spatial import cKDTree

    if "torso" not in bones:
        return []
    thorax = bones.index("torso")
    markers = dict(zip(atlas["attachment_keys"], atlas["attachment_centers"]))
    bindings = []
    for side in ("r", "l"):
        linked = np.flatnonzero(atlas["keys"] == "Humerus." + side)
        if len(linked) != 1 or "humerus_" + side not in bones:
            continue
        arm = bones.index("humerus_" + side)
        shaft = atlas["vertices"][slice(*atlas["vertex_bounds"][linked[0]])]
        if len(shaft) < 3:
            continue
        axis = np.linalg.eigh(np.cov(shaft.T))[1][:, -1]
        axis *= np.sign(axis[1])
        length = np.ptp(shaft @ axis)
        if length <= 1e-8:
            continue
        tree = cKDTree(shaft)
        for key, i in names.items():
            name, _, suffix = key.rpartition(".")
            if suffix != side:
                continue
            lo, hi = np.searchsorted(starts, [i, i + 1])
            if lo == hi or not (allowed[lo, arm] and allowed[lo, thorax]):
                continue
            part = slice(lo, hi)
            p = xyz[part]
            if re.search("biceps brachii|long head of triceps|coracobrachialis|deltoid", name.lower()):
                # Carry the arm belly with the humerus. Its proximal attachment
                # follows the scapula/clavicle, which are fixed to this torso.
                carrier, target = arm, thorax
                origin = markers.get(name + ".o" + side)
                if origin is None:
                    anchor = np.argmax(p @ axis)
                else:
                    anchor = np.argmin(np.linalg.norm(p - origin, axis=1))
                if "deltoid" in name:
                    # Each of the three heads has its own line to the common
                    # insertion. A single vertical axis folds the posterior head.
                    end = markers.get("Deltoid muscle.e" + side)
                    if origin is None or end is None:
                        continue
                    depth = (p - p[anchor]) @ (end - origin)
                    span = depth.max()
                else:
                    depth = (p[anchor] - p) @ axis
                    span = .30 * length if origin is not None else depth.max()
                if span <= 1e-8:
                    continue
                t = np.clip(depth / span, 0., 1.)
                influence = (1 - t)**2 if "deltoid" in name else (1 - t)**2 * (1 + 2*t)
            else:
                # Chest, latissimus and cuff. Some atlas markers describe the
                # scapular slip, not the humeral insertion. Use the centre of
                # the actual contact patch on the same humerus, across all
                # mesh components. This leaves the broad spinal origin free
                # of stray arm weights and keeps adjacent sheets together.
                carrier, target = thorax, arm
                distance = tree.query(p)[0]
                centre = p[distance < distance.min() + .014 * length].mean(axis=0)
                anchor = np.argmin(np.linalg.norm(p - centre, axis=1))
                distance = np.linalg.norm(p - p[anchor], axis=1)
                span = .48 if "Latissimus" in name else .42 if "pectoralis major" in name else .30
                t = np.clip((distance - .035 * length) / (span * length), 0., 1.)
                influence = (1 - t)**2 * (1 + 2*t)
            # Keep the lumbar/pelvic and forearm contributions unchanged.
            combined = weights[part, carrier] + weights[part, target]
            weights[part, target] = combined * influence
            weights[part, carrier] = combined * (1 - influence)
            bindings.append((part, carrier, target, lo + anchor))
    return bindings


@dataclass
class _ShoulderMotion:
    bindings: tuple
    vertices: np.ndarray
    triangles: np.ndarray
    incidence: object

    @classmethod
    def prepare(cls, rows, weights, fitted, faces):
        """Separate rigid carrier motion from local attachment displacement."""
        from scipy.sparse import csr_matrix

        if not rows:
            return None
        active = np.zeros(len(fitted), bool)
        bindings = []
        for part, carrier, target, anchor in rows:
            influence = weights[part, target].copy()
            # The neutral fit used both bones. During movement a second
            # rotation of the entire belly would sweep it off the limb.
            weights[part, carrier] += influence
            weights[part, target] = 0.
            active[part] = True
            bindings.append((part, carrier, target, np.append(fitted[anchor], np.float32(1)), influence[:, None]))

        # Rebuild the normals on the deformed triangles, even for a separately
        # hidden muscle. Neighbouring but distinct structures do not share them.
        vertices = np.flatnonzero(active)
        triangles = faces[active[faces[:, 0]]]
        local = np.searchsorted(vertices, triangles.ravel())
        incidence = csr_matrix((np.ones(len(local), np.float32), (local, np.repeat(np.arange(len(triangles)), 3))),
                               shape=(len(vertices), len(triangles)))
        return cls(tuple(bindings), vertices, triangles, incidence)

    def apply(self, moves, points, normals):
        for part, carrier, target, anchor, influence in self.bindings:
            shift = (moves[target] - moves[carrier]) @ anchor
            points[part] += influence * shift
        a, b, c = points[self.triangles].transpose(1, 0, 2)
        area = self.incidence @ np.cross(b - a, c - a)
        norm = np.linalg.norm(area, axis=1)
        valid = norm > 1e-12
        normals[self.vertices[valid]] = area[valid] / norm[valid, None]


def _attachment_weights(atlas, ids, weights, xyz, bones, allowed, *, shared_insertions=False):
    # The atlas names the distal attachment of each common tendon once, but
    # its mesh is part of one or more individual heads. Apply this constraint
    # after smoothing so the small insertion patch stays with its own bone.
    heads = {
        "Triceps brachii muscle": ("Medial head of triceps brachii", "Lateral head of triceps brachii",
                                  "Long head of triceps brachii"),
        "Biceps brachii muscle": ("Long head of biceps brachii", "Short head of biceps brachii"),
    }
    names = {atlas["keys"][i]: i for i in ids}
    starts = np.repeat(ids, np.diff(atlas["vertex_bounds"][ids]).ravel())
    for key, parent, point in zip(atlas["attachment_keys"], atlas["attachment_bones"], atlas["attachment_centers"]):
        match = re.fullmatch(r"(.+)\.([oe])\d*([rl])", key)
        if not match:
            continue
        name, role, side = match.groups()
        shared = name in heads and role == "e"
        if shared != shared_insertions or (parent.endswith((".l", ".r")) and parent[-1] != side):
            continue
        if parent not in atlas["keys"]:
            continue
        bone = _frame(parent[:-2] if parent.endswith((".l", ".r")) else parent, side)
        if bone not in bones:
            continue
        j = bones.index(bone)
        for target in heads[name] if shared else (name,):
            i = names.get(target + "." + side)
            if i is None:
                continue
            lo, hi = np.searchsorted(starts, [i, i+1])
            if lo == hi or not allowed[lo, j]:
                continue
            distance = np.linalg.norm(xyz[lo:hi] - point, axis=1)
            # A head can end well proximal to the common tendon.
            if distance.min() > .018:
                continue
            patch = np.exp(-np.square(distance / .023))
            weights[lo:hi] *= 1 - patch[:, None]
            weights[lo:hi, j] += patch
    if shared_insertions:
        return _shoulder_weights(atlas, names, starts, weights, xyz, bones, allowed)


def _weights(xyz, allowed, trees, bones, stop):
    # Distances in the original, unposed atlas avoid proximity to a passing limb.
    dist = np.full((len(xyz), len(bones)), np.inf, np.float32)
    for j, key in enumerate(bones):
        if stop.is_set():
            return
        indices = np.flatnonzero(allowed[:, j])
        if indices.size:
            dist[indices, j] = trees[key].query(xyz[indices], eps=.02)[0]
    if not np.isfinite(dist.min(axis=1)).all():
        raise ValueError("图谱中有未配对的骨段。")
    # Soft transitions over roughly the local soft tissue depth.
    weights = np.exp(-(dist - dist.min(axis=1, keepdims=True)) / .017)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights


def _fit(points, target, body):
    """Atlas -> neutral ground, with separate axial and transverse scale."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    source = (lo + hi) * .5
    center = target.mean(axis=0)
    ext = target[1] - target[0]
    scale = ext / np.maximum(hi-lo, 1e-6)
    if not np.isfinite(scale).all() or np.any(ext <= 0):
        raise ValueError("骨段几何不完整。")
    matrix = np.diag(scale)
    if body.startswith(("humerus_", "radius_", "ulna_", "tibia_", "femur_")):
        # The atlas arms are abducted. Remove the atlas shaft slope before fitting
        # the neutral subject axis, preserving the cross-section of each muscle.
        y = (points[:, 1] - lo[1]) / (hi[1] - lo[1])
        shaft = points[(y > .18) & (y < .82)]
        slope = np.polyfit(shaft[:, 1], shaft[:, (0, 2)], 1)[0]
        radial = np.clip(scale[1], .7, 1.35)
        matrix[0, 0] = matrix[2, 2] = radial
        matrix[[0, 2], 1] = -slope * radial
        if body.startswith(("tibia_", "femur_")):
            matrix[2, 1] *= .45
    elif body.startswith("lumbar"):
        matrix = np.eye(3) * np.median(np.clip(scale, .8, 1.25))
    elif body == "torso":
        # Atlas and model have different rib cage proportions. Preserve a
        # continuous enclosing surface across the lower ribs.
        matrix = np.diag(np.clip(scale, .84, 1.2))
    else:
        matrix = np.diag(np.clip(scale, .7, 1.4))
    return matrix, center - matrix @ source


def _thoracic_relief(xyz, reference, target):
    """Transfer local rib-cage support. A single bounding box misses the lower costal margin."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    if not len(target):
        return
    low, high = target[:, 1].min(), target[:, 1].max()
    span = high - low
    center = (target.min(0) + target.max(0))[[0, 2]] * .5
    angles = np.arange(64) * np.pi / 32
    axes = np.stack((np.cos(angles), np.sin(angles)))

    def support(points):
        values = []
        horizontal = (points[:, [0, 2]] - center) @ axes
        for y in np.linspace(low, high, 36):
            near = np.abs(points[:, 1] - y) < span * .05
            if not near.any():
                return None
            values.append(horizontal[near].max(0))
        return gaussian_filter(values, (1.7, 2), mode=("nearest", "wrap"))

    src, dst = support(reference), support(target)
    if src is None or dst is None:
        return
    rel = xyz[:, [0, 2]] - center
    radius = np.linalg.norm(rel, axis=1)
    y = (xyz[:, 1] - low) / span
    theta = np.arctan2(rel[:, 1], rel[:, 0]) * (32 / np.pi)
    # Interpolate periodic angle, with a smooth taper through the abdominal wall.
    sample = (y.clip(0, 1) * 35, theta % 64 + 1)
    def interp(field):
        return map_coordinates(np.pad(field, ((0, 0), (1, 1)), mode="wrap"), sample, order=1)
    delta = np.clip(interp(dst - src), 0, .1 * span)
    depth = np.clip(radius / np.maximum(interp(src), .02), 0, 1)
    taper = np.clip(1 + 4*y, 0, 1) * np.clip(1 + 7*(1-y), 0, 1)
    xyz[:, [0, 2]] += rel * (delta * taper * depth ** 2 / np.maximum(radius, .01))[:, None]


def _quaternions(moves, bones):
    """Dual quaternions, with consistent signs through the skeletal tree and over time."""
    from scipy.spatial.transform import Rotation
    rot = moves[:, :, :, :3].reshape(-1, 3, 3)
    q = Rotation.from_matrix(rot).as_quat().reshape(*moves.shape[:2], 4)
    signs = np.where((q[1:] * q[:-1]).sum(axis=-1) < 0., -1., 1.)
    q[1:] *= signs.cumprod(axis=0)[:, :, None]
    links = {"ulna": "humerus", "radius": "ulna", "hand": "radius", "tibia": "femur",
             "patella": "femur", "talus": "tibia", "calcn": "talus", "toes": "calcn"}
    for name in ("torso", "head", "sacrum", *(f"lumbar{i}" for i in range(1,6)),
                 *(b + s for s in ("_r", "_l") for b in ("humerus", "femur", *links))):
        if name not in bones:
            continue
        base, _, side = name.partition("_")
        parent = (links[base]+"_"+side if base in links else
                  "torso" if base in ("head", "humerus") else "pelvis")
        if parent not in bones:
            continue
        j, k = bones.index(name), bones.index(parent)
        if (q[0, j] @ q[0, k]) < 0:
            q[:, j] *= -1
    t = moves[:, :, :, 3] * .5
    v, w = q[:, :, :3], q[:, :, 3:]
    return np.concatenate((q, w*t + np.cross(t, v), -(t*v).sum(axis=2, keepdims=True)), axis=2).astype("f4")


def _operators(weights):
    from scipy.sparse import csr_matrix
    weights[weights < .002] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    return csr_matrix(weights)


def _pose(q, xyz, normals):
    """Apply the normalized blended rigid transform without collapsing bent joints."""
    # Keep the temporary quaternion products local. Each vertex is independent,
    # so tiling preserves the original floating point operations and ordering.
    block = 8192
    if len(q) <= block:
        return _pose_block(q, xyz, normals)
    points = np.empty_like(xyz, order="C")
    directions = np.empty_like(normals, order="C")
    for start in range(0, len(q), block):
        section = slice(start, start + block)
        points[section], directions[section] = _pose_block(q[section], xyz[section], normals[section])
    return points, directions


def _pose_block(q, xyz, normals):
    x, y, z, w, a, b, c, d = np.ascontiguousarray(q.T)
    scale = 2 / np.maximum(x*x+y*y+z*z+w*w, 1e-8)
    xx, yy, zz, xy, xz, yz = x*x, y*y, z*z, x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    def rotate(array):
        u, v, r = array.T
        result = np.empty_like(array, order="C")
        result[:, 0] = u + scale * (-(yy+zz)*u + (xy-wz)*v + (xz+wy)*r)
        result[:, 1] = v + scale * ((xy+wz)*u - (xx+zz)*v + (yz-wx)*r)
        result[:, 2] = r + scale * ((xz-wy)*u + (yz+wx)*v - (xx+yy)*r)
        return result
    points = rotate(xyz)
    points[:, 0] += scale * (w*a - d*x + y*c - z*b)
    points[:, 1] += scale * (w*b - d*y + z*a - x*c)
    points[:, 2] += scale * (w*c - d*z + x*b - y*a)
    return points, rotate(normals)


@dataclass
class Skin:
    atlas: dict
    tracks: dict
    weights: object
    transforms: np.ndarray
    directions: np.ndarray
    neutral: np.ndarray
    owners: np.ndarray
    faces: np.ndarray
    tendon: np.ndarray
    shoulders: _ShoulderMotion | None = None

    def pose(self, index):
        points, normals = _pose(self.weights @ self.transforms[index], self.neutral, self.directions)
        if self.shoulders is not None:
            self.shoulders.apply(self.tracks["rig_moves"][index], points, normals)
        return points, normals

    def indices(self, keys, bellies, tendons, focus=""):
        mask = np.isin(self.atlas["keys"], tuple(keys))[self.owners]
        if not mask.any():
            return ()
        highlighted = (self.atlas["keys"] == focus)[self.owners] & mask
        groups = []
        for active in ([False, True] if highlighted.any() else [False]):
            for tendon, visible in ((False, bellies), (True, tendons)):
                if visible:
                    sub = mask & (highlighted == active) & (self.tendon == tendon)
                    if sub.any():
                        groups.append((tendon, active, self.faces[sub], self.owners[sub]))
        return tuple(groups)


def register(tracks, stop, path=ATLAS):
    """Build a disposable skin for one trial. No file is written to the project."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix, diags
    if tracks is None or stop.is_set() or not available(tracks):
        return None
    with np.load(path, allow_pickle=False) as package:
        atlas = dict(package)
    bones = list(tracks["rig_names"])
    src = _source_bones(atlas)
    if not set(bones) <= set(src) or not {"pelvis", "torso", "head", "femur_r", "femur_l"} <= set(bones):
        return None
    ids = np.flatnonzero(atlas["kinds"] != "bone")
    starts = atlas["vertex_bounds"][ids]
    vert = np.concatenate([np.arange(a, b) for a, b in starts])
    face_ids = np.concatenate([np.arange(a, b) for a, b in atlas["face_bounds"][ids]])
    owners = np.repeat(ids, np.diff(atlas["face_bounds"][ids]).ravel())
    inv = np.full(len(atlas["vertices"]), -1, np.int32)
    inv[vert] = np.arange(len(vert))
    faces = inv[atlas["faces"][face_ids]]
    if faces.min() < 0:
        raise ValueError("解剖网格索引无效。")
    xyz, normal = atlas["vertices"][vert], atlas["normals"][vert]
    valid = [name in _candidates(atlas["names_en"][i], atlas["regions"][i], atlas["sides"][i])
             for i in ids for name in bones]
    allowed = np.repeat(np.reshape(valid, (len(ids), len(bones))), np.diff(starts).ravel(), axis=0)
    trees = {name: cKDTree(src[name]) for name in bones}
    weights = _weights(xyz, allowed, trees, bones, stop)
    if weights is None:
        return None
    _attachment_weights(atlas, ids, weights, xyz, bones, allowed)
    # Smooth on connected triangles only. Adjacent muscles may slide independently.
    i, j = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    adj = coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(len(xyz),)*2).tocsr()
    adj += adj.T
    adj = diags(1/np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1)) @ adj
    for _ in range(5):
        weights = .55 * weights + .45 * (adj @ weights)
    rows = _attachment_weights(atlas, ids, weights, xyz, bones, allowed, shared_insertions=True)
    fitted = np.zeros_like(xyz)
    directions = np.zeros_like(normal)
    cage = [i for i in np.flatnonzero(atlas["kinds"] == "bone")
            if atlas["names_en"][i].endswith(("rib", "sternum", "Scapula", "Clavicle", "Xiphoid process"))]
    src["torso"] = np.concatenate([atlas["vertices"][slice(*atlas["vertex_bounds"][i])] for i in cage])
    for j, body in enumerate(bones):
        mat, offset = _fit(src[body], tracks["rig_bounds"][j], body)
        idx = np.flatnonzero(weights[:, j])
        w = weights[idx, j, None]
        points = xyz[idx] @ mat.T + offset
        if body == "torso":
            _thoracic_relief(points, src[body] @ mat.T + offset, tracks.get("rig_chest", ()))
        fitted[idx] += points * w
        directions[idx] += (normal[idx] @ np.linalg.inv(mat)) * w
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    transforms = _quaternions(tracks["rig_moves"], bones)
    shoulders = _ShoulderMotion.prepare(rows, weights, fitted, faces)
    return Skin(atlas, tracks, _operators(weights), transforms, directions, fitted, owners, faces,
                atlas["face_tendon"][face_ids], shoulders)
