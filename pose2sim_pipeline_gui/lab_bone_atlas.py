"""Optional registered display bones. Native OpenSim measurements stay separate."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .lab_osim import _chest_parts, _corner_normals
from .lab_shoulder import GH_CENTERS, shoulder_neutral


ATLAS = Path(__file__).with_name("atlas") / "bone_atlas.npz"
_FORMAT = "Z-Anatomy-Sample/b6da5cd4/bones/1"

# Reference centres in metres in the pinned atlas, determined before
# registration. Mirror Z for the left side. See atlas/README.md.
_HIP = np.array([-.00502119, .86056811, .08361944])
_KNEE = np.array([-.03543445, .45466370, .074])
_ANKLE = np.array([-.037, .069, .075])
_TALUS = np.array([[-.06610496, .04986256, .05364571], [-.00704074, .08547542, .09575537]])
_ELBOW = np.array([-.03548, 1.10253, .214])
_RADIAL = np.array([-.030, 1.088, .238])
_WRIST = np.array([.015, .859, .262])
_LUMBOSACRAL = np.array([-.018, .964, 0.])


def _native_parts():
    parts = {"pelvis": {"r_pelvis.vtp", "l_pelvis.vtp"}, "sacrum": {"sacrum.vtp"}}
    for side in ("r", "l"):
        for bone in ("humerus", "radius", "ulna"):
            parts[bone + "_" + side] = {f"{bone}_{side}v.vtp"}
        parts["femur_" + side] = {f"femur_{side}.vtp"}
        parts["tibia_" + side] = {f"tibia_{side}.vtp", f"fibula_{side}.vtp"}
    return parts


@lru_cache(maxsize=1)
def load_bones(path=ATLAS):
    """Local-index surfaces in the same coordinate system as the muscle atlas."""
    with np.load(path, allow_pickle=False) as package:
        if str(package["version"]) != _FORMAT:
            raise ValueError("骨骼图谱版本不匹配。")
        points, faces, normals = (package[key] for key in ("vertices", "faces", "normals"))
        if (points.ndim != 2 or points.shape[1] != 3 or normals.shape != points.shape
                or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
                or not np.isfinite(points).all() or not np.isfinite(normals).all()):
            raise ValueError("骨骼网格无效。")
        bones = {}
        v = f = 0
        for key, end_v, end_f in zip(package["keys"], package["vertices_ends"], package["faces_ends"], strict=True):
            triangles = faces[f:end_f]
            if (not len(triangles) or key in bones or end_v > len(points) or end_f > len(faces)
                    or triangles.min() < 0 or triangles.max() >= end_v - v):
                raise ValueError("骨骼索引无效。")
            bones[str(key)] = points[v:end_v], triangles, normals[v:end_v]
            v, f = end_v, end_f
        if v != len(points) or f != len(faces) or len(bones) != 20:
            raise ValueError("骨骼图谱不完整。")
    return bones


def _unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("骨骼参照点重合。")
    return vector / length


def _basis(axis, transverse):
    u = _unit(axis)
    w = _unit(np.cross(u, transverse))
    return np.column_stack((u, np.cross(w, u), w))


def _between(a, b, start, end, *, width=None):
    """Fit both joint centres and keep an orthogonal transverse section."""
    transverse = np.array([0., 0., 1.])
    length_scale = np.linalg.norm(end - start) / np.linalg.norm(b - a)
    radial = length_scale if width is None else width
    matrix = _basis(end - start, transverse) @ np.diag([length_scale, radial, radial]) @ _basis(b - a, transverse).T
    return np.column_stack((matrix, start - matrix @ a))


def _pelvis(centers):
    # Both hip bones, the sacrum and coccyx share one fitted shape. Scaling
    # the sacrum independently would reopen the source sacroiliac interfaces.
    right, left = centers["RHip"], centers["LHip"]
    midpoint = (right + left) * .5
    origin = _HIP * [1, 1, 0]
    source_axis = _LUMBOSACRAL - origin
    target_axis = centers["Lumbar"] - midpoint
    length = np.linalg.norm(target_axis) / np.linalg.norm(source_axis)
    width = np.linalg.norm(right - left) / (2 * _HIP[2])
    scale = np.diag([length, width, np.sqrt(length * width)])
    matrix = _basis(target_axis, right - left) @ scale @ _basis(source_axis, np.array([0., 0., 1.])).T
    return np.column_stack((matrix, midpoint - matrix @ origin))


def _ankle_reference(model, ids, side, ankle):
    """Transfer the ankle origin's relative position in the native talus."""
    sign = np.array([1., 1., 1. if side == "r" else -1.])
    if "talus_" + side in ids:
        box = model["rig_bounds"][ids["talus_" + side]]
        if np.all(ankle > box[0]) and np.all(ankle < box[1]):
            ratio = (ankle - box[0]) / (box[1] - box[0])
            source = _TALUS * sign
            return source.min(0) + ratio * np.ptp(source, axis=0)
    return _ANKLE * sign


def _registrations(model, bones=None):
    if bones is None:
        bones = load_bones()
    ids = {name: i for i, name in enumerate(model["rig_names"])}
    centers = dict(zip(model["bone_joint_names"], model["bone_joint_centers"], strict=True))
    pelvis = _pelvis(centers)
    entries = {"Sacrum": ("sacrum", pelvis), "Coccyx": ("sacrum", pelvis)}
    for side in ("r", "l"):
        label = side.upper()
        sign = np.array([1., 1., 1. if side == "r" else -1.])
        hip, knee, ankle = (centers[label + k] for k in ("Hip", "Knee", "Ankle"))
        shoulder, elbow, wrist = (centers[label + k] for k in ("Shoulder", "Elbow", "Wrist"))
        forearm = centers[label + "Forearm"]

        def segment(body, parts, a, b, start, end):
            # Estimate one transverse scale from both in-plane extents of
            # the *scaled model*. Never stretch just the medial surface.
            source = np.concatenate([bones[part + "." + side][0] for part in parts])
            fixed = _between(a, b, start, end)
            extent = np.ptp(source @ fixed[:, :3].T, axis=0)
            target = np.ptp(model["rig_bounds"][ids[body + "_" + side]], axis=0)
            ratio = np.sqrt((target[0] * target[2]) / (extent[0] * extent[2]))
            if not .65 < ratio < 1.5:
                raise ValueError("骨段比例与参考网格不匹配。")
            return _between(a, b, start, end, width=ratio * np.linalg.norm(fixed[:, 0]))

        thigh = segment("femur", ("Femur",), _HIP * sign, _KNEE * sign, hip, knee)
        source_ankle = _ankle_reference(model, ids, side, ankle)
        shank = segment("tibia", ("Tibia", "Fibula"), _KNEE * sign, source_ankle, knee, ankle)
        arm = segment("humerus", ("Humerus",), GH_CENTERS[side], _ELBOW * sign, shoulder, elbow)
        ulna = segment("ulna", ("Ulna",), _ELBOW * sign, _WRIST * sign, elbow, wrist)
        radius = segment("radius", ("Radius",), _RADIAL * sign, _WRIST * sign, forearm, wrist)
        for key, owner, matrix in (
            ("Hip bone", "pelvis", pelvis), ("Femur", "femur_" + side, thigh),
            ("Tibia", "tibia_" + side, shank), ("Fibula", "tibia_" + side, shank),
            ("Humerus", "humerus_" + side, arm), ("Ulna", "ulna_" + side, ulna),
            ("Radius", "radius_" + side, radius),
        ):
            entries[key + "." + side] = owner, matrix
    return entries


def _condyle_scale(key, model, end, axis, length, matrix):
    if model is None or "rig_condyles" not in model:
        return 1.
    native = model["rig_condyles"]["rl".index(key[-1])]
    if not np.all(native > 0):
        return 1.
    # The same factor applies to the reference bone and its soft tissue.
    # Always use the complete atlas femur to estimate it.
    src = load_bones()[key][0] - end
    band = src[(src @ axis) > -.08 * length] @ matrix.T
    ratio = native / np.ptp(band, axis=0)[[0, 2]]
    if not np.all((ratio >= .75) & (ratio <= 1.25)):
        return 1.
    return np.sqrt(np.prod(ratio))


def _fit_surface(key, part, fit, model=None):
    vertices, triangles, normals = part
    matrix = fit[:, :3]
    xyz = vertices @ matrix.T + fit[:, 3]
    n = normals @ np.linalg.inv(matrix)
    if key.startswith(("Humerus.", "Femur.")):
        # Preserve the articular head as a sphere under the subject's
        # transverse scale. Absorb the axial size difference in the shaft.
        side = key[-1]
        mirror = np.array([1., 1., 1. if side == "r" else -1.])
        if key.startswith("Humerus."):
            start, end = GH_CENTERS[side], _ELBOW * mirror
        else:
            start, end = _HIP * mirror, _KNEE * mirror
        axis = _unit(end - start)
        length = np.linalg.norm(end - start)
        target = matrix @ axis
        axial = np.linalg.norm(target)
        direction = target / axial
        radial = np.sqrt(np.linalg.det(matrix) / axial)
        s = (vertices - start) @ axis / length
        t = np.clip((s - .12) / .76, 0, 1)
        shift = length * (axial - radial) * (t*t*(3 - 2*t) - s)
        xyz += shift[:, None] * direction
        # Apply the inverse transpose of the resulting local Jacobian.
        scale = radial + (axial - radial) * 6 * t * (1 - t) / .76
        if np.min(scale) <= 0:
            raise ValueError("骨段轴向缩放无效。")
        n += ((normals @ axis) * (1 / scale - 1 / axial))[:, None] * direction
        if key.startswith("Femur."):
            ratio = _condyle_scale(key, model, end, axis, length, matrix)
            if ratio != 1.:
                # Blend once in neutral space about the knee centre. The
                # complete fitted bone remains rigid during playback.
                delta = xyz - (matrix @ end + fit[:, 3])
                factor = 1 + (ratio - 1) * t*t*(3 - 2*t)
                derivative = (ratio - 1) * 6 * t * (1 - t) / (.76 * length * scale)
                jac = factor + derivative * (delta @ direction)
                if np.min(jac) <= 0:
                    raise ValueError("股骨髁缩放无效。")
                n -= ((n * delta).sum(axis=1) * derivative / jac)[:, None] * direction
                xyz += (factor - 1)[:, None] * delta
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1.e-12)
    return xyz, triangles, n


def neutral_surface(model, key):
    """The exact neutral display surface used for separation checks."""
    bones = load_bones()
    if key.startswith(("Scapula.", "Clavicle.")):
        name, side = key.split(".")
        fit = shoulder_neutral(model)[name.lower() + "_" + side]
    else:
        fit = _registrations(model, bones)[key][1]
    return _fit_surface(key, bones[key], fit, model)


@dataclass
class BoneAtlas:
    geometry: dict
    shoulder_poses: np.ndarray | None
    mappings: dict

    def display(self, shoulder):
        if shoulder and self.shoulder_poses is not None:
            return {**self.geometry, "poses": self.shoulder_poses}
        return self.geometry


def register(model, path=ATLAS):
    """Build a dedicated renderer record, retaining every original array."""
    if "bone_joint_centers" not in model:
        return None
    try:
        bones = load_bones() if path == ATLAS else load_bones(path)
        return _register(model, bones)
    except (OSError, EOFError, TypeError, ValueError, KeyError, IndexError, BadZipFile, np.linalg.LinAlgError):
        return None


def _register(model, bones):
    mappings = _registrations(model, bones)
    ids = {name: i for i, name in enumerate(model["rig_names"])}
    keep = np.ones(len(model["group"]), bool)
    replacements = _native_parts()
    shoulder = {}
    offset = 0
    for body, filename, bounds in zip(model["bone_mesh_bodies"], model["bone_mesh_names"],
                                      model["bone_mesh_bounds"], strict=True):
        if bounds[0] != offset or not offset < bounds[1] <= len(keep):
            return None
        offset = bounds[1]
        section = slice(*bounds)
        if body in replacements:
            if filename not in replacements[body]:
                return None
            replacements[body].remove(filename)
            keep[section] = False
        elif body == "torso" and filename == "hat_ribs_scap.vtp":
            mask = _chest_parts(model["vertices"][section])
            if mask is not None:
                rest = shoulder_neutral(model)
                if len(rest) == 4:
                    if shoulder:
                        return None
                    shoulder = rest
                    keep[section] = ~mask
                    for owner, matrix in shoulder.items():
                        bone, side = owner.split("_")
                        mappings[bone.title() + "." + side] = owner, matrix
    if offset != len(keep) or any(replacements.values()):
        return None
    values = [model["vertices"][keep]]
    normals = [model["normals"][keep]]
    groups = [model["group"][keep]]
    poses = [model["poses"]]
    moving = {}
    if shoulder:
        try:
            from .lab_shoulder import shoulder_motion
            moving, quality = shoulder_motion(model)
            if not any(side["usable"] for side in quality.values()):
                moving = {}
        except (ImportError, ValueError, KeyError):
            moving = {}
        if not moving or set(moving) != set(shoulder) or any(
            m.shape != (len(model["poses"]), 3, 4) or not np.isfinite(m).all() for m in moving.values()
        ):
            moving = {}
    dynamic = [model["poses"]]
    offsets = {}
    for key, (owner, fit) in mappings.items():
        matrix = fit[:, :3]
        if np.linalg.det(matrix) <= 0 or not np.isfinite(fit).all():
            return None
        if owner not in offsets:
            offsets[owner] = model["poses"].shape[1] + len(offsets)
            base = "torso" if owner in shoulder else owner
            movement = model["rig_moves"][:, ids[base]]
            poses.append(movement[:, None])
            dynamic.append(moving.get(owner, movement)[:, None])
        vertices, triangles, n = _fit_surface(key, bones[key], fit, model)
        transformed = vertices.astype("f4")[triangles]
        values.append(transformed)
        normals.append(_corner_normals(transformed, n.astype("f4")[triangles]))
        groups.append(np.full(len(triangles), offsets[owner], np.int32))
    geometry = dict(vertices=np.concatenate(values), normals=np.concatenate(normals),
                    poses=np.concatenate(poses, axis=1), group=np.concatenate(groups))
    animated = np.concatenate(dynamic, axis=1).astype("f4") if moving else None
    return BoneAtlas(geometry, animated, mappings)
