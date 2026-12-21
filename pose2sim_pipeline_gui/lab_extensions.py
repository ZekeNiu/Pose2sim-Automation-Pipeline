"""Auxiliary OpenSim paths, independent of the IK and force models.

Only the three single-joint elbow paths per side are used by the motion worker.
See docs/肌群扩展试验.md for registration checks and external validation limits.
"""

from __future__ import annotations

import hashlib
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .lab_osim import _mesh


ARM26_HASH = "e2224d0044eb393b05d64926c3fa1682c451a9adc7f510e5517ef9958d3d41b9"
ULNA_HASH = "f277b9404b127c1a14f300275a98a95d5282f5394431c9e819426f33e455bffa"
TLSM_HASH = "e488ae2cf67be3de36f569cab514e181bfa89d5186d998f1627b461b4498fd47"
ELBOW = ("BRA", "TRIlat", "TRImed")
ABDOMEN = ("TR2", "TR3", "TR4")

# Arm26, OpenSim Development Team (Reinbolt, Seth, Habib and Hamner),
# adapted from Kate Holzbaur, CC BY 3.0. See atlas/NOTICE.md.
# SI units. The offline audit verifies every constant against the source
# model and the distal 3% centroid of the source ulna mesh.
_CENTER = (.0061, -.2904, -.0123)
_AXIS = (.04940001, .03660001, .99810825)
_DISTAL = (-.0008782857070660352, -.24518585630825587, .047270571546895165)
_WRAP_CENTER = (.0028, -.2919, -.0069)
_WRAP_ROTATION = (-.14015, -.00628319, .154985)
_RADIUS, _LENGTH = .016, .05
_TRICEPS = ((-.03184, -.22637, -.01217), (-.01743, -.26757, -.01208), (-.0219, .01046, -.00078))
_ELBOW_POINTS = {
    "BRA": ((.0068, -.1739, -.0036), (-.0032, -.0239, .0009)),
    "TRIlat": ((-.00599, -.12646, .00428), (-.02344, -.14528, .00928), *_TRICEPS),
    "TRImed": ((-.00838, -.13695, -.00906), (-.02601, -.15139, -.0108), *_TRICEPS),
}


@dataclass(frozen=True)
class Cylinder:
    body: str
    center: np.ndarray
    rotation: np.ndarray
    radius: float
    length: float
    quadrant: str


@dataclass(frozen=True)
class Candidate:
    name: str
    # Only the last point is on the second body. All others are on the first.
    bodies: tuple[str, str]
    points: np.ndarray
    wrap: Cylinder


@dataclass(frozen=True)
class ElbowRegistration:
    paths: tuple[Candidate, ...]
    axis: np.ndarray
    center: np.ndarray
    humerus_scale: float
    ulna_scale: float
    shoulder_residual_mm: float
    ulna_residual_mm: float
    zero_offset_deg: float


def verify(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"参考文件版本不匹配 {path.name}")


def _node(root, xpath: str):
    part = root.find(xpath)
    if part is None:
        raise ValueError(f"缺少配准所需结构 {xpath}")
    return part


def _vector(node, tag: str):
    v = np.array((_node(node, tag).text or "").split(), dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError(f"无效三维参数 {tag}")
    return v


def _rot(v):
    # OpenSim PhysicalOffsetFrame and WrapObject both use body-fixed XYZ.
    return Rotation.from_euler("XYZ", v).as_matrix()


def _unit(v):
    n = np.linalg.norm(v)
    if not np.isfinite(n) or n < 1.0e-10:
        raise ValueError("无法判定骨段方向")
    return v / n


def _basis(proximal, axis, side):
    if side not in {"l", "r"}:
        raise ValueError("侧别必须为 l 或 r")
    z = _unit(axis)
    x = _unit(np.cross(proximal, z))
    # A flexion axis is an axial vector. Under reflection, its sign is opposite
    # to that of a polar vector, e.g. an attachment's mediolateral offset.
    return np.column_stack((x, np.cross(z, x), z if side == "r" else -z))


def _joint(root, kind, name, parent, child):
    joint = _node(root, f".//JointSet/objects/{kind}[@name='{name}']")
    frames = []
    for tag, body in (("socket_parent_frame", parent), ("socket_child_frame", child)):
        frame = _node(joint, f"frames/PhysicalOffsetFrame[@name='{joint.findtext(tag)}']")
        if frame.findtext("socket_parent") != f"/bodyset/{body}":
            raise ValueError(f"关节参考系不匹配 {name}")
        frames.append(frame)
    return joint, *frames


def _mesh_scale(root, body, file):
    mesh = _node(root, f".//Body[@name='{body}']/attached_geometry/Mesh")
    if mesh.findtext("socket_frame") != ".." or mesh.findtext("mesh_file") != file:
        raise ValueError(f"骨段网格不匹配 {body}")
    scale = _vector(mesh, "scale_factors")
    if np.any(scale <= 0):
        raise ValueError(f"无效骨段比例 {body}")
    return scale


def _distal(path: Path, scale):
    # Elbow origin to centroid of the most distal 3% of ulnar mesh vertices.
    # This is a geometric proxy for bone size, not a palpated landmark.
    vertices = np.unique(_mesh(path, scale)[0].reshape(-1, 3), axis=0)
    return vertices[vertices[:, 1] <= np.quantile(vertices[:, 1], 0.03)].mean(axis=0)


def _source_path(root, name):
    path = _node(root, f".//ForceSet/objects/*[@name='{name}']/GeometryPath")
    points = path.findall("PathPointSet/objects/*")
    if len(points) < 2 or any(p.tag != "PathPoint" for p in points):
        raise ValueError(f"需要固定附着与经由点 {name}")
    bodies = [p.findtext("socket_parent_frame").split("/")[-1] for p in points]
    if len(set(bodies[:-1])) != 1 or bodies[0] == bodies[-1]:
        raise ValueError(f"不支持的跨骨段路径 {name}")
    wrap = _node(path, "PathWrapSet/objects/PathWrap").findtext("wrap_object")
    return (bodies[0], bodies[-1]), np.stack([_vector(p, "location") for p in points]), wrap


def register_elbow(model_path: Path, arm26_path: Path, side: str, geometry_dir: Path) -> ElbowRegistration:
    """Audit the compact reference against the original files before registering."""
    if side not in {"l", "r"}:
        raise ValueError("侧别必须为 l 或 r")
    verify(arm26_path, ARM26_HASH)
    source_ulna = arm26_path.with_name("arm_r_ulna.vtp")
    verify(source_ulna, ULNA_HASH)
    src = ET.parse(arm26_path)
    ref_joint, ref_hum, _ = _joint(src, "CustomJoint", "r_elbow", "r_humerus", "r_ulna_radius_hand")
    wrap = _node(src, ".//WrapCylinder[@name='TRI']")
    checks = [
        (_vector(ref_hum, "translation"), _CENTER),
        (_vector(ref_joint, "SpatialTransform/TransformAxis[@name='rotation1']/axis"), _AXIS),
        (_distal(source_ulna, np.ones(3)), _DISTAL),
        (_vector(wrap, "translation"), _WRAP_CENTER),
        (_vector(wrap, "xyz_body_rotation"), _WRAP_ROTATION),
        (float(wrap.findtext("radius")), _RADIUS),
        (float(wrap.findtext("length")), _LENGTH),
    ]
    for name in ELBOW:
        bodies, pts, wrap_name = _source_path(src, name)
        if bodies != ("r_humerus", "r_ulna_radius_hand") or wrap_name != "TRI":
            raise ValueError(f"Arm26 路径不匹配 {name}")
        checks.append((pts, _ELBOW_POINTS[name]))
    if any(not np.allclose(a, b, atol=1e-14, rtol=0) for a, b in checks):
        raise ValueError("Arm26 几何参数有差异")
    return _map_elbow(ET.parse(model_path), side, geometry_dir)


def _map_elbow(dst, side, geometry_dir):
    """Map humerus and ulna separately, retaining the scaled model's hinge."""
    hum, uln = "humerus_" + side, "ulna_" + side
    _, _, shoulder = _joint(dst, "CustomJoint", "acromial_" + side, "torso", hum)
    target_joint, dst_hum, dst_uln = _joint(dst, "PinJoint", "elbow_" + side, hum, uln)
    _node(target_joint, f"coordinates/Coordinate[@name='elbow_flex_{side}']")
    if (not np.allclose(_vector(dst_uln, "orientation"), _vector(dst_hum, "orientation"))
            or not np.allclose(_vector(dst_uln, "translation"), 0)):
        raise ValueError("模型肘关节零位不匹配")
    src_center = np.array(_CENTER)
    dst_center = _vector(dst_hum, "translation")
    src_axis = _unit(np.array(_AXIS))
    dst_axis = _rot(_vector(dst_hum, "orientation"))[:, 2]
    proximal = _vector(shoulder, "translation") - dst_center
    sh = np.linalg.norm(proximal) / np.linalg.norm(src_center)
    h_map = _basis(proximal, dst_axis, side) @ _basis(-src_center, src_axis, "r").T
    mesh = f"ulna_{side}v.vtp"
    ref_distal = np.array(_DISTAL)
    distal = _distal(geometry_dir / mesh, _mesh_scale(dst, uln, mesh))
    su = np.linalg.norm(distal) / np.linalg.norm(ref_distal)
    u_map = _basis(-distal, dst_axis, side) @ _basis(-ref_distal, src_axis, "r").T
    angle_offset = Rotation.from_matrix(u_map @ h_map.T).as_rotvec() @ dst_axis

    # Reverse the cylinder's longitudinal coordinate on the left to keep the
    # rotated frame proper. The surface is symmetric about z=0.
    orient = h_map @ _rot(_WRAP_ROTATION)
    if side == "l":
        orient[:, 2] *= -1
    cylinder = Cylinder(
        hum, dst_center + sh * h_map @ (_WRAP_CENTER - src_center), orient,
        sh * _RADIUS, sh * _LENGTH, "all",
    )
    paths = []
    for name in ELBOW:
        pts = np.array(_ELBOW_POINTS[name])
        pts[:-1] = dst_center + sh * (pts[:-1] - src_center) @ h_map.T
        pts[-1] = su * u_map @ pts[-1]
        # A free choice of wrapping side lets BRA jump behind the joint near
        # extension. Preserve its anterior course. Audit both choices separately.
        surface = replace(cylinder, quadrant="x") if name == "BRA" else cylinder
        paths.append(Candidate(f"ext_{name}_{side}", (hum, uln), pts, surface))
    return ElbowRegistration(
        tuple(paths), dst_axis, dst_center, sh, su,
        1000 * np.linalg.norm(-sh * h_map @ src_center - proximal),
        1000 * np.linalg.norm(su * u_map @ ref_distal - distal), np.rad2deg(angle_offset),
    )


def register_transversus(model_path: Path, tlsm_path: Path, side: str) -> tuple[Candidate, ...]:
    """Screen TR2–4 only. TR1 requires a rib, TR5 needs separate pelvic registration."""
    if side not in {"l", "r"}:
        raise ValueError("侧别必须为 l 或 r")
    verify(tlsm_path, TLSM_HASH)
    src, dst = ET.parse(tlsm_path), ET.parse(model_path)

    def abdominal_size(root):
        ell = _node(root, ".//Body[@name='Abdomen']//WrapEllipsoid[@name='Abdomen']")
        if any(np.any(_vector(ell, k)) for k in ("translation", "xyz_body_rotation")):
            raise ValueError("腹部参考系发生变化")
        size = _vector(ell, "dimensions")
        if (size <= 0).any():
            raise ValueError("腹部尺度无效")
        return size

    abdomen = abdominal_size(dst) / abdominal_size(src)
    paths = []
    for name in ABDOMEN:
        source_name = f"{name}_{side}"
        bodies, pts, wrap_name = _source_path(src, source_name)
        lumbar = "lumbar" + name[-1]
        if bodies != (lumbar, "Abdomen"):
            raise ValueError(f"腹部路径不匹配 {source_name}")
        file = lumbar + ".vtp"
        scale = _mesh_scale(dst, lumbar, file) / _mesh_scale(src, lumbar, file)
        pts[0] *= scale
        pts[1] *= abdomen
        aux = f"Abd_{side.upper()}_L{name[-1]}"
        _, a, b = _joint(src, "WeldJoint", aux, lumbar, aux)
        rotation = _rot(_vector(a, "orientation")) @ _rot(_vector(b, "orientation")).T
        offset = _vector(a, "translation") - rotation @ _vector(b, "translation")
        wrap = _node(src, f".//Body[@name='{aux}']//WrapCylinder[@name='{wrap_name}']")
        center = scale * (offset + rotation @ _vector(wrap, "translation"))
        axes = rotation @ _rot(_vector(wrap, "xyz_body_rotation"))
        # A nonuniform scale produces an elliptical section. Approximate it by
        # a circle of equal area and audit sensitivity to the assumed radius.
        basis = scale[:, None] * axes
        z = _unit(basis[:, 2])
        y = _unit(np.cross(z, basis[:, 0]))
        orient = np.column_stack((np.cross(y, z), y, z))
        radial = np.sqrt(np.linalg.det(basis) / np.linalg.norm(basis[:, 2]))
        cylinder = Cylinder(
            lumbar, center, orient, radial * float(wrap.findtext("radius")),
            np.linalg.norm(basis[:, 2]) * float(wrap.findtext("length")), wrap.findtext("quadrant"),
        )
        paths.append(Candidate("ext_" + source_name, bodies, pts, cylinder))
    return tuple(paths)


def _text(values):
    return " ".join(f"{x:.17g}" for x in values)


def load_auxiliary(model_path: Path, paths: tuple[Candidate, ...]):
    """Return a separate in-memory model with disabled geometric paths only."""
    import opensim as osim

    if not paths or len({p.name for p in paths}) != len(paths):
        raise ValueError("需要互不重复的辅助路径")
    tree = ET.parse(model_path)
    forces = _node(tree, ".//ForceSet")
    forces.clear()
    objects = ET.SubElement(forces, "objects")
    for path in paths:
        wrap = path.wrap
        if (path.points.ndim != 2 or path.points.shape[1] != 3 or len(path.points) < 2
                or not np.isfinite(path.points).all()
                or not np.isfinite([*wrap.center, wrap.radius, wrap.length]).all()
                or min(wrap.radius, wrap.length) <= 0
                or not np.allclose(wrap.rotation.T @ wrap.rotation, np.eye(3))
                or not np.isclose(np.linalg.det(wrap.rotation), 1)):
            raise ValueError(f"无效的辅助路径参数 {path.name}")
        body = _node(tree, f".//Body[@name='{wrap.body}']")
        wrap_set = body.find("WrapObjectSet")
        if wrap_set is None:
            wrap_set = ET.SubElement(body, "WrapObjectSet", name="wrapobjectset")
        containers = wrap_set.find("objects")
        if containers is None:
            containers = ET.SubElement(wrap_set, "objects")
        name = path.name + "_surface"
        cylinder = ET.SubElement(containers, "WrapCylinder", name=name)
        ET.SubElement(cylinder, "translation").text = _text(wrap.center)
        ET.SubElement(cylinder, "xyz_body_rotation").text = _text(Rotation.from_matrix(wrap.rotation).as_euler("XYZ"))
        ET.SubElement(cylinder, "quadrant").text = wrap.quadrant
        ET.SubElement(cylinder, "radius").text = str(wrap.radius)
        ET.SubElement(cylinder, "length").text = str(wrap.length)
        force = ET.SubElement(objects, "PathActuator", name=path.name)
        ET.SubElement(force, "appliesForce").text = "false"
        geometry = ET.SubElement(force, "GeometryPath", name="path")
        points = ET.SubElement(ET.SubElement(geometry, "PathPointSet"), "objects")
        for i, pt in enumerate(path.points):
            point = ET.SubElement(points, "PathPoint", name=f"{path.name}_p{i}")
            owner = path.bodies[1 if i == len(path.points) - 1 else 0]
            ET.SubElement(point, "socket_parent_frame").text = "/bodyset/" + owner
            ET.SubElement(point, "location").text = _text(pt)
        wraps = ET.SubElement(ET.SubElement(geometry, "PathWrapSet"), "objects")
        target = ET.SubElement(wraps, "PathWrap", name="pathwrap")
        ET.SubElement(target, "wrap_object").text = name
        ET.SubElement(target, "method").text = "hybrid"
        ET.SubElement(target, "range").text = "-1 -1"
    with tempfile.TemporaryDirectory(prefix="ml_extension_") as folder:
        path = Path(folder) / "auxiliary.osim"
        tree.write(path, encoding="utf-8", xml_declaration=True)
        return osim.Model(str(path))


def world_path(actuator, state):
    """OpenSim path and sampled wrap arcs in ground (m), for rendering only."""
    import opensim as osim

    path = actuator.getGeometryPath().getCurrentPath(state)
    result = []
    for i in range(path.getSize()):
        point = path.get(i)
        if point.getConcreteClassName() == "PathWrapPoint":
            arc = osim.PathWrapPoint.safeDownCast(point).getWrapPath(state)
            frame = point.getParentFrame()
            for j in range(arc.getSize()):
                result.append(frame.findStationLocationInGround(state, arc.get(j)).to_numpy())
        result.append(point.getLocationInGround(state).to_numpy())
    points = np.asarray(result)
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("辅助路径点无效")
    return points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1.0e-9]]


def _elbow_consistent(flexion, lengths, neutral, direction, radius_mm):
    """Check the whole single-hinge curve, independent of replay frame order.

    Relative to the humerus, only the ulnar insertion moves. Its travel
    bounds length change for a continuous shortest path on the same side
    of a stationary cylinder. Check equal-angle repeats and neutral too.
    """
    angle = np.r_[0., flexion]
    length = np.r_[neutral, lengths]
    if (not np.isfinite(length).all() or not np.isfinite(angle).all()
            or np.any(length <= 0) or not radius_mm > 0):
        return False
    order = np.argsort(angle)
    change = direction * np.diff(length[order])
    travel = radius_mm * np.diff(angle[order])
    return bool(np.all((change >= -1e-7) & (change <= travel + 1e-7)))


def _elbow_tracks(model_path, registrations, fields, values):
    import opensim as osim

    from .lab_anatomy import _ground_path, _pack_paths, _STATION_ATOL, neutral_state

    paths = tuple(path for ref in registrations.values() for path in ref.paths)
    model = load_auxiliary(model_path, paths)
    state = model.initSystem()
    rest = neutral_state(model, state, osim)
    if rest is None:
        return {}
    selected = [(q, fields[q.getName()]) for q in model.getCoordinateSet() if q.getName() in fields]
    records = []
    neutral, disagreement = {}, {}
    elbows = {side: model.getCoordinateSet().get("elbow_flex_" + side) for side in registrations}
    eligible = set(registrations)
    for path in paths:
        key = path.name
        act = osim.PathActuator.safeDownCast(model.getForceSet().get(key))
        if act is None or act.get_appliesForce():
            continue
        geometry = act.getGeometryPath()
        points, delta = _ground_path(osim, rest, geometry)
        if points is None or delta > _STATION_ATOL:
            continue
        neutral[key] = (1000 * act.getLength(rest), points)
        disagreement[key] = delta
        records.append((key, act, geometry, np.empty(len(values)), []))

    for i, row in enumerate(values):
        state.setTime(float(row[fields["time"]]))
        for q, column in selected:
            q.setValue(state, float(row[column]), False)
        model.realizePosition(state)
        for side, q in elbows.items():
            # Do not show a clamped or locked default in place of an input.
            if not abs(q.getValue(state) - row[fields[q.getName()]]) < 1e-10:
                eligible.discard(side)
        for key, act, geometry, lengths, points in records:
            lengths[i] = 1000 * act.getLength(state)
            xyz, delta = _ground_path(osim, state, geometry)
            points.append(xyz)
            disagreement[key] = max(disagreement[key], delta)

    accepted = []
    by_name = {p.name: p for p in paths}
    for record in records:
        key, _, _, lengths, points = record
        if key[-1] not in eligible or disagreement[key] > _STATION_ATOL or any(p is None for p in points):
            continue
        side = key[-1]
        radius_mm = 1000 * np.linalg.norm(np.cross(registrations[side].axis, by_name[key].points[-1]))
        flexion = values[:, fields["elbow_flex_" + side]]
        direction = -1 if key.startswith("ext_BRA_") else 1
        if _elbow_consistent(flexion, lengths, neutral[key][0], direction, radius_mm):
            accepted.append(record)
    return _pack_paths(accepted, disagreement, neutral, [ARM26_HASH, ULNA_HASH])


def _merge_elbows(arrays, extra):
    """Merge only once every field is ready. Preserve the IK source hashes."""
    if not extra:
        return
    combined = {"anatomy_elbow_source": extra["anatomy_source"]}
    for suffix in ("keys", "length_mm", "wrap_disagreement_m", "bounds", "points",
                   "neutral_length_mm", "neutral_bounds", "neutral_points"):
        name = "anatomy_" + suffix
        more = extra[name]
        if suffix.endswith("bounds"):
            more = more + len(arrays[name.replace("bounds", "points")])
        combined[name] = np.concatenate((arrays[name], more))
    arrays.update(combined)


def append_elbows(arrays, model_path, folders, fields, values):
    """Append optional geometry only to an existing OpenSim replay export.

    'values' is the exact SI-coordinate matrix used by the worker. A missing
    model, pose chain, mesh, or neutral pose never substitutes template data.
    """
    if (not arrays or "anatomy_keys" not in arrays or not len(values)
            or any(key.startswith("ext_") for key in arrays["anatomy_keys"])):
        return
    # Ground paths depend on the complete pelvis-to-humerus pose, even
    # though lengths of these units depend only on elbow flexion.
    chain = {"time", "pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz"}
    chain.update(f"{segment}_{rotation}"
                 for segment in ("L5_S1", "L4_L5", "L3_L4", "L2_L3", "L1_L2", "L1_T12")
                 for rotation in ("Flex_Ext", "Lat_Bending", "axial_rotation"))
    if not chain <= fields.keys():
        return
    failures = (ET.ParseError, OSError, RuntimeError, ValueError, AttributeError, KeyError, IndexError)
    registrations = {}
    for side in ("r", "l"):
        if not {f"{name}_{side}" for name in ("arm_flex", "arm_add", "arm_rot", "elbow_flex")} <= fields.keys():
            continue
        folder = next((d for d in folders if (d / f"ulna_{side}v.vtp").is_file()), None)
        if folder is None:
            continue
        try:
            registrations[side] = _map_elbow(ET.parse(model_path), side, folder)
        except failures:
            continue
    if registrations:
        try:
            extra = _elbow_tracks(model_path, registrations, fields, values)
            _merge_elbows(arrays, extra)
        except failures:
            # The main model's original tracks remain complete and usable.
            return
