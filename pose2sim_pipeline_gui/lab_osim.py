"""Read actual OpenSim generalized coordinates and attached meshes in a worker process."""

from __future__ import annotations

import importlib.util
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .mot import read_mot


def _face_normals(triangles: np.ndarray) -> np.ndarray:
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    # Sliver faces in the detailed bone atlas can have twice-area below
    # 1e-10 m². The corner correction requires unit vectors even for those.
    lengths = np.linalg.norm(normals, axis=1)[:, None]
    np.divide(normals, lengths, out=normals, where=lengths > 0)
    return np.broadcast_to(normals[:, None, :], triangles.shape)


def _point_normals(piece, count, scale):
    """Use the VTP's active point normals, never merge coincident vertices or joints."""
    data = piece.find("PointData")
    if data is None or np.any(scale == 0):
        return None
    active = data.get("Normals", "Normals")
    item = next((a for a in data.findall("DataArray") if a.get("Name") == active), None)
    if item is None or item.get("format", "ascii") != "ascii" or item.get("NumberOfComponents") != "3":
        return None
    try:
        # The inverse transpose of a diagonal scale acts by componentwise division.
        raw = np.asarray((item.text or "").split(), dtype=np.float64).reshape(count, 3) / scale
    except ValueError:
        return None
    lengths = np.linalg.norm(raw, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        return None
    return (raw / lengths).astype(np.float32)


def _corner_normals(triangles, point_normals):
    """Keep VTP smoothing where it agrees with the incident triangle.

    A shared vertex on a very thin edge can point into one of its own
    triangles. Interpolating through that hemisphere creates a dark seam.
    Correct only affected corners, retaining the tangential component.
    """
    faces = _face_normals(triangles)
    if point_normals is None:
        return faces
    dot = np.sum(point_normals * faces, axis=2)
    # Keep a small positive normal component through a nearly tangent corner.
    # This threshold affects lighting alone, never positions or connectivity.
    repair = dot < .1
    if not np.any(repair):
        return point_normals
    result = point_normals.copy()
    adjusted = result[repair] + (.1 - dot[repair, None]) * faces[repair]
    result[repair] = adjusted / np.maximum(np.linalg.norm(adjusted, axis=1, keepdims=True), 1.e-10)
    return result


def _mesh(path: Path, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply identical fan triangulation to VTP positions and lighting normals."""
    xml = ET.parse(path)
    piece = xml.find(".//Piece")
    if piece is None:
        raise ValueError(f"无有效网格 {path.name}")

    def array(key, typ):
        item = piece.find(key)
        if item is None or item.get("format", "ascii") != "ascii":
            raise ValueError(f"请使用 ASCII VTP 几何文件 {path.name}")
        return np.fromstring(item.text or "", dtype=typ, sep=" ")

    points = array("Points/DataArray", np.float32).reshape(-1, 3)
    index = array("Polys/DataArray[@Name='connectivity']", np.int64)
    ends = array("Polys/DataArray[@Name='offsets']", np.int64)
    sizes = np.diff(ends, prepend=0)
    if (
        not len(ends)
        or ends[-1] != len(index)
        or (sizes < 3).any()
        or (index < 0).any()
        or (index >= len(points)).any()
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"几何文件无效 {path.name}")
    if np.all(sizes == 3):
        faces = index.reshape(-1, 3)
    else:
        faces = np.asarray(
            [
                (index[i], index[k], index[k + 1])
                for i, j in zip(np.r_[0, ends[:-1]], ends)
                for k in range(i + 1, j - 1)
            ],
            dtype=int,
        )
    triangles = points[faces] * scale
    normals = _point_normals(piece, len(points), scale)
    return triangles, _corner_normals(triangles, normals[faces] if normals is not None else None)


def _frames(model, root, folders, osim, *, include_mesh=False):
    for elem in root.findall(".//Body"):
        body = model.getBodySet().get(elem.get("name"))
        for node in (elem, *elem.findall(".//PhysicalOffsetFrame")):
            for mesh in node.findall("attached_geometry/Mesh"):
                if mesh.findtext("Appearance/visible", "true").lower() == "false":
                    continue
                filename = Path(mesh.findtext("mesh_file", "")).name
                path = next((d / filename for d in folders if (d / filename).is_file()), None)
                if not path or not filename.lower().endswith(".vtp"):
                    raise ValueError(f"找不到匹配的 VTP 几何文件 {filename}，请核对模型与 Geometry 目录。")
                frame = (
                    body
                    if node is elem
                    else osim.PhysicalFrame.safeDownCast(body.getComponent(node.get("name")))
                )
                if frame is None or mesh.findtext("socket_frame", "..") != "..":
                    raise ValueError(f"无法定位网格的参考系 {filename}")
                scale = np.fromstring(mesh.findtext("scale_factors", "1 1 1"), dtype=np.float32, sep=" ")
                part = (frame, *_mesh(path, scale.reshape(3)))
                yield (*part, path) if include_mesh else part


def _chest_parts(triangles):
    """Split the known OpenSim cage by connectivity, never by a spatial cut."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(triangles) != 9680:
        return None
    points, inverse = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3)
    edges = (faces.ravel(), np.roll(faces, 1, axis=1).ravel())
    graph = coo_matrix((np.ones(faces.size), edges), shape=(len(points),) * 2)
    count, components = connected_components(graph, directed=False)
    if count != 29:
        return None
    sizes = np.bincount(components)
    drop = []
    for size in (798, 264):  # scapula and clavicle
        pair = np.flatnonzero(sizes == size)
        if len(pair) != 2 or {np.sign(points[components == j, 2].mean()) for j in pair} != {-1, 1}:
            return None
        drop.extend(pair)
    return np.isin(components[faces[:, 0]], drop)


def _joint_frames(model):
    """Share the same joint origins between display bones, skin and markers."""
    joints = model.getJointSet()
    frames = {}
    for side in ("r", "l"):
        for kind, names in (
            ("Knee", ("walker_knee_", "knee_")),
            ("Patella", ("patellofemoral_",)),
            ("Elbow", ("elbow_",)),
            ("Forearm", ("radioulnar_",)),
            ("Hip", ("hip_",)),
            ("Shoulder", ("acromial_", "shoulder_")),
            ("Wrist", ("radius_hand_", "wrist_")),
            ("Ankle", ("ankle_",)),
            ("BigToe", ("mtp_",)),
            ("Heel", ("subtalar_",)),
        ):
            for prefix in names:
                if joints.contains(prefix + side):
                    frames[side.upper() + kind] = joints.get(prefix + side).getChildFrame()
                    break
    for key, joint_name in (
        ("Neck", "head_torso"), ("Hip", "ground_pelvis"), ("Lumbar", "L5_S1_IVDjnt"),
        ("L4_L5", "L4_L5_IVDjnt"), ("L3_L4", "L3_L4_IVDjnt"), ("L2_L3", "L2_L3_IVD_jnt"),
        ("L1_L2", "L1_L2_IVD_jnt"), ("L1_T12", "L1_T12_IVD_jnt"),
    ):
        if joints.contains(joint_name):
            frames[key] = joints.get(joint_name).getChildFrame()
    if "Lumbar" not in frames and joints.contains("back"):
        frames["Lumbar"] = joints.get("back").getChildFrame()
    return frames


def _condyle_width(points, hip, knee):
    """AP and ML ranges near the two femoral condyles, or no local estimate."""
    axis = hip - knee
    length2 = axis @ axis
    if not length2 > 1.e-6:
        return None
    band = points[((points - knee) @ axis) < .08 * length2]
    band = np.unique(band, axis=0)
    # Sparse or one-sided surfaces are unsuitable for local scaling.
    if len(band) < 40:
        return None
    axial = (band - knee)[:, [0, 2]]
    threshold = .02 * np.sqrt(length2)
    if np.min(np.sum(axial < -threshold, axis=0)) < 5 or np.min(np.sum(axial > threshold, axis=0)) < 5:
        return None
    return np.ptp(axial, axis=0)


def _rig(model, state, selected, count, folders, root, osim, *, frames, rest, parts=None):
    """Map atlas landmarks to the scaled model in a separate arms-down reference state."""
    landmarks = {}
    if rest is None:
        rest = osim.State(state)
        for coord, _ in selected:
            if coord.getName().startswith(("arm_", "elbow_flex_", "pro_sup_", "wrist_")):
                coord.setValue(rest, 0., False)
    else:
        centres = {k: f.getPositionInGround(rest).to_numpy() for k, f in frames.items()}
        landmarks.update(
            bone_joint_names=np.asarray(list(centres)), bone_joint_centers=np.asarray(list(centres.values())),
            rig_condyles=np.zeros((2, 2)),
        )
    model.realizePosition(rest)
    bodies = {b.getName(): b for b in model.getBodySet()}

    def transform(body, pose):
        tf = body.getTransformInGround(pose)
        r, p = tf.R(), tf.p()
        return [[r.get(i, 0), r.get(i, 1), r.get(i, 2), p.get(i)] for i in range(3)]

    # Mesh bounds use the actual PhysicalOffsetFrame and Mesh.scale_factors.
    boxes = {k: [] for k in bodies}
    chest = []
    if parts is None:
        parts = _frames(model, root, folders, osim)
    for frame, triangles, _ in parts:
        body = frame.getAbsolutePathString().split("/")[2]
        mat = np.asarray(transform(frame, rest))
        xyz = triangles.reshape(-1, 3) @ mat[:, :3].T + mat[:, 3]
        if len(xyz) and body in boxes:
            boxes[body].extend([xyz.min(axis=0), xyz.max(axis=0)])
            if body == "torso":
                chest.append(xyz)
            elif landmarks and body in {"femur_r", "femur_l"}:
                side = body[-1].upper()
                if side + "Hip" in centres and side + "Knee" in centres:
                    width = _condyle_width(xyz, centres[side + "Hip"], centres[side + "Knee"])
                    if width is not None:
                        landmarks["rig_condyles"]["RL".index(side)] = width
    ribs = np.empty((0, 3))
    if chest:
        # Only the rib cage is homologous to the atlas thorax. Including the
        # cervical spine would shift every rib and shoulder attachment down.
        cage = max(chest, key=lambda x: np.ptp(x[:, 2]))
        boxes["torso"] = [cage.min(axis=0), cage.max(axis=0)]
        triangles = cage.reshape(-1, 3, 3)
        shoulder = _chest_parts(triangles)
        if shoulder is not None:
            ribs = np.unique(triangles[~shoulder].reshape(-1, 3), axis=0)
    names = [k for k in bodies if boxes[k]]
    base = np.asarray([transform(bodies[k], rest) for k in names])
    bounds = np.asarray([[np.min(boxes[k], axis=0), np.max(boxes[k], axis=0)] for k in names])
    moves = np.empty((count, len(names), 3, 4), np.float32)

    def capture(i):
        poses = np.asarray([transform(bodies[k], state) for k in names])
        rot = poses[:, :, :3] @ base[:, :, :3].transpose(0, 2, 1)
        moves[i, :, :, :3] = rot
        moves[i, :, :, 3:] = poses[:, :, 3:] - rot @ base[:, :, 3:]

    return capture, dict(rig_names=np.asarray(names), rig_bounds=bounds, rig_moves=moves, rig_neutral=base,
                         rig_chest=np.unique(cage, axis=0) if chest else np.empty((0, 3)), rig_ribs=ribs, **landmarks)


def export_model(model_path: Path, mot_path: Path, target: Path, *, anatomy_only=False):
    import opensim as osim

    osim.Logger.setLevelString("error")
    template = Path(importlib.util.find_spec("Pose2Sim").origin).parent / "OpenSim_Setup" / "Geometry"
    folders = [model_path.parent / "Geometry", model_path.parent, template]
    for folder in folders:
        if folder.is_dir():
            osim.ModelVisualizer.addDirToGeometrySearchPaths(str(folder))
    model = osim.Model(str(model_path))
    state = model.initSystem()
    data = read_mot(mot_path)
    coords = model.getCoordinateSet()
    fields = {c: i for i, c in enumerate(data.frame.columns)}
    selected = [
        (coords.get(i), fields[coords.get(i).getName()])
        for i in range(coords.getSize())
        if coords.get(i).getName() in fields
    ]
    if not selected or data.frame.empty:
        raise ValueError("运动文件与模型没有匹配的坐标。")
    times = data.frame["time"].to_numpy(float)
    values = data.frame.to_numpy(dtype=float, copy=True)
    if not np.isfinite(values).all() or (np.diff(times) <= 0).any():
        raise ValueError("运动坐标缺失或时间戳未递增。")
    for coord, i in selected:
        if data.in_degrees and coord.getMotionType() == osim.Coordinate.Rotational:
            values[:, i] = np.deg2rad(values[:, i])

    def poses_at_samples():
        for k, row in enumerate(values):
            state.setTime(float(times[k]))
            for coord, index in selected:
                coord.setValue(state, float(row[index]), False)
            model.realizePosition(state)
            yield k

    from .lab_anatomy import neutral_state
    frames = _joint_frames(model)
    rest = neutral_state(model, state, osim)
    if anatomy_only:
        from .lab_anatomy import AnatomyRecorder
        recorder = AnatomyRecorder(model, len(times), mot_path=mot_path, coordinates=fields)
        capture, rig = _rig(model, state, selected, len(times), folders, ET.parse(model_path), osim,
                            frames=frames, rest=rest)
        for k in poses_at_samples():
            recorder.capture(state, k)
            capture(k)
        from .lab_extensions import append_elbows
        arrays = recorder.arrays()
        append_elbows(arrays, model_path, folders, fields, values)
        np.savez(target, times=times, **arrays, **rig)
        return

    mesh_frames, geometry, normals, group = [], [], [], []
    components = []
    root = ET.parse(model_path)
    indices = {}
    for frame, triangles, directions, path in _frames(model, root, folders, osim, include_mesh=True):
        name = frame.getAbsolutePathString()
        if name not in indices:
            indices[name] = len(mesh_frames)
            mesh_frames.append(frame)
        geometry.append(triangles)
        normals.append(directions)
        components.append((frame, path, len(group), len(group) + len(triangles)))
        group.extend([indices[name]] * len(triangles))
    if not geometry:
        raise ValueError("此模型没有受支持的骨骼几何。")
    poses = np.empty((len(times), len(mesh_frames), 3, 4), dtype=np.float32)
    markers = {name: np.empty((len(times), 3), dtype=np.float32) for name in frames}
    atlas = {}
    if rest is not None:
        # Retain native measurements and mesh ownership. The renderer can
        # then replace exactly one anatomical surface without duplicating it.
        parts = ((part[0], xyz, n) for part, xyz, n in zip(components, geometry, normals))
        capture_bones, atlas = _rig(model, state, selected, len(times), folders, root, osim,
                                    frames=frames, rest=rest, parts=parts)
        atlas.update(
            bone_mesh_names=np.asarray([path.name for _, path, _, _ in components]),
            bone_mesh_bodies=np.asarray([f.getAbsolutePathString().split("/")[2] for f, _, _, _ in components]),
            bone_mesh_bounds=np.asarray([(a, b) for _, _, a, b in components], dtype=np.int32),
        )
    for k in poses_at_samples():
        if atlas:
            capture_bones(k)
        for name, frame in frames.items():
            pos = frame.getPositionInGround(state)
            markers[name][k] = [pos.get(d) for d in range(3)]
        for j, frame in enumerate(mesh_frames):
            tf = frame.getTransformInGround(state)
            rot, pos = tf.R(), tf.p()
            for i in range(3):
                poses[k, j, i] = rot.get(i, 0), rot.get(i, 1), rot.get(i, 2), pos.get(i)
    if not np.isfinite(poses).all():
        raise ValueError("模型计算得到无效位置。")
    np.savez(
        target,
        vertices=np.concatenate(geometry),
        normals=np.concatenate(normals),
        group=np.array(group, np.int32),
        poses=poses,
        times=times,
        rotational=np.asarray(
            [c.getName() for c, _ in selected if c.getMotionType() == osim.Coordinate.Rotational], dtype=str
        ),
        constrained=np.asarray([c.getName() for c, _ in selected if c.isConstrained(state)], dtype=str),
        **atlas,
        **markers,
    )


def world_vertices(record: dict, i: int) -> np.ndarray:
    t = record["poses"][i][record["group"]]
    return np.einsum("nkj,nij->nki", record["vertices"], t[:, :, :3]) + t[:, None, :, 3]


def world_normals(record: dict, i: int, vertices: np.ndarray) -> np.ndarray:
    """Rotate each run of triangles as a block. Translations never act on normals."""
    source = record.get("normals")
    if source is None or source.shape != vertices.shape:
        return _face_normals(vertices)
    result = np.empty_like(source, order="C")
    groups = record["group"]
    starts = np.flatnonzero(np.diff(groups)) + 1
    for start, end in zip(np.r_[0, starts], np.r_[starts, len(groups)]):
        rotation = record["poses"][i, groups[start], :, :3]
        np.matmul(source[start:end].reshape(-1, 3), rotation.T, out=result[start:end].reshape(-1, 3))
    return result


if __name__ == "__main__":
    export_model(*map(Path, sys.argv[1:4]), anatomy_only=sys.argv[4:] == ["--anatomy"])
