"""Read actual OpenSim generalized coordinates and attached meshes in a worker process."""

from __future__ import annotations

from pathlib import Path
import importlib.util
import sys
import xml.etree.ElementTree as ET

import numpy as np

from .mot import read_mot


def _triangles(path: Path) -> np.ndarray:
    """Pose2Sim geometry is ASCII VTK PolyData. Fan-triangulate any non-triangular cells."""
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
    if not len(ends) or ends[-1] != len(index) or (index < 0).any() or not np.isfinite(points).all():
        raise ValueError(f"几何文件无效 {path.name}")
    if np.all(np.diff(ends, prepend=0) == 3):
        return points[index].reshape(-1, 3, 3)
    faces = [
        (index[i], index[k], index[k + 1])
        for i, j in zip(np.r_[0, ends[:-1]], ends)
        for k in range(i + 1, j - 1)
    ]
    return points[np.asarray(faces, dtype=int)]


def _frames(model, root, folders, osim):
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
                yield frame, _triangles(path) * scale.reshape(3)


def export_model(model_path: Path, mot_path: Path, target: Path):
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
    mesh_frames, geometry, group = [], [], []
    indices = {}
    for frame, triangles in _frames(model, ET.parse(model_path), folders, osim):
        name = frame.getAbsolutePathString()
        if name not in indices:
            indices[name] = len(mesh_frames)
            mesh_frames.append(frame)
        geometry.append(triangles)
        group.extend([indices[name]] * len(triangles))
    if not geometry:
        raise ValueError("此模型没有受支持的骨骼几何。")
    poses = np.empty((len(times), len(mesh_frames), 3, 4), dtype=np.float32)
    joints = model.getJointSet()
    frames = {}
    for side in ("r", "l"):
        for kind, names in (
            ("Knee", ("walker_knee_", "knee_")),
            ("Elbow", ("elbow_",)),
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
    for key, joint_name in (("Neck", "head_torso"), ("Lumbar", "L5_S1_IVDjnt"), ("Hip", "ground_pelvis")):
        if joints.contains(joint_name):
            frames[key] = joints.get(joint_name).getChildFrame()
    markers = {name: np.empty((len(times), 3), dtype=np.float32) for name in frames}
    for k, row in enumerate(values):
        state.setTime(float(times[k]))
        for coord, index in selected:
            coord.setValue(state, float(row[index]), False)
        model.realizePosition(state)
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
    # The radioulnar joint origin may overlap the elbow. Use the middle
    # of the forearm as a click target, never as an anatomical measurement.
    for side in ("R", "L"):
        if (
            joints.contains("radioulnar_" + side.lower())
            and side + "Elbow" in markers
            and side + "Wrist" in markers
        ):
            markers[side + "Forearm"] = (markers[side + "Elbow"] + markers[side + "Wrist"]) * 0.5
    np.savez(
        target,
        vertices=np.concatenate(geometry),
        group=np.array(group, np.int32),
        poses=poses,
        times=times,
        rotational=np.asarray(
            [c.getName() for c, _ in selected if c.getMotionType() == osim.Coordinate.Rotational], dtype=str
        ),
        constrained=np.asarray([c.getName() for c, _ in selected if c.isConstrained(state)], dtype=str),
        **markers,
    )


def world_vertices(record: dict, i: int) -> np.ndarray:
    t = record["poses"][i][record["group"]]
    return np.einsum("nkj,nij->nki", record["vertices"], t[:, :, :3]) + t[:, None, :, 3]


if __name__ == "__main__":
    export_model(*map(Path, sys.argv[1:]))
