"""Read installed Pose2Sim bones and their neutral attachments for the live display."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .lab_osim import _mesh
from .realtime_rig import basis


# Zero-coordinate attachments verified against OpenSim 4.5.2. Reject unknown template conventions.
_SIMPLE = "c5ee939991d83c50f3485d454e5d8808fd0bba8e2241105ca2a2c8116e7498fc"
IVORY = (.945, .902, .810)


def _attachments():
    # Each origin is relative to its own moving segment. Small joints are grouped with their parent.
    result = {"pelvis": ("pelvis", (.0707, .0661, 0)), "sacrum": ("pelvis", (.0807, .0491, 0)),
              "torso": ("chest", (0, .0226, 0)), "head": ("head", (0, -.03, 0))}
    for s, sign in (("R", 1), ("L", -1)):
        for name, target, (x, y, z) in (
            ("femur", "thigh", (0, 0, 0)), ("tibia", "shin", (.00809, .010535, .001485)),
            ("talus", "foot", (0,0,0)), ("calcn", "foot", (-.04877, -.04195, .00792)),
            ("toes", "foot", (.13003, -.04395, .009)), ("humerus", "arm", (0, 0, 0)),
            ("ulna", "forearm", (0, 0, 0)), ("radius", "forearm", (-.006727, -.013007, .026083)),
            ("hand", "hand", (0, 0, 0)),
        ):
            result[name+"_"+s.lower()] = (s+target, (x, y, z*sign))
    return result


def _bind_frame(name):
    """Rotate each neutral joint-to-joint axis into the display rig's -Y axis, preserving roll."""
    sign = 1 if name[0] == "R" else -1
    direction = {
        "thigh": (-.00809, -.40796, -.00275),
        "shin": (.00809, -.419465, .001485),
        "arm": (.013144, -.286273, -.009595),
        "forearm": (-.015524, -.248848, .039693),
    }.get(name[1:])
    if direction:
        return basis(-np.array(direction)*[1,1,sign], np.array([0.,0.,1.]))
    return np.eye(3)


def _parts(groups):
    for (name, color), pairs in groups.items():
        vertices, normals = [np.ascontiguousarray(np.concatenate(seq).reshape(-1,3), dtype=np.float32)
                             for seq in zip(*pairs)]
        if len(vertices) != len(normals) or not np.isfinite(vertices).all() or not np.isfinite(normals).all():
            raise ValueError("模型网格包含无效顶点。")
        vertices.setflags(write=False)
        normals.setflags(write=False)
        yield name, color, vertices, normals


@lru_cache(maxsize=1)
def _template():
    package = importlib.util.find_spec("Pose2Sim")
    if not package or not package.origin:
        raise FileNotFoundError("找不到已安装的骨骼模型。")
    root = Path(package.origin).parent/"OpenSim_Setup"
    source = (root/"Model_Pose2Sim_simple.osim").read_bytes()
    if sha256(source).hexdigest() != _SIMPLE:
        raise ValueError("骨骼模板版本不匹配。")
    return root, ET.fromstring(source)


@lru_cache(maxsize=1)
def _walker():
    """Sample translations in the parent femur frame for each standard Walker knee."""
    from scipy.spatial.transform import Rotation

    _, template = _template()
    result = {}
    for side in ("R", "L"):
        knee = template.find(f".//CustomJoint[@name='walker_knee_{side.lower()}']")
        frame = knee.find("frames/PhysicalOffsetFrame")
        orientation = Rotation.from_euler("XYZ", np.fromstring(frame.findtext("orientation"), sep=" "))
        curves = []
        for axis in knee.findall("SpatialTransform/TransformAxis"):
            if axis.attrib["name"].startswith("translation") and axis.find("SimmSpline") is not None:
                direction = orientation.apply(np.fromstring(axis.findtext("axis"), sep=" "))
                angles = np.fromstring(axis.findtext("SimmSpline/x"), sep=" ")
                values = np.fromstring(axis.findtext("SimmSpline/y"), sep=" ")
                curves.append(values[:, None] * direction)
        result[side] = angles, np.sum(curves, axis=0) @ _bind_frame(side + "thigh")
    return result


def bone_matrices(pose):
    """Approximate knee carriage only for the rendered bones. Never modify the fitted pose."""
    matrices = dict(pose.matrices)
    for side, (angles, offsets) in _walker().items():
        if side + "shin" not in matrices:
            continue
        thigh, shin = (matrices[side + k][:, :3] for k in ("thigh", "shin"))
        u, v = thigh[:, 1], shin[:, 1]
        bend = np.arccos(np.clip((u @ v) / (np.linalg.norm(u)*np.linalg.norm(v)), -1., 1.))
        # Clamp at both limits. Extrapolating the template past its last knot would
        # imply specific translations that these observations cannot resolve.
        shift = thigh @ [np.interp(bend, angles, d) for d in offsets.T]
        for key in (side + "shin", side + "foot"):
            if key in matrices:
                matrices[key] = matrices[key].copy()
                matrices[key][:, 3] += shift
    return matrices


@lru_cache(maxsize=1)
def bones():
    root, template = _template()
    _walker()
    attachments = _attachments()
    groups = defaultdict(list)
    for body in template.findall(".//Body"):
        name, shift = attachments[body.attrib["name"]]
        binding = _bind_frame(name)
        for part in body.findall("attached_geometry/Mesh"):
            filename = Path(part.findtext("mesh_file")).name
            scale = np.fromstring(part.findtext("scale_factors"), sep=" ")
            vertex, normal = _mesh(root/"Geometry"/filename, scale)
            groups[name,IVORY].append(((vertex+shift) @ binding, normal @ binding))
    return tuple(_parts(groups))
