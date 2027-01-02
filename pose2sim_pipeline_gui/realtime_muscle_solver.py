"""Display-only OpenSim and atlas worker. Owns no trial files and never publishes measurements."""
from __future__ import annotations

from hashlib import sha256
import importlib.util
import math
from pathlib import Path
import threading
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from . import lab_anatomy, lab_atlas, lab_bone_atlas, lab_material, lab_osim
from . import lab_route_guides, lab_shoulder, lab_upper_routes
from .realtime_surfaces import _bind_frame

_FLEX = "53f84b9552b1c5eceee3768fa820b75bd675daeea473f918cffeb5c6337f0c13"


class Coordinates:
    """Retarget a complete display pose to this template's anatomical neutral state."""

    def __init__(self, xml):
        self.limits = {}
        self.coupled = {}
        for q in xml.findall(".//Coordinate"):
            self.limits[q.get("name")] = tuple(map(float, q.findtext("range").split()))
        for link in xml.findall(".//CoordinateCouplerConstraint"):
            slope, offset = map(float, link.findtext(".//coefficients").split())
            if offset:
                raise ValueError("不支持的关节联动。")
            self.coupled[link.findtext("dependent_coordinate_name")] = (
                link.findtext("independent_coordinate_names"), slope)
        self.bind = {s+k: _bind_frame(s+k).T for k in ("arm","thigh","forearm","shin") for s in "RL"}

    def fit(self, frame):
        axes = {name: np.asarray(value, float) for name, value in frame["axes"].items()}
        for name, bind in self.bind.items():
            axes[name] = axes[name] @ bind
        values = dict.fromkeys(self.limits, 0.)

        def put(name, value):
            lo, hi = self.limits[name]
            values[name] = min(hi, max(lo, value))

        def angles(parent, child):
            matrix = axes[parent].T @ axes[child] if parent else axes[child]
            return Rotation.from_matrix(matrix).as_euler("ZXY")

        for key, value in zip(("pelvis_tilt", "pelvis_list", "pelvis_rotation"), angles(None, "pelvis")):
            put(key, value)
        hip = np.asarray(frame["root"]) - axes["pelvis"] @ [-.0707,-.0661,0]
        for key, value in zip(("pelvis_tx","pelvis_ty","pelvis_tz"), hip):
            put(key, value)
        for key, value in zip(("Flex_Ext","Lat_Bending","axial_rotation"), angles("pelvis", "chest")):
            joint = "L5_S1_"+key
            ratio = 1 + sum(k for dep,(source,k) in self.coupled.items()
                            if source == joint and not dep.startswith("Abs_"))
            put(joint, value/ratio)
        for key, value in zip(("neck_flexion","neck_bending","neck_rotation"), angles("chest","head")):
            put(key, value)

        for side, sign in (("R",1), ("L",-1)):
            suffix = "_"+side.lower()
            direction = (1, sign, sign)
            for key, val in zip(("hip_flexion","hip_adduction","hip_rotation"),
                                angles("pelvis",side+"thigh")*direction):
                put(key+suffix, val)
            # Acromial coordinates are not clamped by the model. Clipping an
            # equivalent Euler branch here can reverse an elevated humerus.
            for key, val in zip(("arm_flex","arm_add","arm_rot"), angles("chest",side+"arm")*direction):
                values[key+suffix] = val
            for joint, a, b in (("knee_angle","thigh","shin"), ("elbow_flex","arm","forearm")):
                cosine = axes[side+a][:,1] @ axes[side+b][:,1]
                put(joint+suffix, math.acos(np.clip(cosine,-1.,1.)))
            tilt = Rotation.from_matrix(axes[side+"shin"].T @ axes[side+"foot"]).as_rotvec()
            put("ankle_angle"+suffix, tilt @ [-.105*sign,-.174*sign,.979])

        for name, (source, ratio) in self.coupled.items():
            values[name] = values[source]*ratio
        return values


def _neutral(model, state, xml, geometry, osim):
    """Bind template meshes in ground coordinates. One rigid group per anatomical body."""
    frames = lab_osim._joint_frames(model)
    source = list(lab_osim._frames(model, xml, [geometry], osim, include_mesh=True))
    capture, rig = lab_osim._rig(model, state, [], 1, [geometry], xml, osim, frames=frames, rest=state,
                                 parts=(part[:3] for part in source))
    capture(0)
    names = list(rig["rig_names"])
    groups, vertices, normals, parts, owners, bounds = [], [], [], [], [], []
    for frame, xyz, n, path in source:
        name = frame.getAbsolutePathString().split("/")[2]
        tf = frame.getTransformInGround(state)
        rotation = np.array([[tf.R().get(i,j) for j in range(3)] for i in range(3)])
        vertices.append(xyz @ rotation.T + tf.p().to_numpy())
        normals.append(n @ rotation.T)
        bounds.append((len(groups), len(groups)+len(xyz)))
        groups.extend([names.index(name)]*len(xyz))
        parts.append(path.name)
        owners.append(name)
    rig.update(vertices=np.concatenate(vertices).astype("f4"), normals=np.concatenate(normals).astype("f4"),
               group=np.array(groups, "i4"), poses=rig["rig_moves"], times=np.zeros(1),
               bone_mesh_names=np.array(parts), bone_mesh_bodies=np.array(owners),
               bone_mesh_bounds=np.asarray(bounds, "i4"))
    return capture, rig


class Solver:
    """Reuse neutral binding and the complete tissue projection, but no pose from a prior frame."""

    def __init__(self):
        import opensim as osim

        osim.Logger.setLevelString("error")
        home = Path(importlib.util.find_spec("Pose2Sim").origin).parent / "OpenSim_Setup"
        file = home / "Model_Pose2Sim_muscles_flex.osim"
        src = file.read_bytes()
        if sha256(src).hexdigest() != _FLEX:
            raise ValueError("肌肉模板不匹配。")
        xml = ET.fromstring(src)
        self.coordinates = Coordinates(xml)
        osim.ModelVisualizer.addDirToGeometrySearchPaths(str(home / "Geometry"))
        self.model = osim.Model(str(file))
        self.state = lab_anatomy.neutral_state(self.model, self.model.initSystem(), osim)
        if self.state is None:
            raise ValueError("无法确定模型中立位。")
        self.joints = [(c.getName(), c) for c in self.model.getCoordinateSet() if not c.getLocked(self.state)]
        self.capture, self.rig = _neutral(self.model, self.state, xml, home / "Geometry", osim)
        self.recorder = lab_anatomy.AnatomyRecorder(self.model, 1, coordinates=self.coordinates.limits)
        self.recorder.capture(self.state, 0)
        self.rig.update(self.recorder.arrays())
        self.names = list(self.rig["rig_names"])
        self.stop = threading.Event()
        self.skin = lab_atlas.register(self.rig, self.stop, rig=self.rig)
        self.atlas = lab_bone_atlas.register(self.rig)
        if self.skin is None or self.atlas is None or self.skin.controls is None:
            raise ValueError("图谱不能配准到骨骼。")
        self.owners = self.names + list(dict.fromkeys(owner for owner, _ in self.atlas.mappings.values()))
        self.bindings = {p.start: key for p,key,_ in self.skin.girdle.bindings}
        self.guides = self.skin.controls.projector.guides
        self.material = lab_material.material_coordinates(self.skin)
        self.clearance = {}

    def geometry(self):
        geo, skin = self.atlas.geometry, self.skin
        group = geo["group"]
        bounds = np.r_[0, np.flatnonzero(np.diff(group))+1, len(group)]
        return dict(vertices=geo["vertices"], normals=geo["normals"], material=self.material,
                    runs=np.array([(group[a], a*3, (b-a)*3) for a,b in zip(bounds, bounds[1:])], "i4"),
                    bellies=skin.faces[~skin.tendon], tendons=skin.faces[skin.tendon])

    def _update_paths(self):
        # A failed OpenSim geometry query must not leave its previous endpoints.
        for key, _, _, lengths, paths in self.recorder._tracks:
            lengths[0], paths[0] = np.nan, None
            self.recorder._disagreement[key] = 0.
        self.recorder.capture(self.state, 0)
        arrays = self.recorder.arrays()
        self.rig.update(arrays)
        guides = self.guides
        if guides is not None:
            keys = {key:i for i,key in enumerate(arrays["anatomy_keys"])}
            ids = [keys[k] for k in guides.keys]
            bounds = arrays["anatomy_bounds"][:,0]
            samples = lab_route_guides.resample(arrays["anatomy_points"], bounds)
            if samples is None:
                raise ValueError("肌肉路径缺测。")
            guides.path[0] = samples[ids].reshape(-1,3)

    def solve(self, frame):
        values = self.coordinates.fit(frame)
        for name, joint in self.joints:
            joint.setValue(self.state, float(values[name]), False)
        self.model.realizePosition(self.state)
        self.capture(0)
        self._update_paths()
        skin = self.skin
        moves = self.rig["rig_moves"]
        skin.transforms[:] = lab_atlas._quaternions(moves, self.names)
        moving, quality = lab_shoulder.shoulder_motion(self.rig, clearance_cache=self.clearance)
        if not all(v["usable"] for v in quality.values()):
            raise ValueError("肩带方向不可靠。")
        for key, delta in skin.girdle.deltas.items():
            delta[:] = moving[key] - moves[:,self.names.index("torso")]
        for part, _, _, data in skin.girdle.turns:
            key = self.bindings[part.start]
            arm = moves[:,self.names.index("humerus_"+key[-1])]
            for dest, src in zip(data, skin.girdle._turn(arm, moving[key])):
                dest[:] = src
        skin.upper = lab_upper_routes.prepare(skin, self.stop, shoulder=(moving, quality))
        points, normals = skin.pose(0)
        if not (np.isfinite(points).all() and np.isfinite(normals).all()):
            raise ValueError("局部形变失败。")
        moving.update({name:moves[:,i] for i,name in enumerate(self.names)})
        poses = np.stack([moving[name][0] for name in self.owners]).astype("f4")
        return dict(poses=poses, points=points, directions=normals)


def main():
    import json
    import os
    import sys
    from .realtime_muscle import send

    # Keep all native library logging out of the binary data stream.
    pipe = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    with pipe:
        solver = Solver()
        send(pipe, solver.geometry())
        for line in sys.stdin.buffer:
            try:
                result = solver.solve(json.loads(line))
            except (ArithmeticError, ValueError, KeyError, RuntimeError, IndexError):
                result = {}
            send(pipe, result)


if __name__ == "__main__":
    main()
