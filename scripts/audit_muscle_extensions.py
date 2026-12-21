"""Run offline auxiliary path experiments against copies of MotionLab trials.

Run as python -B -m scripts.audit_muscle_extensions from the repository root.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pose2sim_pipeline_gui.lab_anatomy import neutral_state
from pose2sim_pipeline_gui.lab_extensions import (
    ARM26_HASH, TLSM_HASH, Candidate, ElbowRegistration, load_auxiliary, verify,
    register_elbow, register_transversus, world_path,
)
from pose2sim_pipeline_gui.lab_osim import _mesh
from pose2sim_pipeline_gui.mot import read_mot


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm26_reference(arm26, data):
    """Reproduce the shoulder experiment and partition the 15° BRA discrepancy."""
    import opensim as osim

    verify(arm26, ARM26_HASH)
    model = osim.Model(str(arm26))
    state = model.initSystem()
    q = model.getCoordinateSet().get("r_elbow_flex")
    shoulder = model.getCoordinateSet().get("r_shoulder_elev")
    names = ("BRA", "TRIlat", "TRImed", "TRIlong", "BIClong", "BICshort")
    units = [model.getMuscles().get(name) for name in names]
    samples = data.frame["elbow_flex_r"].to_numpy(float)
    angles = np.deg2rad(samples) if data.in_degrees else samples

    def solve(angle):
        q.setValue(state, float(angle), False)
        model.realizePosition(state)
        return [1000 * unit.getLength(state) for unit in units]

    def trial(elev, order):
        shoulder.setValue(state, float(np.deg2rad(elev)), False)
        lengths = np.array([solve(a) for a in order])
        if not np.isfinite(lengths).all() or (lengths <= 0).any():
            raise ValueError("Arm26 参考长度无效")
        return lengths

    high = trial(60, angles)
    low = trial(0, angles)
    reverse = trial(0, angles[::-1])[::-1]
    report = {
        "elbow_deg": np.rad2deg([min(angles), max(angles)]),
        "outside_arm26_range": int(((angles < q.getRangeMin()) | (angles > q.getRangeMax())).sum()),
        "BRA_mm": [min(low[:, 0]), max(low[:, 0])],
        "reverse_delta_mm": np.max(np.abs(reverse - low)),
        "shoulder_sensitivity_mm": dict(zip(names, np.max(np.abs(low - high), axis=0))),
    }
    humerus = model.getBodySet().get("r_humerus")
    wrap = osim.WrapCylinder.safeDownCast(humerus.getWrapObject("TRI"))

    def points(a):
        length = solve(a)[0]
        path = units[0].getGeometryPath().getCurrentPath(state)
        coords = np.array([path.get(i).getLocationInGround(state).to_numpy() for i in range(path.getSize())])
        return length, coords

    report["BRA_moment"] = []
    for deg in (15, 45, 75, 90):
        rad = np.deg2rad(deg)
        length, pts = points(rad)
        moment = 1000 * units[0].computeMomentArm(state, q)
        series = {}
        for step in (0.1, 0.01, 0.001):
            h = np.deg2rad(step)
            lo, minus = points(rad - h)
            hi, plus = points(rad + h)
            series[str(step)] = (lo - hi) / (2 * h)
        entry = {"deg": deg, "api_mm": moment, "centered_mm": series, "points": len(pts)}
        report["BRA_moment"].append(entry)
        if deg == 15:
            if pts.shape != (4, 3) or minus.shape != pts.shape or plus.shape != pts.shape:
                raise ValueError("15° 包绕拓扑发生变化")
            # Local +z of the cylinder in ground coordinates at shoulder elevation 0°.
            center = humerus.findStationLocationInGround(state, wrap.get_translation()).to_numpy()
            axis = Rotation.from_euler("XYZ", wrap.get_xyz_body_rotation().to_numpy()).as_matrix()[:, 2]
            axis = humerus.expressVectorInGround(state, osim.Vec3(*axis)).to_numpy()
            entry.update(sliding_terms(pts, (plus - minus) / (2 * h), center, axis, wrap.get_radius()))
            entry["length_residual_mm"] = length - entry["reconstructed_mm"]
            entry["closure_mm"] = moment - series["0.001"] - sum(entry["contact_mm"])
    return report


def sliding_terms(positions, velocities, center, axis, radius):
    """Chain rule for straight / cylindrical helix / straight segments, m and rad."""
    a, b, c, d = positions
    u, v = b - center, c - center
    delta = np.arctan2(np.cross(u, v) @ axis, u @ v - (u @ axis) * (v @ axis))
    rise = (c - b) @ axis
    arc = np.hypot(delta * radius, rise)
    if arc < 1e-12:
        raise ValueError("没有可求导的螺旋弧段")
    first = (b - a) / np.linalg.norm(b - a)
    last = (d - c) / np.linalg.norm(d - c)
    t_in = (np.cross(axis, u) * delta + axis * rise) / arc
    t_out = (np.cross(axis, v) * delta + axis * rise) / arc
    return {
        "reconstructed_mm": 1000 * (np.linalg.norm(b - a) + arc + np.linalg.norm(d - c)),
        "endpoint_mm": -1000 * last @ velocities[3],
        "contact_mm": [1000 * (first - t_in) @ velocities[1], 1000 * (t_out - last) @ velocities[2]],
        "tangent_deg": np.rad2deg(np.arccos(np.clip([first @ t_in, last @ t_out], -1, 1))),
    }


def replay(model, state, data):
    import opensim as osim

    coords = model.getCoordinateSet()
    items = [coords.get(i) for i in range(coords.getSize())]
    frame = data.frame[["time", *(x.getName() for x in items)]].to_numpy(dtype=float, copy=True)
    if len(frame) == 0 or not np.isfinite(frame).all() or (np.diff(frame[:, 0]) <= 0).any():
        raise ValueError("无效运动数据")
    for i, coord in enumerate(items, 1):
        if data.in_degrees and coord.getMotionType() == osim.Coordinate.Rotational:
            frame[:, i] = np.deg2rad(frame[:, i])
    for row in frame:
        state.setTime(float(row[0]))
        for coord, value in zip(items, row[1:]):
            coord.setValue(state, float(value), False)
        model.realizePosition(state)
        yield state


def actuators(model, paths):
    import opensim as osim

    result = [osim.PathActuator.safeDownCast(model.getForceSet().get(p.name)) for p in paths]
    if any(a.get_appliesForce() for a in result):
        raise ValueError("辅助路径不能参与动力学计算")
    return result


def crossings(points, triangles):
    """Distances (m) along a polyline of transverse triangle intersections.

    Mesh contact alone is not proof of penetration. Keep the distance along
    the path to the closer attachment so reviewers can inspect deep crossings.
    """
    direction = np.diff(points, axis=0)
    lengths = np.linalg.norm(direction, axis=1)
    cumulative = np.r_[0, lengths.cumsum()]
    a, b, c = triangles.transpose(1, 0, 2)
    e1, e2 = b - a, c - a
    normal = np.cross(e1, e2)
    denominator = direction @ normal.T
    i, j = np.nonzero(np.abs(denominator) > 1e-15)
    t = ((a[j] - points[i]) * normal[j]).sum(axis=1) / denominator[i, j]
    k = (t >= 0) & (t <= 1)
    i, j, t = i[k], j[k], t[k]
    hits = points[i] + t[:, None] * direction[i]
    inside = np.ones(len(t), dtype=bool)
    for v, w in ((a, b), (b, c), (c, a)):
        inside &= (np.cross(w[j] - v[j], hits - v[j]) * normal[j]).sum(axis=1) >= 0
    distance = cumulative[i] + t * lengths[i]
    return np.minimum(distance, cumulative[-1] - distance)[inside]


def sensitivities(path: Candidate, reg: ElbowRegistration | None):
    """Single factors and paired offsets. None estimates an individual's error."""
    wraps = path.wrap
    for sign, suffix in ((1, "plus"), (-1, "minus")):
        scale = 1 + sign * 0.05
        shift = np.array([0.002 * sign, 0.0, 0.0])
        changes = {"radius": replace(path, wrap=replace(wraps, radius=wraps.radius * scale))}
        points = path.points.copy()
        points[-1] += shift
        changes["insertion"] = replace(path, points=points)
        points = path.points.copy()
        points[-1] *= scale
        changes["distal_scale"] = replace(path, points=points)
        if reg is not None:
            points = path.points.copy()
            points[:-1] += shift
            changes["center"] = replace(path, points=points, wrap=replace(wraps, center=wraps.center + shift))
            # Rotate the registration around local y relative to the fixed hinge.
            rotation = Rotation.from_euler("Y", 2 * sign, degrees=True).as_matrix()
            points = path.points.copy()
            points[:-1] = (points[:-1] - reg.center) @ rotation.T + reg.center
            points[-1] = rotation @ points[-1]
            surface = replace(wraps, center=rotation @ (wraps.center - reg.center) + reg.center,
                              rotation=rotation @ wraps.rotation)
            changes["axis"] = replace(path, points=points, wrap=surface)
        else:
            changes["center"] = replace(path, wrap=replace(wraps, center=wraps.center + shift))
        for label, alternative in changes.items():
            yield replace(alternative, name=path.name + "_" + label + "_" + suffix)
            if reg is not None and label in ("center", "insertion"):
                wrap = replace(alternative.wrap, radius=wraps.radius * 1.05)
                yield replace(alternative, name=f"{path.name}_radius_plus_{label}_{suffix}", wrap=wrap)
    if reg is not None:
        points = path.points.copy()
        corrected = Rotation.from_rotvec(reg.axis * np.deg2rad(-reg.zero_offset_deg))
        points[-1] = corrected.apply(points[-1])
        yield replace(path, name=path.name + "_shared_zero", points=points)
        if "_BRA_" in path.name:
            yield replace(path, name=path.name + "_free", wrap=replace(wraps, quadrant="all"))


def sweep(model_path, registrations, geo):
    """Compare both elbows through the common range with OpenSim native paths."""
    paths = registrations[0].paths + registrations[1].paths
    variants = tuple(v for reg in registrations for p in reg.paths for v in sensitivities(p, reg))
    model = load_auxiliary(model_path, paths + variants)
    state = model.initSystem()
    acts = actuators(model, paths + variants)
    coords = {s: model.getCoordinateSet().get("elbow_flex_" + s) for s in ("r", "l")}
    sides = [p.name.split("_")[2] for p in paths + variants]
    angles = np.arange(0, 130.01, 0.5)
    lengths = np.empty((len(angles), len(acts)))
    moments = np.empty_like(lengths)

    def position(deg):
        for q in coords.values():
            q.setValue(state, float(np.deg2rad(deg)), False)
        model.realizePosition(state)
        return [act.getLength(state) * 1000 for act in acts]

    tree = ET.parse(model_path)
    meshes = {}
    for p in paths:
        for name in p.bodies:
            if name in meshes:
                continue
            node = tree.find(f".//Body[@name='{name}']/attached_geometry/Mesh")
            mesh = geo / Path(node.findtext("mesh_file")).name
            scale = np.fromstring(node.findtext("scale_factors"), sep=" ")
            meshes[name] = _mesh(mesh, scale)[0]
    hits = {p.name: {k: [] for k in p.bodies} for p in paths}
    for i, angle in enumerate(angles):
        lengths[i] = position(angle)
        moments[i] = [act.computeMomentArm(state, coords[s]) * 1000 for act, s in zip(acts, sides)]
        if angle % 5 == 0:
            for path, act in zip(paths, acts):
                points = world_path(act, state)
                for name in path.bodies:
                    transform = model.getBodySet().get(name).getTransformInGround(state)
                    rotation = np.array([[transform.R().get(a, b) for b in range(3)] for a in range(3)])
                    local = (points - transform.p().to_numpy()) @ rotation
                    dist = crossings(local, meshes[name])
                    if len(dist):
                        hits[path.name][name].append([angle, 1000 * max(dist)])
    reverse = np.array([position(deg) for deg in angles[::-1]])[::-1]
    if (not np.isfinite(lengths).all() or not np.isfinite(moments).all()
            or (lengths <= 0).any() or not np.isfinite(reverse).all()):
        raise ValueError("肘部扫角产生无效长度或力臂")
    slope = -np.gradient(lengths, np.deg2rad(angles), axis=0)
    # The elbow paths are single-joint, so flexion 0 gives the length of
    # the full neutral pose independently of the shoulder and spine poses.
    relative = 100 * (lengths / lengths[0] - 1)
    records = {}
    for j, path in enumerate(paths):
        sign = 1 if "_BRA_" in path.name else -1
        paired = j + (3 if j < 3 else -3)
        # Same angular window as Murray et al., J Biomech 35 (2002), Table 3.
        window = (angles >= (20 if sign == 1 else 30)) & (angles <= 120)
        peak = np.argmax(sign * moments[window, j])
        records[path.name] = {
            "moment_mm": [min(moments[:, j]), max(moments[:, j])],
            "neutral_mm": lengths[0, j],
            "peak_angle_deg": angles[window][peak],
            "peak_in_reference_window_mm": moments[window, j][peak],
            "unexpected_sign": int((sign * moments[:, j] <= 0).sum()),
            "max_step_mm": max(abs(np.diff(lengths[:, j]))),
            "reverse_delta_mm": max(abs(lengths[:, j] - reverse[:, j])),
            "paired_delta_mm": max(abs(lengths[:, j] - lengths[:, paired])),
            "centered_moment_delta_mm": max(abs(slope[1:-1, j] - moments[1:-1, j])),
            "surface_crossings_deg_mm": hits[path.name],
            "sensitivity": {
                v.name[len(path.name)+1:]: {
                    "max_delta_mm": max(abs(lengths[:, k] - lengths[:, j])),
                    "max_relative_difference_pctpt": max(abs(relative[:, k] - relative[:, j])),
                    "max_step_mm": max(abs(np.diff(lengths[:, k]))),
                    "max_moment_delta_mm": max(abs(moments[:, k] - moments[:, j])),
                    "unexpected_sign_deg": angles[sign * moments[:, k] <= 0],
                }
                for k, v in enumerate(variants, len(paths)) if v.name.startswith(path.name + "_")
            },
        }
    return records


def trunk_variants(path):
    """Also challenge the end-to-cylinder margin with pairs of small offsets."""
    yield from sensitivities(path, None)
    larger = replace(path.wrap, radius=path.wrap.radius * 1.05)
    for sign, suffix in ((1, "plus"), (-1, "minus")):
        for axis in ("x", "y"):
            tilt = Rotation.from_euler(axis, sign * 2, degrees=True).as_matrix()
            wrap = replace(path.wrap, rotation=path.wrap.rotation @ tilt)
            yield replace(path, name=f"{path.name}_tilt_{axis}_{suffix}", wrap=wrap)
        dx = np.array([sign * .002, 0., 0.])
        points = path.points.copy()
        points[-1] += dx
        yield replace(path, name=f"{path.name}_radius_plus_insertion_{suffix}", points=points, wrap=larger)
        wrap = replace(larger, center=larger.center + dx)
        yield replace(path, name=f"{path.name}_radius_plus_center_{suffix}", wrap=wrap)


def trunk_sensitivity(model_path, data, paths):
    import opensim as osim

    variants = tuple(v for p in paths for v in trunk_variants(p))
    model = load_auxiliary(model_path, paths + variants)
    state = model.initSystem()
    rest = neutral_state(model, state, osim)
    if rest is None:
        raise ValueError("无法构造试次中立位")
    acts = actuators(model, paths + variants)
    baseline = np.array([1000 * act.getLength(rest) for act in acts])
    neutral_size = [act.getGeometryPath().getCurrentPath(rest).getSize() for act in acts]
    lengths = np.empty((len(data.frame), len(acts)))
    counts = np.empty_like(lengths, dtype=int)
    clearances = np.empty((len(data.frame), len(paths)))
    bodies = model.getBodySet()
    terminals = [(bodies.get(p.bodies[1]), osim.Vec3(*map(float, p.points[-1])), bodies.get(p.wrap.body))
                 for p in paths]
    for i, s in enumerate(replay(model, state, data)):
        for j, act in enumerate(acts):
            lengths[i, j] = act.getLength(s) * 1000
            counts[i, j] = act.getGeometryPath().getCurrentPath(s).getSize()
        for j, (source, endpoint, frame) in enumerate(terminals):
            wrap = paths[j].wrap
            local = source.findStationLocationInAnotherFrame(s, endpoint, frame).to_numpy()
            relative = wrap.rotation.T @ (local - wrap.center)
            clearances[i, j] = 1000 * (np.linalg.norm(relative[:2]) - wrap.radius)
    if any(not np.isfinite(x).all() or (x <= 0).any() for x in (lengths, baseline)):
        raise ValueError("躯干扰动产生无效长度")
    # Normalise every variant to its OWN neutral pose. Otherwise an offset
    # in neutral geometry is wrongly displayed as a change during movement.
    relative = (lengths / baseline - 1) * 100
    return {
        p.name: {
            v.name[len(p.name)+1:]: {
                "base_neutral_mm": baseline[j],
                "base_min_terminal_radial_clearance_mm": clearances[:, j].min(),
                "neutral_mm": baseline[k],
                "neutral_unwrapped": bool(neutral_size[k] == 2),
                "max_relative_difference_pctpt": max(abs(relative[:, k] - relative[:, j])),
                "max_delta_mm": max(abs(lengths[:, k] - lengths[:, j])),
                "max_step_mm": np.max(abs(np.diff(lengths[:, k])), initial=0.0),
                "net_change_mm": lengths[-1, k] - lengths[0, k],
                "first_attachment_radial_clearance_mm": radial_clearance(v),
                "unwrapped_frames": int((counts[:, k] == 2).sum()),
                "topology_switches": int(np.count_nonzero(np.diff(counts[:, k]))),
            }
            for k, v in enumerate(variants, len(paths)) if v.name.startswith(p.name + "_")
        }
        for j, p in enumerate(paths)
    }


def radial_clearance(path):
    """Signed radial distance of the attachment on the cylinder's own body."""
    local = path.wrap.rotation.T @ (path.points[0] - path.wrap.center)
    return 1000 * (np.linalg.norm(local[:2]) - path.wrap.radius)


def pectoral_screen(model, shoulder):
    """Check the actual thorax landmarks and wrap surfaces before a potential transfer."""
    verify(shoulder, "892bd333a1e1e6a2b77902b54218f12727eefd2306ca82bbda81621c926271fe")
    dst, src = ET.parse(model), ET.parse(shoulder)

    def landmarks(tree, bone):
        return [p.get("name") for p in tree.findall(".//Marker")
                if p.findtext("socket_parent_frame") == "/bodyset/" + bone]

    return {
        "reference_sha256": sha(shoulder),
        "target_torso_markers": landmarks(dst, "torso"),
        "source_thorax_markers": landmarks(src, "thorax"),
        "target_torso_wraps": [w.get("name") for w in dst.findall(".//Body[@name='torso']/WrapObjectSet/objects/*")],
        "paths": {
            p.get("name"): {
                "attachments": [x.findtext("socket_parent_frame") for x in p.findall(".//PathPoint")],
                "wrap": p.findtext(".//wrap_object"),
            }
            for p in src.findall(".//ForceSet/objects/*") if p.get("name", "").startswith("Pectoralis")
        },
    }


def sample_trial(model_path, mot_path, data, paths, output):
    model = load_auxiliary(model_path, paths)
    state = model.initSystem()
    acts = actuators(model, paths)
    tracks = {p.name: [] for p in paths}
    archive = dict(
        times=data.frame["time"].to_numpy(float), names=np.array(list(tracks)),
        model_sha256=sha(model_path), motion_sha256=sha(mot_path),
        arm26_sha256=ARM26_HASH, tlsm_sha256=TLSM_HASH, research_only=True,
    )
    for key in tracks:
        archive[key + "_mm"] = np.empty(len(data.frame))
    for i, state in enumerate(replay(model, state, data)):
        for act, name in zip(acts, tracks):
            archive[name + "_mm"][i] = act.getLength(state) * 1000
            tracks[name].append(world_path(act, state))
    summary = {}
    for name, frames in tracks.items():
        lengths = archive[name + "_mm"]
        if not np.isfinite(lengths).all() or (lengths <= 0).any():
            raise ValueError(f"无效路径长度 {name}")
        points = np.full((len(frames), max(map(len, frames)), 3), np.nan, np.float32)
        for i, row in enumerate(frames):
            points[i, :len(row)] = row
        archive[name] = points
        summary[name] = {
            "mm": [lengths.min(), lengths.max()],
            "largest_step_mm": np.max(np.abs(np.diff(lengths)), initial=0.0),
            "point_count": [min(map(len, frames)), max(map(len, frames))],
        }
    np.savez_compressed(output / (mot_path.stem + ".extensions.npz"), **archive)
    return summary


def run(mot, references, geometry_dir, output):
    model = mot.with_suffix(".osim")
    before = [sha(model), sha(mot)]
    data = read_mot(mot)
    arm26 = references / "arm26.osim"
    tlsm = references / "MaleFullBody.osim"
    elbows = [register_elbow(model, arm26, side, geometry_dir) for side in ("r", "l")]
    arms = elbows[0].paths + elbows[1].paths
    trunk = register_transversus(model, tlsm, "r") + register_transversus(model, tlsm, "l")
    report = {
        "frames": len(data.frame), "input_sha256": before,
        "registration": [asdict(r) for r in elbows],
        "trunk": [asdict(t) for t in trunk],
        "pectoral": pectoral_screen(model, references / "Shoulder.osim"),
        "arm26_reference": arm26_reference(arm26, data),
        "sweep": sweep(model, elbows, geometry_dir),
        "trunk_sensitivity": trunk_sensitivity(model, data, trunk),
        "samples": sample_trial(model, mot, data, arms + trunk, output),
    }
    if [sha(model), sha(mot)] != before:
        raise RuntimeError("试次输入在验证期间发生变化")
    return report


def main():
    import opensim as osim

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", nargs="+", type=Path, help="同名模型所在目录中的 .mot 副本")
    parser.add_argument("--references", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--geometry", type=Path)
    args = parser.parse_args()
    geo = args.geometry or Path(importlib.util.find_spec("Pose2Sim").origin).parent / "OpenSim_Setup" / "Geometry"
    geo, ref, output = geo.resolve(), args.references.resolve(), args.output.resolve()
    trials = [p.resolve(strict=True) for p in args.trials]
    if len({p.stem for p in trials}) != len(trials) or any(p.suffix != ".mot" for p in trials):
        parser.error("请提供文件名互不相同的 .mot")
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(output)
    osim.Logger.setLevelString("error")
    osim.ModelVisualizer.addDirToGeometrySearchPaths(str(geo))
    for mot in trials:
        record = run(mot, ref, geo, output)
        record["opensim"] = osim.GetVersion()
        text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False, default=lambda a: a.tolist())
        (output / (mot.stem + ".audit.json")).write_text(text, encoding="utf-8")
        print(mot.stem, record["frames"], "frames", flush=True)


if __name__ == "__main__":
    main()
