r"""Check all display frames against one paired OpenSim motion and model.

    python -B scripts/verify_muscle_motion.py tracks.npz trial.mot --out checks
    python -B scripts/verify_muscle_motion.py tracks.npz trial.mot --out checks-v2 \
        --bones bones.npz --app build --shoulder both --verify-export

Use a trusted lab_osim --anatomy export and the original .mot with its sibling
.osim. Optional --bones checks shared fields of the bone export. --verify-export
also rebuilds tracks in an isolated process using this Python (requires OpenSim).
--app selects the directory containing pose2sim_pipeline_gui. --out must be new.

Each mode writes one NPZ with frame-by-part arrays plus frame-by-marker drift,
and a JSON summary. Match trials by hashes and parts by key across builds.
Samples are zero-based. Distances are in mm, time in seconds. Edge and area
thresholds are screening criteria, not physiological limits. Volume ratios use
only closed, consistently oriented surfaces and may still include self-overlap.
The drift probes follow nearby atlas vertices, not measured tendon motion.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event

import numpy as np


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def identical(tracks, other, fields):
    for key in fields:
        x, y = tracks[key], other[key]
        if x.dtype != y.dtype or x.shape != y.shape or x.tobytes() != y.tobytes():
            raise ValueError(f"Export differs in {key}")


def inputs(args):
    from pose2sim_pipeline_gui.lab_anatomy_cache import compatible
    from pose2sim_pipeline_gui.mot import read_mot

    motion = args.motion.resolve()
    if motion.suffix.lower() != ".mot":
        raise ValueError("Expected a .mot and its matching .osim")
    model = motion.with_suffix(".osim")
    source = digest(model), digest(motion)
    times = read_mot(motion).frame["time"].to_numpy(float)
    tracks = read_npz(args.tracks)
    if len(times) < 2 or not np.all(np.diff(times) > 0) or not compatible(tracks, source, times):
        raise ValueError("Invalid anatomy export, input hashes or timestamps")
    rig = read_npz(args.bones) if args.bones else None
    if rig is not None:
        identical(tracks, rig,
                  (k for k in tracks if k == "times" or k.startswith(("rig_", "bone_joint_"))))
    if args.verify_export:
        with tempfile.TemporaryDirectory() as work:
            target = Path(work) / "tracks.npz"
            subprocess.run([sys.executable, "-B", "-m", "pose2sim_pipeline_gui.lab_osim",
                            str(model), str(motion), str(target), "--anatomy"],
                           cwd=work, env=dict(os.environ, PYTHONPATH=str(args.app)), check=True)
            fresh = read_npz(target)
            if tracks.keys() != fresh.keys():
                raise ValueError("Changed export schema")
            identical(tracks, fresh, tracks)
    if source != (digest(model), digest(motion)):
        raise ValueError("Trial changed during verification")
    for array in tracks.values():
        array.flags.writeable = False
    return tracks, source, rig


def topology(faces, size):
    """A closed oriented mesh has exactly two opposite uses of every edge."""
    i = faces.ravel().astype(np.int64)
    j = np.roll(faces, 1, axis=1).ravel().astype(np.int64)
    code = np.minimum(i, j) * size + np.maximum(i, j)
    keys, index, count = np.unique(code, return_inverse=True, return_counts=True)
    balance = np.bincount(index.ravel(), weights=np.sign(i - j))
    a, b = divmod(keys, size)
    return a, b, (count != 2) | (balance != 0) | (a == b)


def lengths(points, a, b):
    x, y, z = points.T.copy()
    return np.sqrt((x[a] - x[b])**2 + (y[a] - y[b])**2 + (z[a] - z[b])**2)


def surfaces(points, corners, starts, origin):
    # Use a local origin per piece and double precision for signed volume.
    i, j, k = corners
    x, y, z = points.T.astype(float, copy=True)
    a, b, c = x[i], y[i], z[i]
    u, v, w = x[j] - a, y[j] - b, z[j] - c
    d, e, f = x[k] - a, y[k] - b, z[k] - c
    l, m, n = v*f - w*e, w*d - u*f, u*e - v*d
    volume = np.add.reduceat((a-origin[0])*l + (b-origin[1])*m + (c-origin[2])*n, starts) / 6
    return np.sqrt(l*l + m*m + n*n) / 2, volume


def attachment_probes(skin, ids, starts, shoulder):
    from pose2sim_pipeline_gui.lab_atlas import _binding_markers, _frame
    from pose2sim_pipeline_gui.lab_shoulder import shoulder_moves

    atlas, tracks = skin.atlas, skin.tracks
    transforms = {name: tracks["rig_moves"][:, i] for i, name in enumerate(tracks["rig_names"])}
    if shoulder:
        transforms.update(shoulder_moves(tracks))
    lookup = {atlas["keys"][i]: (i, start) for i, start in zip(ids, starts)}
    parents = {atlas["keys"][i]: i for i in np.flatnonzero(atlas["kinds"] == "bone")}
    probes = []
    markers = _binding_markers(atlas)
    for marker, (bone, point) in sorted(markers.items()):
        name, _, suffix = marker.rpartition(".")
        key = name + "." + suffix[-1:]
        if key not in lookup and name in lookup:
            key = name
        if key not in lookup or bone not in parents:
            continue
        body = parents[bone]
        frame = _frame(atlas["names_en"][body], atlas["sides"][body])
        if shoulder and bone.startswith(("Clavicle.", "Scapula.")):
            frame = bone.lower().replace(".", "_")
        if frame not in transforms:
            continue
        i, start = lookup[key]
        xyz = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
        dist = np.linalg.norm(xyz - point, axis=1)
        j = int(dist.argmin())
        # Keep a fixed material vertex across poses. Exclude distant landmarks.
        if dist[j] <= .018:
            probes.append((str(marker), str(key), str(frame), int(start + j), float(dist[j]*1000)))
    index = np.array([row[3] for row in probes], dtype=np.intp)
    neutral = skin.neutral[index]

    def drift(xyz, t):
        if not probes:
            return np.empty(0)
        move = np.stack([transforms[row[2]][t] for row in probes])
        goal = np.einsum("nij,nj->ni", move[:, :, :3], neutral) + move[:, :, 3]
        return np.linalg.norm(xyz[index] - goal, axis=1)*1000

    return probes, drift


def summarize(series, keys, times):
    if not np.isfinite(series).any():
        return None
    result = {}
    for label, locate in (("min", np.nanargmin), ("max", np.nanargmax)):
        frame, part = np.unravel_index(locate(series), series.shape)
        result[label] = dict(value=float(series[frame, part]), key=str(keys[part]), frame=int(frame))
    if series.dtype.kind == "i":
        active = series > 0
        # Elapsed time from first to last consecutive flagged sample.
        first = np.maximum.accumulate(np.where(active, 0, np.arange(len(times))[:, None] + 1), axis=0)
        runs = np.where(active, times[:, None] - times[np.minimum(first, len(times)-1)], 0.)
        result.update(samples=int(series.sum()), affected_parts=int(active.any(0).sum()),
                      affected_part_frames=int(active.sum()), longest_s=float(runs.max()))
    return result


def audit(skin, shoulder, source):
    atlas, faces = skin.atlas, skin.faces
    times = skin.tracks["times"]
    ids = np.flatnonzero(atlas["kinds"] != "bone")
    keys = atlas["keys"][ids]
    bounds = atlas["vertex_bounds"][ids]
    vertices = np.diff(bounds).ravel()
    owner = np.repeat(np.arange(len(ids)), vertices)
    start = np.cumsum(vertices) - vertices
    if faces.min() < 0 or faces.max() >= len(owner) or not (owner[faces] == owner[faces[:, :1]]).all():
        raise ValueError("Broken part topology")
    face_owner = owner[faces[:, 0]]
    face_count = np.bincount(face_owner, minlength=len(ids))
    if not face_count.all() or (np.diff(face_owner) < 0).any():
        raise ValueError("Missing or unordered faces")
    face_start = np.cumsum(face_count) - face_count
    corners = np.ascontiguousarray(faces.T, dtype=np.intp)
    origin = skin.neutral[start[face_owner]].T.astype(float)
    area, volume = surfaces(skin.neutral, corners, face_start, origin)
    total_area = np.add.reduceat(area, face_start)
    if not (total_area > 0).all():
        raise ValueError("Invalid neutral surface")
    a, b, bad = topology(faces, len(owner))
    edge_count = np.bincount(owner[a], minlength=len(ids))
    edge_start = np.cumsum(edge_count) - edge_count
    issues = np.add.reduceat(bad, edge_start)
    closed = (issues == 0) & (abs(volume) > 1.e-12)
    original = np.concatenate([atlas["vertices"][slice(*bounds_i)] for bounds_i in bounds])
    length = lengths(skin.neutral, a, b)
    denominator = np.where(length > 0, length, np.nan)
    # Retain raw maxima too. Tiny atlas edges otherwise dominate scale ratios.
    use = (length > .001) & (lengths(original, a, b) > .001)
    kept = np.add.reduceat(use, edge_start)
    probes, drift = attachment_probes(skin, ids, start, shoulder)
    offsets = np.empty((len(times), len(probes)), dtype="f4")
    fields = ("raw_max_edge", "min_edge", "max_edge", "area_ratio", "volume_ratio",
              "step_mm", "speed_mps", "second_difference_mm", "edge_ratio_step")
    counts = ("edge_above_2", "edge_above_3", "edge_below_quarter", "face_below_tenth", "face_above_4")
    values = {k: np.zeros((len(times), len(keys)), "i4" if k in counts else "f4") for k in fields + counts}
    previous = velocity = last_ratio = None
    seeks = {}
    check = set(np.linspace(0, len(times)-1, min(9, len(times)), dtype=int))
    for frame, t in enumerate(times):
        xyz, normals = skin.pose(frame, shoulder=shoulder)
        if not np.isfinite(xyz).all() or not np.isfinite(normals).all():
            raise ValueError(f"Non-finite mesh in frame {frame}")
        if frame in check:
            seeks[frame] = sha256(xyz.tobytes() + normals.tobytes()).digest()
        offsets[frame] = drift(xyz, frame)
        ratio = lengths(xyz, a, b) / denominator
        values["raw_max_edge"][frame] = np.fmax.reduceat(ratio, edge_start)
        ratio[~use] = np.nan
        values["min_edge"][frame] = np.fmin.reduceat(ratio, edge_start)
        values["max_edge"][frame] = np.fmax.reduceat(ratio, edge_start)
        values["edge_above_2"][frame] = np.add.reduceat(ratio > 2, edge_start)
        values["edge_above_3"][frame] = np.add.reduceat(ratio > 3, edge_start)
        values["edge_below_quarter"][frame] = np.add.reduceat(ratio < .25, edge_start)
        if last_ratio is not None:
            values["edge_ratio_step"][frame] = np.fmax.reduceat(abs(ratio - last_ratio), edge_start)
        last_ratio = ratio
        current, signed = surfaces(xyz, corners, face_start, origin)
        values["area_ratio"][frame] = np.add.reduceat(current, face_start) / total_area
        values["volume_ratio"][frame] = np.divide(signed, volume, where=closed, out=np.full(len(keys), np.nan))
        values["face_below_tenth"][frame] = np.add.reduceat(current < .1*area, face_start)
        values["face_above_4"][frame] = np.add.reduceat((area > 0) & (current > 4*area), face_start)
        if previous is not None:
            dt = t-times[frame-1]
            step = xyz-previous
            values["step_mm"][frame] = np.maximum.reduceat(np.linalg.norm(step, axis=1), start)*1000
            values["speed_mps"][frame] = values["step_mm"][frame] / (1000*dt)
            if velocity is not None:
                deviation = np.linalg.norm(step - velocity*dt, axis=1)
                values["second_difference_mm"][frame] = np.maximum.reduceat(deviation, start)*1000
            velocity = step/dt
        previous = xyz.copy()
    for frame in reversed(seeks):
        xyz, normals = skin.pose(frame, shoulder=shoulder)
        if sha256(xyz.tobytes() + normals.tobytes()).digest() != seeks[frame]:
            raise ValueError(f"Pose depends on playback order in frame {frame}")

    summary = dict(source=source, shoulder=shoulder, frames=len(times), parts=len(keys), closed=int(closed.sum()),
                   reverse_seek_frames=list(map(int, reversed(seeks))), neutral_zero_edges=int((length == 0).sum()),
                   neutral_zero_faces=int((area == 0).sum()), usable_edges=int(kept.sum()), faces=len(faces),
                   metrics={k: summarize(v, keys, times) for k, v in values.items()},
                   probe_columns=["marker", "part", "body", "vertex", "nearest_atlas_mm"], probes=probes,
                   drift_mm=summarize(offsets, [p[0] for p in probes], times))
    return summary, dict(**values, times=times, keys=keys, closed=closed, topology_issues=issues, vertices=vertices,
                         edges=edge_count, usable_edges=kept, faces=face_count, drift_mm=offsets)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tracks", type=Path, help="lab_osim --anatomy NPZ")
    parser.add_argument("motion", type=Path, help="motion with matching same-stem .osim")
    parser.add_argument("--bones", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shoulder", choices=("on", "off", "both"), default="on")
    parser.add_argument("--app", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--verify-export", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output directory")
    args.app = args.app.resolve()
    sys.path.insert(0, str(args.app))
    from pose2sim_pipeline_gui import lab_atlas
    package = Path(lab_atlas.__file__).resolve().parent
    if package != args.app / "pose2sim_pipeline_gui":
        parser.error("No MotionLab package in --app")
    tracks, source, rig = inputs(args)
    skin = lab_atlas.register(tracks, Event(), rig=rig)
    if skin is None:
        raise ValueError("Atlas registration failed")
    files = [*package.glob("lab_*.py"), *package.glob("atlas/*.npz"), *package.glob("motionlab_geometry.dll")]
    hashes = {p.relative_to(package).as_posix(): digest(p) for p in sorted(files)}
    info = dict(osim=source[0], mot=source[1], tracks=digest(args.tracks), code=hashes, numpy=np.__version__,
                verified_export=args.verify_export, verified_bones=bool(args.bones))
    args.out.mkdir(parents=True)
    for mode in (("on", "off") if args.shoulder == "both" else (args.shoulder,)):
        summary, arrays = audit(skin, mode == "on", info)
        np.savez(args.out / f"{mode}.npz", **arrays)
        text = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)
        (args.out / f"{mode}.json").write_text(text, encoding="utf-8")
        print(f"Shoulder {mode}, {summary['frames']} frames, {summary['parts']} parts, {summary['closed']} closed")


if __name__ == "__main__":
    main()
