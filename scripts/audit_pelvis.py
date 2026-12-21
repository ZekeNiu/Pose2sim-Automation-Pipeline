"""Read-only check for Pose2Sim flex + LSTM. See docs/骨盆几何核验.md."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np


def _dot(x, y):
    return np.einsum("...i,...i->...", x, y)


def _ratio(x, y):
    return np.divide(x, y, out=np.zeros_like(x), where=y != 0)


def _edge_face(p, u, tri):
    """One edge against a triangle. Include interior piercings and endpoint projections."""
    a, b, c = tri.transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    h, slope = _dot(p - a, n), _dot(u, n)
    t = _ratio(-h, slope)
    hit = (slope != 0) & (t >= 0) & (t <= 1)
    where = p + t[:, None] * u
    inside = np.ones(len(p), dtype=bool)
    for x, y in ((a, b), (b, c), (c, a)):
        inward = np.cross(n, y - x)
        inside &= _dot(p - x, inward) >= 0
        hit &= _dot(where - x, inward) >= 0
    return np.where(hit, 0, np.where(inside, h**2 / _dot(n, n), np.inf))


def _edge_edge(p, u, q, v):
    """Closest points lie on a boundary of [0,1]² or at an interior stationary point."""
    r = p - q
    uu, vv = _dot(u, u), _dot(v, v)
    ur, vr = _dot(u, r), _dot(v, r)
    n = np.cross(u, v)
    det = _dot(n, n)
    # Measure points on the segments even for nearly parallel lines.
    s = _ratio(_dot(np.cross(v, r), n), det).clip(0, 1)
    t = _ratio(_dot(np.cross(u, r), n), det).clip(0, 1)
    d3 = r + s[:, None] * u - t[:, None] * v
    # Iteration over each triangle's three directed edges covers both endpoints.
    d1 = r - (vr / vv).clip(0, 1)[:, None] * v
    d2 = r + (-ur / uu).clip(0, 1)[:, None] * u
    return np.minimum(np.minimum(_dot(d1, d1), _dot(d2, d2)), _dot(d3, d3))


def surface_distance(a, b):
    """Minimum triangle surface distance, including edge crossings. No signed penetration."""
    from scipy.spatial import cKDTree

    a, b = np.asarray(a, float), np.asarray(b, float)
    for tri in (a, b):
        if not tri.size or tri.ndim != 3 or tri.shape[1:] != (3, 3) or not np.isfinite(tri).all():
            raise ValueError("Expected finite triangles")
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        if np.any(_dot(normals, normals) == 0):
            raise ValueError("Degenerate triangle")
    # Vertex distance bounds the minimum from above. Box distance bounds it from below.
    upper = cKDTree(a.reshape(-1, 3)).query(b.reshape(-1, 3))[0].min()
    gap = np.maximum(a.min(1)[:, None] - b.max(1), b.min(1) - a.max(1)[:, None]).clip(min=0)
    i, j = np.where(np.linalg.norm(gap, axis=-1) <= upper + 1e-12)
    aa, bb = a[i], b[j]

    def edges(t):
        return list(zip(t.transpose(1, 0, 2), (np.roll(t, -1, axis=1) - t).transpose(1, 0, 2)))

    sq = upper**2
    rows, cols = edges(aa), edges(bb)
    for (p, u), (q, v) in zip(rows, cols):
        sq = min(sq, _edge_face(p, u, bb).min(), _edge_face(q, v, aa).min())
        for y, w in cols:
            sq = min(sq, _edge_edge(p, u, y, w).min())
    return float(np.sqrt(sq))


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _transform(tf):
    r = tf.R()
    return np.array([[r.get(i, j) for j in range(3)] for i in range(3)]), tf.p().to_numpy()


def _native_meshes(osim, model, folders):
    result = {}
    for body in ("pelvis", "sacrum"):
        b = model.getBodySet().get(body)
        for j in range(b.getPropertyByName("attached_geometry").size()):
            mesh = osim.Mesh.safeDownCast(b.get_attached_geometry(j))
            if mesh is None or mesh.getFrame().getAbsolutePathString() != b.getAbsolutePathString():
                raise ValueError("Only directly attached meshes of the Pose2Sim flex model are supported")
            name = mesh.get_mesh_file()
            path = next(folder / name for folder in folders if (folder / name).is_file())
            poly = osim.PolygonalMesh()
            poly.loadFile(str(path))
            v = np.array([poly.getVertexPosition(k).to_numpy() for k in range(poly.getNumVertices())])
            # Match MotionLab's fan triangulation (the sacrum includes 180 quads).
            f = [
                [poly.getFaceVertex(k, i) for i in (0, j, j + 1)]
                for k in range(poly.getNumFaces())
                for j in range(1, poly.getNumVerticesForFace(k) - 1)
            ]
            result[name] = (body, v[f], mesh.get_scale_factors().to_numpy(), path)
    if set(result) != {"r_pelvis.vtp", "l_pelvis.vtp", "sacrum.vtp"}:
        raise ValueError("Expected Pose2Sim flex pelvis and sacrum meshes")
    return result


def _check_motion(osim, model, state, meshes, model_path, mot):
    """Independent OpenSim .mot reader and Simbody mesh vs. the actual MotionLab export."""
    from pose2sim_pipeline_gui.lab_osim import export_model, world_vertices

    table = osim.TimeSeriesTable(str(mot))
    degrees = table.getTableMetaDataAsString("inDegrees").lower() == "yes"
    coords = [model.getCoordinateSet().get(name) for name in table.getColumnLabels()]
    factor = [np.pi / 180 if degrees and c.getMotionType() == c.Rotational else 1 for c in coords]
    bodies = {key: model.getBodySet().get(key) for key in ("sacrum", "pelvis")}
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "export.npz"
        export_model(model_path, mot, file)
        with np.load(file) as data:
            times = table.getIndependentColumn()
            np.testing.assert_allclose(data["times"], times, rtol=0, atol=1e-12)
            group, vertices = data["group"], data["vertices"]
            # Identify whole exported groups by their local geometry, not by body index.
            parts = {}
            for body, raw, scale, _ in meshes.values():
                parts.setdefault(body, []).append(raw * scale)
            native = {key: np.concatenate(part) for key, part in parts.items()}
            views = {}
            for key, triangles in native.items():
                candidates = [
                    idx
                    for idx in np.unique(group)
                    if (group == idx).sum() == len(triangles)
                    and np.allclose(vertices[group == idx], triangles, atol=1e-7, rtol=0)
                ]
                if len(candidates) != 1:
                    raise ValueError(f"Cannot match native geometry to replay for {key}")
                mask = group == candidates[0]
                views[key] = {"vertices": vertices[mask], "group": group[mask], "poses": data["poses"]}

    errors = []
    rp, tp = _transform(bodies["sacrum"].findTransformBetween(state, bodies["pelvis"]))
    for i, time in enumerate(times):
        state.setTime(time)
        for coord, value in zip(coords, table.getRowAtIndex(i).to_numpy() * factor):
            coord.setValue(state, float(value), False)
        model.realizePosition(state)
        r, t = _transform(bodies["sacrum"].findTransformBetween(state, bodies["pelvis"]))
        row = [np.linalg.norm(t - tp) * 1000, np.abs(r - rp).max()]
        for key, body in bodies.items():
            rot, pos = _transform(body.getTransformInGround(state))
            delta = native[key] @ rot.T + pos - world_vertices(views[key], i)
            row.append(np.linalg.norm(delta, axis=2).max() * 1000)
        errors.append(row)
    return dict(
        frames=len(times),
        **dict(
            zip(
                ("weld_translation_mm", "weld_rotation_element", "sacrum_vertex_mm", "pelvis_vertex_mm"),
                np.max(errors, axis=0).tolist(),
            )
        ),
    )


def _check_scales(k, setup, trc, cfg, meshes):
    import toml

    options = toml.load(cfg)["kinematics"]
    if (
        not options.get("use_augmentation", True)
        or options.get("use_simple_model", False)
        or "_LSTM" not in trc.stem
    ):
        raise ValueError("Check requires Pose2Sim flex with LSTM augmentation")
    trim = options.get("trimmed_extrema_percent", 50)
    trim = trim * 100 if 0 < trim <= 1 else trim
    template = k.opensim.Model(str(k.get_model_path(False, setup)))
    template.set_MarkerSet(k.opensim.MarkerSet(str(k.get_markers_path("LSTM", setup))))
    template.initSystem()
    scaling_path = k.get_scaling_setup("LSTM", setup)
    root = k.etree.parse(scaling_path).getroot()
    q, _, _, markers, _ = k.read_trc(trc)
    # Upstream may replace missing distances with 1. Do not claim a reproduction in that case.
    pairs = {
        axis: pairs
        for axis, pairs in k.dict_segment_marker_pairs(root).items()
        if axis.startswith(("pelvis_", "sacrum_"))
    }
    missing = {name for group in pairs.values() for pair in group for name in pair} - set(markers)
    if missing:
        raise ValueError(f"Missing scaling markers: {sorted(missing)}")
    selected = k.best_coords_for_measurements(
        q, large_hip_knee_angles=options.get("large_hip_knee_angles", 90)
    )
    fallback = not selected.size
    ratios = k.dict_segment_ratio(
        root, template, q if fallback else selected, markers, trim, options.get("right_left_symmetry", True)
    )
    return {
        "trc_sha256": _hash(trc),
        "config_sha256": _hash(cfg),
        "setup_sha256": _hash(scaling_path),
        "trim_percent": trim,
        "total": len(q),
        "selected": len(selected),
        "fallback": fallback,
        "pairs": pairs,
        "factors": {key: ratios[key] for key in ("pelvis", "sacrum", "torso")},
        "max_factor_error": max(
            float(np.abs(scale - ratios[body]).max()) for body, _, scale, _ in meshes.values()
        ),
    }


def audit(k, setup, path, mot=None):
    osim = k.opensim
    folders = [path.parent / "Geometry", path.parent, setup / "Geometry"]
    for directory in folders:
        if directory.is_dir():
            osim.ModelVisualizer.addDirToGeometrySearchPaths(str(directory))
    model = osim.Model(str(path))
    state = model.initSystem()
    bodies = model.getBodySet()
    if model.getJointSet().get("sacrumjnt").getConcreteClassName() != "WeldJoint":
        raise ValueError("Expected fixed sacrumjnt")
    r, t = _transform(bodies.get("sacrum").findTransformBetween(state, bodies.get("pelvis")))
    meshes = _native_meshes(osim, model, folders)
    _, raw, s, _ = meshes["sacrum.vtp"]
    p = meshes["r_pelvis.vtp"][2]
    np.testing.assert_allclose(meshes["l_pelvis.vtp"][2], p)
    report = {
        "model": str(path),
        "model_sha256": _hash(path),
        "meshes": {
            name: {"path": str(src), "sha256": _hash(src), "scale": scale.tolist(), "triangles": len(tri)}
            for name, (_, tri, scale, src) in meshes.items()
        },
        "relative_rotation": r.tolist(),
        "relative_translation_mm": (t * 1000).tolist(),
    }

    def distances(scale):
        sacrum = (raw * scale) @ r.T + t
        return {side: surface_distance(meshes[side + "_pelvis.vtp"][1] * p, sacrum) * 1000 for side in "rl"}

    report["distance_mm"] = distances(s)
    l5 = model.getJointSet().get("L5_S1_IVDjnt").getParentFrame()
    offset = l5.findTransformBetween(state, bodies.get("sacrum")).p().to_numpy() * 1000
    report["l5_parent_offset_mm"] = offset.tolist()
    if mot:
        # In-memory geometric sensitivity only. No model, joint or motion edits.
        report["counterfactual_mm"] = {
            "xy": distances([*p[:2], s[2]]),
            "z": distances([*s[:2], p[2]]),
            "xyz": distances(p),
        }
        # Prediction under the same per-axis scaling rule, not an IK result.
        report["predicted_l5_offset_change_mm"] = float(np.linalg.norm(offset * (p / s - 1)))
        root = mot.parents[1]
        report["recomputed"] = _check_scales(
            k, setup, root / "pose-3d" / mot.with_suffix(".trc").name, root / "Config.toml", meshes
        )
        report["mot_sha256"] = _hash(mot)
        report["max_errors"] = _check_motion(osim, model, state, meshes, path, mot)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motions", type=Path, nargs="+", help="Project kinematics/*_LSTM.mot")
    parser.add_argument("--output", type=Path, required=True, help="New report file")
    args = parser.parse_args()
    from Pose2Sim import kinematics as k

    from pose2sim_pipeline_gui.lab_metrics import paired_model

    k.opensim.Logger.setLevelString("error")
    setup = k.get_opensim_setup_dir()
    report = {
        "pose2sim": version("pose2sim"),
        "opensim": k.opensim.GetVersion(),
        "kinematics_sha256": _hash(Path(k.__file__)),
        "template": audit(k, setup, k.get_model_path(False, setup)),
        "cases": [],
    }
    for motion in args.motions:
        mot = motion.resolve(strict=True)
        model = paired_model(mot)
        if model is None:
            raise ValueError(f"Missing or ambiguous model: {mot}")
        report["cases"].append(audit(k, setup, model, mot))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
