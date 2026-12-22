"""Rebuild MotionLab's Z-Anatomy mesh pack from the two pinned FBX files.

Run this build-only script with a folder containing the source files and
an output NPZ path. See NOTICE.md for attribution and transformations.
"""

import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


SOURCES = {
    "MuscularSystem100.fbx": "4c19df534d5d84aabbce08604306aa0485b43e8a2483c72a95b569e1dfea2279",
    "SkeletalSystem100.fbx": "294a649765cd060a62a4095da52b9c8ef2d97769aa447e196448aa5f7d596dea",
}


# Only the two exact Blender FBX 7400 exports above are accepted. Both use
# XYZ Euler TRS matrices with RSrs inheritance, centimetres, and no pivots.
def _nodes(data, start, end):
    while start + 13 <= end:
        stop, _, size, length = struct.unpack_from("<IIIB", data, start)
        if not stop:
            break
        start += 13
        name = data[start:start + length].decode()
        start += length
        yield name, start, start + size, stop
        start = stop


def _values(data, start, end):
    while start < end:
        code = chr(data[start])
        start += 1
        if code in "ILFDCY":
            fmt = "<" + dict(I="i", L="q", F="f", D="d", C="?", Y="h")[code]
            yield struct.unpack_from(fmt, data, start)[0]
            start += struct.calcsize(fmt)
        elif code == "S":
            size = struct.unpack_from("<I", data, start)[0]
            start += 4
            yield data[start:start + size].split(b"\0")[0].decode()
            start += size
        else:
            n, compressed, size = struct.unpack_from("<III", data, start)
            start += 12
            raw = data[start:start + size]
            yield np.frombuffer(zlib.decompress(raw) if compressed else raw, dtype="<" + code, count=n)
            start += size


def _model_matrix(data, start, end):
    props = {}
    for name, _, a, b in _nodes(data, start, end):
        if name == "Properties70":
            for _, i, j, _ in _nodes(data, a, b):
                key, *values = _values(data, i, j)
                props[key] = values[3:]
    matrix = np.eye(4)
    matrix[:3, 3] = props["Lcl Translation"]
    rot = Rotation.from_euler("xyz", props.get("Lcl Rotation", [0] * 3), degrees=True)
    matrix[:3, :3] = rot.as_matrix() * props.get("Lcl Scaling", [1] * 3)
    return matrix


def _geometry(data, start, stop):
    materials = np.array([0])
    for tag, i, j, end in _nodes(data, start, stop):
        if tag == "Vertices":
            points = next(_values(data, i, j)).reshape(-1, 3)
        elif tag == "PolygonVertexIndex":
            indices = next(_values(data, i, j))
        elif tag == "LayerElementMaterial":
            for name, a, b, _ in _nodes(data, j, end):
                if name == "Materials":
                    materials = next(_values(data, a, b))
    ends = np.flatnonzero(indices < 0) + 1
    starts = np.r_[0, ends[:-1]]
    counts = ends - starts - 2
    indices = np.where(indices < 0, ~indices, indices)
    polygon = np.repeat(np.arange(len(ends)), counts)
    center = starts[polygon]
    edge = 1 + 2 * polygon + np.arange(len(polygon))
    faces = np.stack([indices[center], indices[edge], indices[edge + 1]], axis=1)
    return points, faces, np.broadcast_to(materials, ends.shape)[polygon]


def read_source(path, *, unassigned=None):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCES[path.name]:
        raise ValueError(f"Unexpected source revision for {path.name}")
    top = {name: (a, b) for name, _, a, b in _nodes(data, 27, len(data))}
    names, transforms, geometry, materials = {}, {}, {}, {}
    for kind, i, j, end in _nodes(data, *top["Objects"]):
        if kind not in ("Model", "Geometry", "Material"):
            continue
        uid, name, _ = _values(data, i, j)
        names[uid] = name
        if kind == "Model":
            transforms[uid] = _model_matrix(data, j, end)
        elif kind == "Material":
            materials[uid] = name
        else:
            geometry[uid] = (j, end)
    parents, links, assigned = {}, {}, defaultdict(list)
    for _, i, j, _ in _nodes(data, *top["Connections"]):
        kind, source, target, *_ = _values(data, i, j)
        if kind != "OO":
            continue
        if source in transforms:
            parents[source] = target
        elif source in geometry:
            links[target] = source
        elif source in materials:
            assigned[target].append(materials[source])
    for node, ref in links.items():
        slots = assigned[node]
        if not slots:
            if unassigned is not None:
                unassigned.append((path.name, names[node]))
            continue
        name = names[node]
        matrix = transforms[node]
        ancestors = []
        parent = parents[node]
        while parent:
            ancestors.append(names[parent])
            matrix = transforms[parent] @ matrix
            parent = parents[parent]
        points, faces, mids = _geometry(data, *geometry[ref])
        xyz = points @ matrix[:3, :3].T + matrix[:3, 3]
        xyz = xyz[:, [2, 1, 0]] * [0.01, 0.01, -0.01]
        if np.linalg.det(matrix[:3, :3]) < 0:
            faces = faces[:, ::-1]
        yield name, ancestors, slots, xyz, faces, mids


def simplify(points, faces, tendon, budget):
    # Decimate as one continuous surface. Transfer face material after
    # simplification to avoid opening a crack at muscle–tendon boundaries.
    target = min(len(faces), max(80, int(len(faces) * budget)))
    if target < len(faces):
        import fast_simplification
        vertices, triangles = fast_simplification.simplify(points * 1000, faces, target_count=target)
        vertices /= 1000
        if tendon.any() and not tendon.all():
            tree = cKDTree(points[faces].mean(axis=1))
            _, closest = tree.query(vertices[triangles].mean(axis=1))
            tendon = tendon[closest]
        else:
            tendon = np.full(len(triangles), tendon[0])
    else:
        vertices, triangles = points, faces
    # Decimation can leave opposing copies of a face at a collapsed tip.
    # Check the precision actually sent to the renderer, not float64 alone.
    vertices = vertices.astype(np.float32).astype(float)
    _, keep = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
    triangles, tendon = triangles[keep], tendon[keep]
    a, b, c = vertices[triangles].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    ok = np.linalg.norm(cross, axis=1) > 1e-14
    triangles, cross, tendon = triangles[ok], cross[ok], tendon[ok]
    keep, indices = np.unique(triangles.ravel(), return_inverse=True)
    vertices = vertices[keep]
    triangles = indices.reshape(-1, 3)
    normals = np.zeros_like(vertices)
    for edge in triangles.T:
        np.add.at(normals, edge, cross)
    for row in np.flatnonzero(np.linalg.norm(normals, axis=1) < 1e-14):
        incident = cross[(triangles == row).any(axis=1)]
        normals[row] = incident[np.argmax(np.linalg.norm(incident, axis=1))]
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    if not len(vertices) or not np.isfinite(normals).all():
        raise ValueError("Degenerate surface")
    return vertices, triangles, normals, tendon


def _region(ancestors, name):
    names = " ".join(ancestors).lower()
    if "upper limb" in names or "pectoral girdle" in names:
        return "上肢"
    if "lower limb" in names or "pelvic girdle" in names:
        return "下肢"
    if (any(x in names for x in ("cranial", "cranium", "head", "cervical", "neck", "auditory"))
            or "capitis" in name or "colli" in name):
        return "头颈"
    return "躯干"


def build(folder, output, scale=1, *, audit=None):
    parts = defaultdict(list)
    with Path(__file__).with_name("names.tsv").open(encoding="utf-8") as file:
        rows = csv.DictReader(file, delimiter="\t")
        labels = {r["name_en"]: (r["name_zh"], r["layer"]) for r in rows}
    total_v = total_f = 0
    extra, records, unassigned, cartilage = [], [], [], []
    # Append new structures so existing vertex, face and owner IDs stay stable.
    for source in (*SOURCES, None):
        items = read_source(folder / source, unassigned=unassigned) if source else extra
        for key, parents, slots, points, faces, mids in items:
            if source and key == "Linea alba":
                if source != "MuscularSystem100.fbx" or slots != ["Ligament.001"]:
                    raise ValueError("Unexpected source for linea alba")
                extra.append((key, parents, slots, points, faces, mids))
                continue
            if audit is not None:
                counts = np.bincount(mids, minlength=len(slots))
                row = dict(source=source or "MuscularSystem100.fbx", node=key, parents=" / ".join(parents),
                           kind="excluded", key="", vertices=len(points), triangles=len(faces),
                           materials="|".join(slots), material_faces="|".join(map(str, counts)),
                           source_tendon=sum(int(n) for s, n in zip(slots, counts) if s == "Tendon"),
                           display_triangles="", display_tendon="")
                records.append(row)
            marker = next((s for s in slots if s.startswith(("Origin", "End-"))), None)
            if marker:
                if audit is not None:
                    row["kind"] = "attachment"
                # Keep these as original annotations. Origin/end naming,
                # laterality and references to composite muscles vary.
                parts["attachment_keys"].append(key)
                parts["attachment_bones"].append(parents[0])
                parts["attachment_roles"].append(marker)
                parts["attachment_centers"].append(points.mean(axis=0))
                parts["attachment_bounds"].append([points.min(axis=0), points.max(axis=0)])
                continue
            if key.startswith("Costal cartilage of ") and slots == ["Cartilage.001"]:
                # Only a sparse surface reference, without adding a selectable
                # mesh or changing any existing face or vertex indices.
                cartilage.append(points)
                if audit is not None:
                    row["kind"] = "costal_reference"
                continue
            if any("Bone" in s for s in slots) and not key.startswith("Sinus of"):
                kind = "bone"
            elif key == "Linea alba":
                # Only this midline aponeurotic structure uses the tendon
                # display group. Other ligament/fascia nodes stay excluded.
                kind = "tendon"
            elif "Tendon" in slots and "tarsus." not in key and not key.startswith("Trochlea of"):
                independent = key.startswith(("Intermediate tendon", "Iliotibial tract"))
                kind = "tendon" if set(slots) == {"Tendon"} or independent else "muscle"
            else:
                continue
            parts["source_keys"].append(key)
            if key == "Iliocostalis colli muscle" and points[:, 2].mean() < 0:
                key += ".l"
            side = key[-1] if key.endswith((".l", ".r")) else ""
            if side and (points[:, 2].mean() > 0) != (side == "r"):
                raise ValueError(f"Unexpected laterality for {key}")
            name = key[:-2] if side else key
            region = _region(parents, name)
            tendon = np.equal(np.asarray(slots), "Tendon")[mids]
            if kind == "tendon":
                tendon[:] = True
            budget = 0.081 if kind == "bone" else 0.14
            if name in {"Humerus", "Radius", "Ulna", "Tibia", "Femur", "Hip bone", "Calcaneus", "Fibula"}:
                budget = 0.25
            v, f, n, t = simplify(points, faces, tendon, 1 if key == "Linea alba" else budget * scale)
            if audit is not None:
                row.update(kind=kind, key=key, display_triangles=len(f), display_tendon=int(t.sum()))
            label, layer = labels[name]
            parts["keys"].append(key)
            parts["names_en"].append(name)
            parts["labels"].append({"r": "右", "l": "左", "": ""}[side] + label)
            parts["layers"].append(layer)
            parts["kinds"].append(kind)
            parts["regions"].append(region)
            parts["sides"].append(side)
            parts["source_bounds"].append([points.min(axis=0), points.max(axis=0)])
            parts["vertex_bounds"].append((total_v, total_v + len(v)))
            parts["face_bounds"].append((total_f, total_f + len(f)))
            parts["vertices"].append(v)
            parts["faces"].append(f + total_v)
            parts["normals"].append(n)
            parts["face_tendon"].append(t)
            total_v += len(v)
            total_f += len(f)
    if len(parts["keys"]) != 687 or len(set(parts["keys"])) != 687 or set(parts["names_en"]) != set(labels):
        raise ValueError("Incomplete or duplicate atlas keys")
    print(len(parts["keys"]), total_v, total_f)
    for name, dtype in (("vertices", "f4"), ("normals", "f4"), ("faces", "i4"), ("face_tendon", "?")):
        parts[name] = np.concatenate(parts[name]).astype(dtype)
    for name in ("vertex_bounds", "face_bounds"):
        parts[name] = np.array(parts[name], np.int32)
    if len(cartilage) != 20:
        raise ValueError("Incomplete costal cartilage reference")
    samples = np.concatenate(cartilage)
    take = np.unique(np.round(samples / .003), axis=0, return_index=True)[1]
    parts["costal_reference"] = samples[take].astype("f4")
    np.savez_compressed(
        output,
        version="Z-Anatomy-Sample/b6da5cd4/3",
        license="CC BY-SA 4.0",
        source_sha256=list(SOURCES.values()),
        scale=scale,
        **parts,
    )
    if audit is not None:
        with Path(audit).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0], delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
            for source, node in unassigned:
                writer.writerow(dict(source=source, node=node, kind="no_material"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("scale", nargs="?", type=float, default=1)
    parser.add_argument("--audit", type=Path, help="Write per-node material and inclusion counts as TSV.")
    args = parser.parse_args()
    build(args.folder, args.output, args.scale, audit=args.audit)
