"""Build the detailed display bones from the pinned Z-Anatomy skeletal FBX."""
from pathlib import Path
import sys

import numpy as np

from build_atlas import SOURCES, read_source, simplify


BONES = {"Sacrum", "Coccyx"}
BONES.update(f"{bone}.{side}" for side in "rl" for bone in (
    "Hip bone", "Femur", "Tibia", "Fibula", "Humerus", "Radius", "Ulna", "Clavicle", "Scapula",
))


def build(folder, output):
    source = "SkeletalSystem100.fbx"
    parts = {}
    for key, _, materials, xyz, faces, _ in read_source(folder / source):
        if key not in BONES:
            continue
        if key in parts or not any("Bone" in s for s in materials):
            raise ValueError(key)
        if "." in key and (key.endswith(".r") != (xyz[:, 2].mean() > 0)):
            raise ValueError(key)
        # Keep the complete source triangulation except duplicate/degenerate
        # facets. The regular atlas deliberately simplifies the same bones.
        v, f, n, _ = simplify(xyz, faces, np.zeros(len(faces), bool), 1.)
        parts[key] = (v.astype("f4"), f.astype("i4"), n.astype("f4"))
    if set(parts) != BONES:
        raise ValueError(sorted(BONES - set(parts)))
    ordered = sorted(parts)
    arrays = {}
    for i, attr in enumerate(("vertices", "faces", "normals")):
        rows = [parts[k][i] for k in ordered]
        arrays[attr] = np.concatenate(rows)
        if attr != "normals":
            arrays[attr + "_ends"] = np.cumsum([len(v) for v in rows], dtype=np.int32)
    np.savez_compressed(output, keys=ordered, **arrays, source_sha256=SOURCES[source],
                        license="CC BY-SA 4.0", version="Z-Anatomy-Sample/b6da5cd4/bones/1")
    print(len(parts), len(arrays["vertices"]), len(arrays["faces"]))


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
