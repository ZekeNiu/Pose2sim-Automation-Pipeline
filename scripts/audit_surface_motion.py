"""Verify MotionLab's display-only paths on an exported --anatomy NPZ file."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pose2sim_pipeline_gui.lab_atlas import ATLAS
from pose2sim_pipeline_gui.lab_surface_motion import display_lengths


def read(path):
    with np.load(path, allow_pickle=False) as saved:
        return dict(saved)


def identical(reference, candidate):
    for name, original in reference.items():
        current = candidate[name]
        if (current.dtype != original.dtype or current.shape != original.shape
                or original.tobytes() != current.tobytes()):
            raise ValueError(f"数据不一致 {name}")


def audit(data, atlas):
    baseline = data["rig_moves"]
    n = len(data["times"])
    if n < 2:
        raise ValueError("至少需要两帧运动数据。")
    for value in data.values():
        value.flags.writeable = False
    rows = display_lengths(data, atlas)
    if not rows:
        raise ValueError("没有适配当前骨段的附着点。")
    # At each frame apply a different common rigid motion to the entire body.
    t = np.linspace(-3., 3., n)
    co, si = np.cos(t), np.sin(t)
    rotation = np.tile(np.eye(3), (n, 1, 1))
    rotation[:, 0, 0] = rotation[:, 2, 2] = co
    rotation[:, 0, 2], rotation[:, 2, 0] = si, -si
    move = rotation[:, None] @ baseline
    move[:, :, :, 3] += np.column_stack((3*si, co, -si))[:, None, :]
    shifted = display_lengths(dict(data, rig_moves=move), atlas)
    rest = np.tile(np.eye(4)[:3], (n, len(data["rig_names"]), 1, 1))
    neutral = display_lengths(dict(data, rig_moves=rest), atlas)
    if not rows.keys() == neutral.keys() == shifted.keys():
        raise ValueError("变换前后的路径集合不同。")
    report = {}
    for key, (shoulder, length) in rows.items():
        ref = neutral[key][1]
        np.testing.assert_allclose(ref, length[0], atol=1.e-4, rtol=0)
        difference = abs(length - shifted[key][1])
        np.testing.assert_allclose(difference, 0., atol=1.e-4, rtol=0)
        change = 100 * (length[1:] / length[0] - 1)
        step = int(abs(np.diff(change)).argmax())
        report[key] = dict(shoulder=shoulder, neutral_mm=float(length[0]), min_pct=float(change.min()),
                           max_pct=float(change.max()), rigid_error_mm=float(difference.max()),
                           max_step_pct=float(abs(change[step + 1] - change[step])),
                           step_start_s=float(data["times"][step]))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("--previous", type=Path, help="Previous anatomy export of exactly the same files")
    parser.add_argument("--bones", type=Path, help="Bone export from the same run")
    args = parser.parse_args()
    data = read(args.tracks)
    if args.previous:
        identical(read(args.previous), data)
    if args.bones:
        bones = read(args.bones)
        identical({k: bones[k] for k in data if k.startswith(("rig_", "bone_joint_")) or k == "times"}, data)
    print(json.dumps(audit(data, read(ATLAS)), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
