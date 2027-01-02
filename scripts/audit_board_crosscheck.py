"""Synthetic comparison on two target sizes, including rejected runs."""

import json

import numpy as np

from pose2sim_pipeline_gui.live_geometry import Camera
from pose2sim_pipeline_gui.realtime_calibration_fit import _pose, fit_board
from scripts.audit_scene_constraints import board_pose, boards
from scripts.audit_wand_calibration import score, synthetic


def trial(seed, mm):
    lenses, truth, _, _, _, check, check_uv = synthetic(seed, 0)
    intrinsics = {str(i): Camera(size, *lens, np.eye(3, 4), np.zeros(3))
                  for i, (size, lens) in enumerate(zip(((1080, 1920), (1280, 720)), lenses))}
    captures = boards(lenses, truth, seed, 1., pitch=mm / 1000)
    clear = []
    for i, capture in enumerate(captures):
        for k, row in capture.items():
            if np.any(row.uv < 0) or np.any(row.uv >= intrinsics[k].size):
                raise ValueError("合成角点超出画面")
        try:
            fit_board(intrinsics, [capture])
            clear.append(i)
        except ValueError:
            pass
    result = dict(seed=seed, mm=mm, clear=[i + 1 for i in clear])
    # Both solvers use the same physical origin. The ground truth is only used
    # to express independent endpoints in that board's coordinates for scoring.
    anchor = clear[0] if clear else 0
    rot, translation = board_pose(anchor)
    held = (check - translation) @ rot
    for key, ids in (("clear_only", clear), ("all", list(range(len(captures))))):
        try:
            if not ids:
                raise ValueError("没有可独立求解的板位")
            fitted, report = fit_board(intrinsics, [captures[i] for i in ids], origin=ids.index(anchor))
            rt = np.array([_pose(c) for c in fitted.values()])
            result[key] = score(lenses, truth, rt, held, check_uv)
            result[key]["resolved"] = report["resolved_placements"]
        except ValueError as exc:
            result[key] = dict(failed=str(exc))
    return result


def compare(mm):
    series = [trial(seed, mm) for seed in range(100, 120)]
    keys = ("clear_only", "all")
    paired = [r for r in series if all("failed" not in r[k] for k in keys)]
    metrics = {}
    for key in keys:
        metrics[key] = {
            name: {stat: float(np.median([r[key][name][stat] for r in paired])) if paired else None
                   for stat in ("median", "p95")}
            for name in ("length_abs_mm", "position_mm")
        }
    improved = sum(r["all"]["position_mm"]["p95"] < r["clear_only"]["position_mm"]["p95"] for r in paired)
    return dict(paired=len(paired), position_p95_improved=improved, paired_median=metrics, all_trials=series)


if __name__ == "__main__":
    print(json.dumps({mm: compare(mm) for mm in (29, 58)}, ensure_ascii=False, indent=2, allow_nan=False))
