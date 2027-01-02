"""A private, single-use Pose2Sim synchronization request. No edits to the installed engine."""

from __future__ import annotations

import json
import math
import os
import sys
from contextlib import contextmanager
from pathlib import Path


def inputs(project, camera):
    from .live_sources import _pose_files

    project = Path(project).resolve()
    if not camera or Path(camera).name != camera or camera in {".", ".."}:
        raise ValueError("同步机位名称无效。")
    folder = (project / "pose" / (camera + "_json")).resolve()
    if not folder.is_relative_to(project):
        raise ValueError("同步记录超出试次目录。")
    files = _pose_files(folder)
    if not files or any(not p.resolve().is_relative_to(project) for p in files.values()):
        raise ValueError("同步机位缺少本次识别的二维记录。")
    videos = [p for p in (project / "videos").iterdir() if p.stem == camera and p.is_file()]
    if len(videos) != 1 or not videos[0].resolve().is_relative_to(project):
        raise ValueError("不能唯一确定该机位的工作录像。")
    return videos[0], files


def people_at(path, points, confidence):
    humans = {}
    for person, body in enumerate(json.loads(path.read_bytes()).get("people", [])):
        xyz = body.get("pose_keypoints_2d", [])
        visible = {}
        for name, idx in points.items():
            vals = xyz[idx * 3 : idx * 3 + 3]
            if len(vals) == 3 and all(isinstance(x, (float, int)) and math.isfinite(x) for x in vals):
                if vals[2] > confidence:
                    visible[name] = vals[:2]
        if visible:
            humans[person] = visible
    return humans


def _landmarks(model):
    from Pose2Sim import skeletons
    from anytree import PreOrderIter

    aliases = {
        "BODY_WITH_FEET": "HALPE_26",
        "LOWER_BODY": "HALPE_26_LOWER",
        "WHOLE_BODY": "COCO_133",
        "WHOLE_BODY_WRIST": "COCO_133_WRIST",
        "BODY": "COCO_17",
    }
    tree = getattr(skeletons, aliases.get(model.upper(), model), None)
    if tree is None or not hasattr(tree, "children"):
        raise ValueError("此自定义模型没有可供手动同步的关节表，请改用自动同步。")
    return {p.name: p.id for p in PreOrderIter(tree) if p.id is not None}


def request_for(config):
    import cv2
    from Pose2Sim.common import sort_stringlist_by_last_number

    project, params = config["project"], config["synchronization"]
    root = Path(project["project_dir"]).resolve()
    points = _landmarks(config.get("pose", {}).get("pose_model", "Body_with_feet"))
    selection = params.get("keypoints_to_consider", "all")
    if selection in ("left", "right"):
        selection = [key for key in points if key.startswith("L" if selection == "left" else "R")]
    elif selection == "all":
        selection = list(points)
    if not isinstance(selection, list) or not set(selection).issubset(points):
        raise ValueError("同步点与当前骨架不匹配，请重新选择。")
    cameras = sort_stringlist_by_last_number([d.name[:-5] for d in (root / "pose").glob("*_json") if d.is_dir()])
    centers = []
    fps = project.get("frame_rate", "auto")
    events = params.get("approx_time_maxspeed", "auto")
    if len(cameras) < 2 or isinstance(events, list) and len(events) not in (1, len(cameras)):
        raise ValueError("请核对手动同步机位及事件数量。")
    for i, camera in enumerate(cameras):
        video, files = inputs(root, camera)
        if fps == "auto":
            cap = cv2.VideoCapture(str(video))
            try:
                fps = round(cap.get(cv2.CAP_PROP_FPS))
            finally:
                cap.release()
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("未能确定分析帧率，无法选取同步帧。")
        center = (min(files) + max(files)) // 2
        if isinstance(events, list):
            center = round(events[i if len(events) > 1 else 0] * fps)
        centers.append(min(files, key=lambda frame: abs(frame - center)))
    return dict(
        project_dir=str(root),
        cameras=cameras,
        points=points,
        selected=selection,
        centers=centers,
        fps=fps,
        radius=params.get("time_range_around_maxspeed", 2.0),
        confidence=params.get("likelihood_threshold_synchronization", 0.4),
    )


def validate_response(request, reply):
    if not isinstance(reply, dict):
        raise ValueError("已取消手动同步，原有结果保持不变。")
    cameras, keys = request["cameras"], reply.get("selected")
    if not isinstance(keys, list) or not keys or not set(keys).issubset(request["points"]):
        raise ValueError("请至少选择一个当前模型支持的同步点。")
    if any(
        not isinstance(reply.get(k), list) or len(reply[k]) != len(cameras) for k in ("frames", "people", "radii")
    ):
        raise ValueError("请逐机位确认人物与同步时刻。")
    for i, camera in enumerate(cameras):
        _, files = inputs(request["project_dir"], camera)
        frame, person, radius = (reply[key][i] for key in ("frames", "people", "radii"))
        if type(frame) is not int or frame not in files or type(person) is not int:
            raise ValueError("已选人物或同步帧无效。")
        if type(radius) not in (int, float) or not math.isfinite(radius) or radius * request["fps"] < 2:
            raise ValueError("搜索半径至少应覆盖两帧。")
        visible = people_at(files[frame], request["points"], request["confidence"]).get(person, {})
        if not set(visible).intersection(keys):
            raise ValueError(f"第 {i + 1} 个机位的选定人物缺少可用同步点，请更换帧或关节。")


def ask(request):
    if os.environ.get("MOTIONLAB_SYNC_UI") != "1":
        raise ValueError("手动同步需要在 MotionLab 分析页确认人物和关节，请从桌面界面启动。")
    print("MOTIONLAB_SYNC_REQUEST " + json.dumps(request, ensure_ascii=True, allow_nan=False), flush=True)
    try:
        return json.loads(sys.stdin.readline() or "null")
    except (ValueError, OSError) as exc:
        raise ValueError("无法接收同步选择，已停止分析。") from exc


class UncertainMotion(ValueError):
    """No uniquely supported displacement in the requested search interval."""


def motion_lag(x, y, lag_range):
    """Correlate only finite pairs at each lag, keeping the engine's offset sign.

    scipy's cross-correlation at lag k sums x[i] * y[i-k]. The analysis
    frame of sample j in y is j-offset, so offset = -k. Use the same pairs
    for all six moments and never let an undefined coefficient win a peak.
    """
    import numpy as np
    from scipy.signal import correlate, correlation_lags, find_peaks

    def values(row):
        v = np.asarray(row, float).reshape(-1)
        mask = np.isfinite(v)
        if mask.sum() < 8 or np.ptp(v[mask]) <= 1e-9:
            raise UncertainMotion("同步关节没有足够的共同运动，请改选可见关节和动作时刻。")
        # Centring before summing protects near-stationary signals.
        v = np.where(mask, v - v[mask].mean(), 0.)
        return v / np.max(np.abs(v)), mask.astype(float)

    a, u = values(x)
    b, v = values(y)
    lo, hi = (-lag_range, lag_range) if isinstance(lag_range, int) else lag_range
    lags = correlation_lags(len(a), len(b))
    n = np.rint(correlate(u, v))
    enough = n >= max(8, min(len(a), len(b)) / 3)
    n = np.maximum(1, n)
    sx, sy = correlate(a, v), correlate(u, b)
    vx = correlate(a*a, v) - sx*sx / n
    vy = correlate(u, b*b) - sy*sy / n
    support = enough & (lo <= lags) & (lags < hi)
    ok = support & (vx > 1e-9*n) & (vy > 1e-9*n)
    corr = np.full(len(n), np.nan)
    num = correlate(a, b) - sx*sy / n
    corr[ok] = np.clip(num[ok] / np.sqrt(vx[ok] * vy[ok]), -1, 1)
    if not ok.any() or np.nanmax(corr) < 0.30:
        raise UncertainMotion("各机位缺少一致的动作，请选择同一次清晰的上下运动。")
    peak = int(np.nanargmax(corr))
    # A second distinct maximum may align to another repetition.
    maxima = find_peaks(np.where(ok, corr, -np.inf))[0]
    if np.any((abs(maxima-peak) > 2) & (corr[maxima] >= corr[peak] - 0.02)):
        raise UncertainMotion("发现多次相似动作，请指定同一次动作并缩小搜索范围。")
    # At either search limit a higher peak may lie just outside the window.
    # Bound the search by sample support, not by nonzero variance. Stationary
    # stretches can leave just one well-defined, interior correlation.
    bounds = np.flatnonzero(support)
    if peak in (bounds[0], bounds[-1]):
        raise UncertainMotion("同步偏移达到搜索边界，请重新选择同一次动作，扩大搜索范围。")
    return -int(lags[peak]), float(corr[peak]), lags, corr


def check_joint_support(spans):
    """A common grid must also meet the per-pair minimum overlap."""
    overlap = min(end for _, end in spans) - max(start for start, _ in spans)
    shortest = min(end - start for start, end in spans)
    if overlap < max(8, shortest / 3):
        raise UncertainMotion("各机位对齐后的共同动作过短，请逐路选择同一人、同一时刻和可见的关节。")


def check_cycles(trace, offset, witnesses):
    """Reject conflicting timing triangles, never invent a weighted offset.

    For rounded frame shifts, round(b-a) differs from round(b) - round(a)
    by at most one. A third view may have no usable direct estimate at all.
    That is missing evidence, not an independent zero-lag measurement.
    """
    for previous, prior in witnesses:
        try:
            direct, *_ = motion_lag(previous, trace, min(len(previous), len(trace))//2)
        except UncertainMotion:
            continue
        if abs(direct - (offset-prior)) > 1:
            raise UncertainMotion("不同机位的动作时差不一致，请逐路确认同一人和同一次动作。")


@contextmanager
def manual_selection(configs):
    """Install the chosen landmarks *before* 0.10.51 computes its column indices.

    Upstream select_person otherwise runs too late to change kpt_id_in_df.
    Each selection is tied to one trial in the isolated CLI process.
    """
    active = [c for c in configs if c.get("synchronization", {}).get("synchronization_gui", True)]
    import Pose2Sim.synchronization as engine

    selections = {}
    saved = []
    original_sync = engine.synchronize_cams_all
    plots = True
    spans = []
    witnesses = []
    common_search = False

    def select(config, reason=""):
        req = request_for(config)
        req["reason"] = reason
        reply = ask(req)
        validate_response(req, reply)
        selections[Path(req["project_dir"])] = req, reply
        params = config.setdefault("synchronization", {})
        saved.append((params, params.copy()))
        params.update(keypoints_to_consider=reply["selected"], approx_time_maxspeed="auto", synchronization_gui=True)

    def choose(videos, cameras, json_files, search, pose_dir, folders, keys, selected, radius, fps):
        req, reply = selections[Path(pose_dir).resolve().parent]
        if list(cameras) != req["cameras"] or fps != req["fps"] or set(selected) != set(reply["selected"]):
            raise ValueError("机位、同步点或帧率发生变化，请重新确认。")
        # Pose2Sim converts back using int(fps * time). Keep the same zero-based frame.
        centers = [math.nextafter(n / fps, math.inf) for n in reply["frames"]]
        return reply["people"], reply["selected"], centers, reply["radii"]

    original = engine.select_person
    original_lag = engine.time_lagged_cross_corr

    def checked_lag(camx, camy, lag_range, show=True, ref_cam_name="0", cam_name="1"):
        offset, peak, lags, corr = motion_lag(camx, camy, lag_range)
        if common_search:
            if not spans:
                spans.append((0, len(camx)))
            spans.append((-offset, len(camy) - offset))
            check_joint_support(spans)
            check_cycles(camy, offset, witnesses)
            witnesses.append((camy, offset))
        fig = None
        if show or plots:
            from matplotlib import pyplot as plt
            fig, (signals, scores) = plt.subplots(2, 1, num="MotionLab sync", clear=True)
            signals.plot(camx, label=ref_cam_name)
            signals.plot(camy, label=cam_name)
            signals.legend()
            scores.plot(-lags, corr)
            scores.axvline(offset, color="red", label=f"{offset} frames, r={peak:.3f}")
            scores.set(xlabel="Offset (frames)", ylabel="Pearson r")
            scores.legend()
            fig.tight_layout()
            if show:
                plt.show()
        return offset, peak, fig

    def run(config_dict):
        nonlocal plots, common_search
        params = config_dict.get("synchronization", {})
        plots = params.get("save_sync_plots", True)
        spans.clear()
        witnesses.clear()
        # Different user-selected search centres already contain a relative
        # shift. The raw correlation lag alone is not a global frame number.
        common_search = (not params.get("synchronization_gui", True)
                         and params.get("approx_time_maxspeed", "auto") == "auto")
        try:
            return original_sync(config_dict)
        except UncertainMotion as exc:
            # 0.10.51 computes offsets for all cameras before publishing the
            # aligned JSON files. Retry once, in this trial, with explicit ROI.
            if params.get("synchronization_gui", True) or os.environ.get("MOTIONLAB_SYNC_UI") != "1":
                raise
            select(config_dict, str(exc))
            common_search = False
            return original_sync(config_dict)

    try:
        for config in active:
            select(config)
        engine.select_person = choose
        engine.time_lagged_cross_corr = checked_lag
        engine.synchronize_cams_all = run
        yield
        for root, (req, reply) in selections.items():
            folder = root / "pose-sync"
            if folder.is_dir():
                record = dict(cameras=req["cameras"], fps=req["fps"], confidence=req["confidence"], **reply)
                (folder / "motionlab_selection.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    finally:
        engine.select_person = original
        engine.time_lagged_cross_corr = original_lag
        engine.synchronize_cams_all = original_sync
        for params, before in saved:
            params.clear()
            params.update(before)
