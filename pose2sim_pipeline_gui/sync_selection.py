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


@contextmanager
def manual_selection(configs):
    """Install the chosen landmarks *before* 0.10.51 computes its column indices.

    Upstream select_person otherwise runs too late to change kpt_id_in_df.
    Each selection is tied to one trial in the isolated CLI process.
    """
    active = [c for c in configs if c.get("synchronization", {}).get("synchronization_gui", True)]
    if not active:
        yield
        return
    import Pose2Sim.synchronization as engine

    selections = {}
    saved = []
    for config in active:
        params = config.setdefault("synchronization", {})
        req = request_for(config)
        reply = ask(req)
        validate_response(req, reply)
        selections[Path(req["project_dir"])] = req, reply

    def choose(videos, cameras, json_files, search, pose_dir, folders, keys, selected, radius, fps):
        req, reply = selections[Path(pose_dir).resolve().parent]
        if list(cameras) != req["cameras"] or fps != req["fps"] or set(selected) != set(reply["selected"]):
            raise ValueError("机位、同步点或帧率发生变化，请重新确认。")
        # Pose2Sim converts back using int(fps * time). Keep the same zero-based frame.
        centers = [math.nextafter(n / fps, math.inf) for n in reply["frames"]]
        return reply["people"], reply["selected"], centers, reply["radii"]

    original = engine.select_person
    original_lag = engine.time_lagged_cross_corr

    def checked_lag(*args, **kwargs):
        result = original_lag(*args, **kwargs)
        # 0.10.51 uses a zero offset and no figure when all correlations
        # are undefined. A constant or missing signal cannot establish sync.
        if result[2] is None or not math.isfinite(result[1]):
            raise ValueError("同步关节没有足够的共同运动，请改选可见关节和动作时刻。")
        return result

    try:
        for config in active:
            _, reply = selections[Path(config["project"]["project_dir"]).resolve()]
            params = config["synchronization"]
            saved.append((params, params.copy()))
            params.update(keypoints_to_consider=reply["selected"], approx_time_maxspeed="auto")
        engine.select_person = choose
        engine.time_lagged_cross_corr = checked_lag
        yield
        for root, (req, reply) in selections.items():
            folder = root / "pose-sync"
            if folder.is_dir():
                record = dict(cameras=req["cameras"], fps=req["fps"], confidence=req["confidence"], **reply)
                (folder / "motionlab_selection.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    finally:
        engine.select_person = original
        engine.time_lagged_cross_corr = original_lag
        for params, before in saved:
            params.clear()
            params.update(before)
