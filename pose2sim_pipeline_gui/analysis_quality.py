"""Motion-specific checks. Missing observations are not replaced with zeros."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .live_sources import read_trc
from .mot import angle_columns, read_mot
from .report_metrics import marker_fit


def _hashes(trial):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((trial / "kinematics").glob("*.mot"))}


def _segments(path):
    metrics = {}
    count = 0
    for row in read_trc(path):
        count += 1
        points = row.trajectory
        for side in ("L", "R"):
            for a, b in (("Hip", "Knee"), ("Knee", "Ankle"), ("Shoulder", "Elbow"), ("Elbow", "Wrist")):
                if side+a in points and side+b in points:
                    length = np.linalg.norm(np.subtract(points[side+a], points[side+b]))
                    if length > 0:
                        metrics.setdefault(side+a+"-"+b, []).append(length)
    return {key: {"frames": count, "finite": len(v), "median_m": float(np.median(v)),
                  "relative_span": float(np.ptp(np.percentile(v, [5, 95])) / np.median(v))}
            for key, v in metrics.items()}


def audit_trial(trial):
    """Run on the private working copy before publishing. No anatomical accuracy claims."""
    trial = Path(trial)
    folder = trial / "kinematics"
    if not folder.is_dir():
        return
    motions = {}
    for file in sorted(folder.glob("*.mot")):
        data = read_mot(file).frame
        times = data["time"].to_numpy(float)
        angles = angle_columns(data)
        if (not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0) or not angles
                or not np.isfinite(data[angles].to_numpy(float)).any()):
            raise ValueError(f"{file.name} 没有可用的关节角度，或逆运动学时间不连续。请核对三维轨迹。")
        motions[file.name] = dict(frames=len(times), fit_cm=marker_fit(file, times),
                                  missing=int((~np.isfinite(data[angles].to_numpy(float))).sum()))
    if not motions:
        return
    trajectories = {}
    for path in sorted((trial / "pose-3d").glob("*.trc")):
        if any(s in path.stem for s in ("_filt_", "_LSTM", "_scaling")):
            continue
        trajectories[path.name] = _segments(path)
    textfile = trial / "logs.txt"
    text = textfile.read_text(encoding="utf-8", errors="replace") if textfile.exists() else ""
    chunks = text.split("--> Mean reprojection error for all points")
    recent = chunks[-2] if len(chunks) > 1 else text
    points = re.findall(r"Mean reprojection error for ([LR](?:Knee|Hip|Ankle|Shoulder|Elbow|Wrist)) is ([0-9.]+) px", recent)
    log_ranges = re.findall(r"Frames? ([0-9, to]+) (?:were|was) interpolated", recent)
    report = dict(version=1, files=_hashes(trial), motion=motions, segments=trajectories,
                  joint_residual_px={k: float(v) for k, v in points},
                  interpolated_ranges=log_ranges)
    (folder / "motionlab_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _label(key):
    region = key[1:].partition("-")[0]
    a = {"Hip":"大腿", "Knee":"小腿", "Shoulder":"上臂", "Elbow":"前臂"} if "-" in key else {
        "Hip":"髋关节", "Knee":"膝关节", "Ankle":"踝关节", "Shoulder":"肩关节",
        "Elbow":"肘关节", "Wrist":"腕关节"}
    return ("左侧" if key.startswith("L") else "右侧") + a.get(region, region)


def diagnostics(trial):
    folder = trial / "kinematics"
    file = folder / "motionlab_quality.json"
    if not file.exists():
        return
    report = json.loads(file.read_text(encoding="utf-8"))
    if report["files"] != _hashes(trial):
        yield ("逆运动学", "记录对应", "运动文件已变动", 3, "重新分析后再比较。")
        return
    timing = trial / "source/analysis_time.json"
    if timing.exists():
        data = json.loads(timing.read_text(encoding="utf-8"))
        count, n = data["complete"], data["frames"]
        spread = data["spread_p95_ms"]
        if data["method"] != "playback":
            yield ("同步", "共同画面", f"{count} / {n} 帧，时差 P95 为 {spread:.1f} ms",
                   2 if count < n or data["method"] == "event_offset" else 1,
                   "时差按所选时间轴计算，无法据此确定相机实际曝光时差。")
    points = report["joint_residual_px"]
    if points:
        key = max(points, key=points.get)
        yield ("三维重建", "关节平均重投影误差最大值", f"{_label(key)} {points[key]:g} px",
               3 if points[key] > 15 else 2 if points[key] > 8 else 1, "逐机位核对该关节的遮挡与识别。")
    intervals = sum(len(v.split(",")) for v in report["interpolated_ranges"])
    if intervals:
        yield ("缺失/插值", "日志记录的插补", f"按标记点累计 {intervals} 段", 2, "核对动作峰值是否经过插补。")
    segments = [(v["relative_span"], k) for group in report["segments"].values() for k, v in group.items()
                if v["finite"] >= 10]
    if segments:
        value, key = max(segments)
        yield ("三维重建", "体段长度波动最大值", f"{_label(key)} {100*value:.1f}%",
               3 if value > .25 else 2 if value > .1 else 1,
               "按滤波前轨迹的第 95 与第 5 百分位之差除以中位数。波动大时复核遮挡与标定。")
    if any(m["missing"] for m in report["motion"].values()):
        yield ("逆运动学", "关节角度", "有缺失值", 2, "检查无效时段，避免解释跨缺口的峰值。")
    if not any(m["fit_cm"] for m in report["motion"].values()):
        yield ("逆运动学", "标记拟合", "缺少唯一匹配记录", 2, "核对模型对应关系、标记误差文件和时间轴。")
    settings = folder / "motionlab_analysis.json"
    if settings.exists():
        for warning in json.loads(settings.read_text(encoding="utf-8")).get("warnings", []):
            yield ("逆运动学", "实际计算", warning, 2, "核对本次采用的设置。")
