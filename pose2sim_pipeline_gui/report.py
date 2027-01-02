from __future__ import annotations

import html
import hashlib
import tempfile
import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import numpy as np

from .joint_metadata import metadata_for
from .lab_metrics import paired_model
from .live_sources import pairing_warnings
from .report_metrics import marker_fit, summarize, rom_difference
from .report_space import origin_series
from .report_subframe import AlignmentRecord, alignment_record
from .mot import angle_columns, read_mot
from .paths import assert_under_workspace
from .results_export import export_pose2sim_outputs


@dataclass(frozen=True)
class QualityDiagnostic:
    confidence: str
    summary: str
    sections: dict[str, list[str]]
    table: pd.DataFrame
    alignment: AlignmentRecord | None = None


@dataclass(frozen=True)
class ReportVideo:
    source: Path
    media_name: str
    label: str
    source_type: str
    note: str = ""


def _numbers_from_brackets(text: str) -> list[float]:
    match = re.search(r"\[([^\]]+)\]", text)
    if not match:
        return []
    return [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", match.group(1))]


def _score_label(scores: list[int]) -> str:
    if not scores:
        return "未知"
    worst = max(scores)
    if worst >= 3:
        return "低"
    if worst == 2:
        return "中"
    return "高"


def _score_grade(score: int) -> str:
    if score <= 1:
        return "正常"
    if score == 2:
        return "谨慎"
    return "低可信"


def _add_quality_check(
    *,
    sections: dict[str, list[str]],
    rows: list[dict[str, str | float]],
    risk_scores: list[int],
    category: str,
    metric: str,
    current: str,
    good_range: str,
    caution_range: str,
    score: int,
    explanation: str,
    suggestion: str,
) -> None:
    grade = _score_grade(score)
    line = (
        f"{metric}：当前值 {current}；合理区间：{good_range}；谨慎区间：{caution_range}；"
        f"判定：{grade}。{explanation} 建议：{suggestion}"
    )
    sections.setdefault(category, []).append(line)
    rows.append(
        {
            "类别": category,
            "指标": metric,
            "当前值": current,
            "合理区间": good_range,
            "谨慎区间": caution_range,
            "等级": grade,
            "解释": explanation,
            "建议": suggestion,
        }
    )
    risk_scores.append(score)


def _parse_quality_diagnostics(project_dir: Path, *, selected: Path | None = None) -> QualityDiagnostic:
    sections: dict[str, list[str]] = {
        "校准": [],
        "同步": [],
        "人物匹配": [],
        "三维重建": [],
        "逆运动学": [],
        "缺失/插值": [],
        "OpenSim 查看": [],
        "解释建议": [],
    }
    rows: list[dict[str, str | float]] = []
    risk_scores: list[int] = []
    log_path = project_dir / "logs.txt"
    if log_path.exists():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        calibration_log = text.rsplit("Camera calibration", 1)[-1]
        if ("Intrinsic parameters will be estimated with extrinsics" in calibration_log
                or "Missing intrinsics for some cameras" in calibration_log):
            _add_quality_check(
                sections=sections, rows=rows, risk_scores=risk_scores, category="校准", metric="内参来源",
                current="全部或部分机位改由外参点估算内参", good_range="各机位均有实测内参",
                caution_range="存在估算内参", score=2,
                explanation="外参点估算依赖镜头和画面中心等假设，不能视为棋盘格校准成功。",
                suggestion="检查内参视频、板型和方格尺寸，重新导入清晰的棋盘格视频后再校准。",
            )
        sparse = re.findall(r"Corners were detected only on (\d+) images for camera ([^\r\n]+?)\. Calibration",
                            calibration_log)
        if sparse:
            _add_quality_check(
                sections=sections, rows=rows, risk_scores=risk_scores, category="校准", metric="内参有效图片数",
                current="、".join(f"{cam}：{count} 张" for count, cam in sparse),
                good_range="每机位至少 10 张", caution_range="少于 10 张", score=2,
                explanation="检测到棋盘格的图片较少，内参可能不稳定。",
                suggestion="补拍不同位置、角度和距离的棋盘格，并重新导入全部机位的内参视频。",
            )
        intrinsics_matches = [float(value) for value in re.findall(r"Intrinsics error:\s*([0-9.]+)\s*px", calibration_log)]
        if intrinsics_matches:
            max_value = max(intrinsics_matches)
            score = 1 if max_value <= 0.5 else 2 if max_value <= 1.0 else 3
            _add_quality_check(
                sections=sections,
                rows=rows,
                risk_scores=risk_scores,
                category="校准",
                metric="内参 RMS",
                current=", ".join(f"{value:.3g} px" for value in intrinsics_matches),
                good_range="≤0.5 px",
                caution_range="0.5-1.0 px",
                score=score,
                explanation="内参描述镜头畸变和焦距，误差越低越有利于后续三维重建。",
                suggestion="若超过 1.0 px，重新录制清晰、不同位置和不同角度的棋盘格内参视频。",
            )

        residual_matches = re.findall(
            r"Residual \(RMS\) calibration errors.*?\[([^\]]+)\]\s*px.*?corresponds to\s*\[([^\]]+)\]\s*mm",
            calibration_log,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if residual_matches:
            px_values = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", residual_matches[-1][0])]
            mm_values = [float(value) for value in re.findall(r"-?\d+(?:\.\d+)?", residual_matches[-1][1])]
            if px_values:
                max_px = max(px_values)
                max_mm = max(mm_values) if mm_values else float("inf")
                score = 1 if max_px <= 5 or max_mm <= 15 else 2 if max_px <= 15 or max_mm <= 30 else 3
                current = ", ".join(f"{value:.3g} px" for value in px_values)
                if mm_values:
                    current += "；" + ", ".join(f"{value:.3g} mm" for value in mm_values)
                _add_quality_check(
                    sections=sections,
                    rows=rows,
                    risk_scores=risk_scores,
                    category="校准",
                    metric="外参残差（日志值）",
                    current=current,
                    good_range="≤5 px 或 ≤15 mm",
                    caution_range="5-15 px 或 15-30 mm",
                    score=score,
                    explanation="数值沿用标定日志，历史版本的汇总方式可能不同。",
                    suggestion="点集中在小棋盘格或画面边缘时，优先改用分布更大的场景点，或使用更大棋盘格并让其覆盖更多运动空间。",
                )
        else:
            residual_line_matches = re.findall(r"Residual \(RMS\) calibration errors.*", calibration_log, flags=re.IGNORECASE)
            if residual_line_matches:
                values = _numbers_from_brackets(residual_line_matches[-1])
                if values:
                    max_value = max(values)
                    score = 1 if max_value <= 5 else 2 if max_value <= 15 else 3
                    _add_quality_check(
                        sections=sections,
                        rows=rows,
                        risk_scores=risk_scores,
                        category="校准",
                        metric="外参残差（日志值）",
                        current=", ".join(f"{value:.3g} px" for value in values),
                        good_range="≤5 px 或 ≤15 mm",
                        caution_range="5-15 px 或 15-30 mm",
                        score=score,
                        explanation="数值沿用标定日志，历史版本的汇总方式可能不同。",
                        suggestion="检查棋盘格/场景点是否清晰、分布是否充分，必要时重做外参。",
                    )

        sync_matches = re.findall(r"Camera .*? correlation [0-9.]+", text, flags=re.IGNORECASE)
        if sync_matches:
            correlations: list[float] = []
            offsets: list[str] = []
            for line in sync_matches[-8:]:
                corr_match = re.search(r"correlation ([0-9]+(?:\.[0-9]+)?)", line, flags=re.IGNORECASE)
                offset_match = re.search(r": ([+-]?\d+) frames offset", line, flags=re.IGNORECASE)
                if corr_match:
                    correlations.append(float(corr_match.group(1)))
                if offset_match:
                    offsets.append(offset_match.group(1))
            if correlations:
                min_corr = min(correlations)
                score = 1 if min_corr >= 0.8 else 2 if min_corr >= 0.5 else 3
                msg = f"同步相关系数范围 {min(correlations):.2f}-{max(correlations):.2f}，帧偏移约为 {', '.join(offsets) if offsets else '未解析'} 帧。"
                _add_quality_check(
                    sections=sections,
                    rows=rows,
                    risk_scores=risk_scores,
                    category="同步",
                    metric="相关系数/帧偏移",
                    current=msg,
                    good_range="相关系数 ≥0.8",
                    caution_range="相关系数 0.5-0.8",
                    score=score,
                    explanation="相关系数越高，说明不同机位识别到的同步动作越一致。",
                    suggestion="相关系数偏低时，录制更明显的同步动作，或在分析页选择同步人员和关键点。",
                )

        association_matches = re.findall(
            r"Mean reprojection error for (.*?) point on all frames is ([0-9.]+) px.*?corresponds to ([0-9.]+) mm",
            text,
            flags=re.IGNORECASE,
        )
        if association_matches:
            keypoint, px_text, mm_text = association_matches[-1]
            px = float(px_text)
            mm = float(mm_text)
            score = 1 if px <= 20 else 2 if px <= 35 else 3
            _add_quality_check(
                sections=sections,
                rows=rows,
                risk_scores=risk_scores,
                category="人物匹配",
                metric=f"{keypoint} 单人关联误差",
                current=f"{px:.2f} px / {mm:.1f} mm",
                good_range="≤20 px",
                caution_range="20-35 px",
                score=score,
                explanation="单人模式仍需要确认每个机位跟踪的是同一个人，同一关键点重投影误差越低越可靠。",
                suggestion="误差偏高时，换更稳定的跟踪参考点，减少遮挡，或在分析页核对同步人员。",
            )

        reprojection_summary = re.findall(
            r"Mean reprojection error for all points.*? is ([0-9.]+) px.*?(?:corresponds to|~) ([0-9.]+) (mm|m)",
            text,
            flags=re.IGNORECASE,
        )
        if reprojection_summary:
            px_text, distance_text, distance_unit = reprojection_summary[-1]
            px = float(px_text)
            distance = float(distance_text)
            score = 1 if px <= 8 else 2 if px <= 15 else 3
            _add_quality_check(
                sections=sections,
                rows=rows,
                risk_scores=risk_scores,
                category="三维重建",
                metric="平均重投影误差",
                current=f"{px:.2f} px / {distance:.3g} {distance_unit}",
                good_range="≤8 px",
                caution_range="8-15 px",
                score=score,
                explanation="重投影误差反映二维关键点和多视角几何的一致性。折算距离不能直接代表真实空间误差。",
                suggestion="误差偏高时，优先检查外参、相机顺序、遮挡和关键点识别质量。",
            )
        excluded_matches = re.findall(r"In average, ([0-9.]+) cameras had to be excluded", text, flags=re.IGNORECASE)
        if excluded_matches:
            excluded = float(excluded_matches[-1])
            score = 1 if excluded <= 0.2 else 2 if excluded <= 0.8 else 3
            _add_quality_check(
                sections=sections,
                rows=rows,
                risk_scores=risk_scores,
                category="三维重建",
                metric="平均排除相机数",
                current=f"{excluded:.2f} 台/帧",
                good_range="≤0.2 台/帧",
                caution_range="0.2-0.8 台/帧",
                score=score,
                explanation="排除相机越多，说明某些机位关键点质量或几何一致性越不稳定。",
                suggestion="排除偏多时，检查被排除机位的遮挡、曝光、相机顺序和标定。",
            )

        # Keep upstream long gaps visible even if later filling produced finite angles.
        chunks = re.split(r"--> Mean reprojection error for all points", text)
        recent = chunks[-2] if len(chunks) > 1 else text
        gaps = re.findall(r"Frames? ([0-9, to]+) (?:were|was) not interpolated", recent)
        if gaps:
            spans = [span.strip() for group in gaps for span in group.split(",")]
            _add_quality_check(sections=sections, rows=rows, risk_scores=risk_scores,
                category="三维重建", metric="未插值区段", current=f"按标记点累计 {len(spans)} 段",
                good_range="无", caution_range="存在长缺口", score=2,
                explanation="日志记录了未插值的区段。后续填充值仍可能出现在运动文件中。",
                suggestion="结合原片和三维轨迹，复核长时间静止和突变附近的角度及速度。")

    from .analysis_quality import diagnostics
    try:
        for category, metric, current, score, advice in diagnostics(project_dir, include_fit=False):
            _add_quality_check(
                sections=sections, rows=rows, risk_scores=risk_scores, category=category, metric=metric,
                current=current, good_range="见试次记录", caution_range="结合动作与采集条件复核", score=score,
                explanation="用于筛查本次数据质量。", suggestion=advice,
            )
    except (OSError, ValueError, KeyError, TypeError):
        _add_quality_check(
            sections=sections, rows=rows, risk_scores=risk_scores, category="逆运动学", metric="质量核对",
            current="记录不完整", good_range="文件与试次一致", caution_range="待复核", score=2,
            explanation="无法完整读取试次质量记录。", suggestion="请核对本次分析文件。",
        )
    motions = [selected] if selected else sorted((project_dir / "kinematics").glob("*.mot"))
    unmatched = []
    for motion in motions:
        try:
            times = read_mot(motion).frame["time"].to_numpy(float)
            fit = marker_fit(motion, times)
        except (OSError, TypeError, KeyError, ValueError):
            fit = None
        if fit is None:
            unmatched.append(motion.name)
        else:
            mean_rms, max_err = fit
            score = 3 if mean_rms > 4 else 2 if mean_rms > 2 or max_err > 4 else 1
            _add_quality_check(
                sections=sections,
                rows=rows,
                risk_scores=risk_scores,
                category="逆运动学",
                metric="IK 标记拟合 · " + motion.name,
                current=f"平均 RMS {mean_rms:.2f} cm，最大值 {max_err:.2f} cm",
                good_range="平均 RMS ≤2 cm 且最大值 ≤4 cm",
                caution_range="平均 RMS 超过 2 cm 或最大值超过 4 cm",
                score=score,
                explanation="模型标记与三维标记间的拟合距离，参考范围依动作和模型而异。",
                suggestion="结合视频复核遮挡与关键点，核查模型缩放和实测身高。",
            )

    if unmatched:
        _add_quality_check(
            sections=sections, rows=rows, risk_scores=risk_scores, category="逆运动学", metric="标记拟合",
            current="无法对应　" + "、".join(unmatched), score=2,
            good_range="运动文件与误差记录唯一对应", caution_range="记录缺失、已过期或时间轴不符",
            explanation="未找到与这些运动文件唯一对应的有效误差记录。",
            suggestion="核对人物、误差文件和逐帧时间，必要时重新运行逆运动学。")

    trc_files = sorted((project_dir / "pose-3d").glob("*.trc"))
    for trc_file in trc_files[:3]:
        text = trc_file.read_text(encoding="utf-8", errors="replace")
        nan_count = text.lower().count("nan")
        if nan_count:
            _add_quality_check(
                sections=sections,
                rows=rows,
                risk_scores=risk_scores,
                category="缺失/插值",
                metric="TRC 缺失值",
                current=f"{nan_count} 个 NaN",
                good_range="0 个 NaN",
                caution_range="少量、非关键时段 NaN",
                score=2,
                explanation="NaN 表示部分关键点在部分帧没有可用三维坐标。",
                suggestion="如果 NaN 集中在动作峰值附近，相关关节角峰值需要谨慎解释。",
            )

    confidence = _score_label(risk_scores)
    if confidence == "高":
        summary = "综合置信度：高。当前可解析指标整体较稳定，适合查看关节活动度趋势和主要峰值。"
    elif confidence == "中":
        summary = "综合置信度：中。结果可用于动作趋势分析，但小幅差异和快速峰值需要结合视频与完整诊断谨慎解释。"
    elif confidence == "低":
        summary = "综合置信度：低。建议优先检查校准、同步、遮挡和关键点识别后再解释关节角。"
    else:
        summary = "综合置信度：未知。未解析到足够质量指标，请同时查看 Pose2Sim 原始日志、叠加视频和 OpenSim 输出。"

    sections["OpenSim 查看"].append(
        "查看 OpenSim 动画时，先打开 kinematics 目录下的 .osim 模型，再在 OpenSim 中加载同名 .mot 文件。"
        "如果没有骨架外观，请确认 kinematics/Geometry 目录已随输出一起复制。"
    )
    sections["OpenSim 查看"].append(
        "模型失真通常不是 .mot 文件缺失导致，更常见原因是外参覆盖不足、IK marker error 偏高、遮挡、相机视角太少或身高/尺度输入不准。"
    )
    sections["解释建议"].append(
        "叠加检测视频里的 2D 骨架稳定，不等于三维结果和 OpenSim 动作可信；"
        "应分别核查标定、同步和标记拟合的误差来源。"
    )
    sections["解释建议"].append("本报告只解释数据质量和关节活动度趋势，不构成医学诊断或康复处方。")
    if not rows:
        rows.append(
            {
                "类别": "诊断",
                "指标": "未解析",
                "当前值": "未知",
                "合理区间": "未知",
                "谨慎区间": "未知",
                "等级": "未知",
                "解释": "未解析到可用的质量指标。",
                "建议": "查看 Pose2Sim 原始日志、叠加视频和 OpenSim 输出。",
            }
        )
    alignment = alignment_record(project_dir)
    if alignment:
        # Provenance is descriptive. It must not change the quality grade.
        rows[:0] = [{"类别": "同步", "指标": title, "当前值": value, "解释": detail, "建议": "",
                     "等级": "未知", "合理区间": "", "谨慎区间": ""}
                    for title, value, detail in alignment.quality_rows()]
    return QualityDiagnostic(confidence=confidence, summary=summary, sections=sections,
                             table=pd.DataFrame(rows), alignment=alignment)


def _select_report_video_sources(project_dir: Path) -> list[ReportVideo]:
    overlay_videos = sorted((project_dir / "pose").glob("*_pose.mp4"))
    if overlay_videos:
        return [
            ReportVideo(
                source=path,
                media_name=path.name,
                label=path.stem.replace("_pose", ""),
                source_type="叠加检测视频",
            )
            for path in overlay_videos
        ]
    return [
        ReportVideo(source=path, media_name=path.name, label=path.stem, source_type="规范化原始视频")
        for path in sorted((project_dir / "videos").glob("*.mp4"))
    ]


def _is_browser_compatible_video(path: Path) -> bool | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    result = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout or "{}")
    except json.JSONDecodeError:
        return None
    stream = (data.get("streams") or [{}])[0]
    return stream.get("codec_name") == "h264" and stream.get("pix_fmt") == "yuv420p"


def _transcode_video_for_browser(source: Path, target: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    temp_target = target.with_name(f"{target.stem}.tmp{target.suffix}")
    temp_target.unlink(missing_ok=True)
    result = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(temp_target),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0 or not temp_target.exists():
        temp_target.unlink(missing_ok=True)
        return False
    target.unlink(missing_ok=True)
    temp_target.replace(target)
    return True


def _copy_report_videos(project_dir: Path, media_dir: Path) -> list[ReportVideo]:
    media_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[ReportVideo] = []
    for video in _select_report_video_sources(project_dir):
        target = media_dir / video.media_name
        compatible = _is_browser_compatible_video(video.source)
        source_type = video.source_type
        note = ""
        if compatible is False:
            if _transcode_video_for_browser(video.source, target):
                source_type = f"{source_type}，已转为浏览器兼容视频"
            else:
                shutil.copy2(video.source, target)
                note = "未能转为 H.264，若浏览器无法播放，请用播放器打开 media 文件。"
        else:
            shutil.copy2(video.source, target)
            if compatible is None:
                note = "未能确认浏览器兼容性。"
        outputs.append(
            ReportVideo(
                source=target,
                media_name=target.name,
                label=video.label,
                source_type=source_type,
                note=note,
            )
        )
    return outputs


def _mot_label(path: Path, index: int, total: int) -> str:
    match = re.search(r"(?:^|[_-])(P\d+|person\d+)(?:$|[_-])", path.stem, re.IGNORECASE)
    return match[1].upper().replace("PERSON", "人员 ") if match else path.stem


def _summary_export(mot, analysis, label):
    """Keep plot gaps as JSON null and use original sample times for all events."""
    def samples(a):
        return np.where(np.isfinite(a), a, None).tolist()

    axes, rows, definitions = [], [], []
    for key, c in analysis.channels.items():
        meta = metadata_for(key)
        name = meta.zh if meta.supported else c.axis.title
        definition = {
            "指标": name, "OpenSim列名": key, "运动平面": meta.plane if meta.supported else "按模型定义",
            "0°/中立位": meta.neutral if meta.supported else "按模型定义",
            "数值方向": c.axis.detail, "计算定义": meta.definition if meta.supported else "模型旋转坐标",
            "解释边界": "模型约束坐标，不能按独立测量值解释。" if c.axis.constrained
            else "模型估计值，受标定、同步、点位及缩放影响。",
        }
        definitions.append(definition)
        t = analysis.times
        avg = float(np.nanmean(c.degrees)) if not c.wrap else None
        peak = None if c.peak is None else abs(c.speed[c.peak])
        rows.append({
            "指标": name, "OpenSim列名": key, "区域": c.axis.group,
            "最小值(°)": c.degrees[c.low], "最小值时刻(s)": t[c.low],
            "最大值(°)": c.degrees[c.high], "最大值时刻(s)": t[c.high],
            "平均值(°)": avg, "活动范围ROM(°)": c.rom, "峰值角速率(°/s)": peak,
            "峰值时刻(s)": t[c.peak] if c.peak is not None else None,
            "有效帧": c.count, "总帧数": len(t), "角度跨界": "是" if c.wrap else "否",
        })
        axes.append(dict(key=key, name=name, group=c.axis.group, side=c.side, other=c.opposite,
                         angle=samples(c.degrees), speed=samples(c.speed), rom=c.rom, mean=avg,
                         peak=c.peak, low=c.low, high=c.high, count=c.count, wrap=c.wrap,
                         constrained=c.axis.constrained, definition=definition))
    pairs = [{"指标": l.axis.title.removeprefix("左"), "左侧 ROM (°)": l.rom, "右侧 ROM (°)": r.rom,
              "绝对差 (°)": rom_difference(l, r), "左列": l.key, "右列": r.key}
             for l, r in analysis.pairs]
    model = paired_model(mot.path)
    return dict(label=label, file=mot.path.name, space=origin_series(mot), model=model.name if model else None,
                times=analysis.times.tolist(), gaps=analysis.gaps, coverage=analysis.coverage,
                duration=analysis.duration, fit=analysis.fit, axes=axes, pairs=pairs), rows, definitions


def _linked_force(trial, motion, settings):
    """Build one sample set for HTML and Excel. Keep source timestamps and gap boundaries."""
    if settings is False or (settings is None and not (trial / "forcepose/settings.json").is_file()):
        return None
    from .lab_force import force_payload, load_force

    series = load_force(trial, settings, motion=motion)
    if series is None or not series.linked:
        return None
    ranges = [np.arange(lo, hi) for lo, hi in series.linked_slices if lo < hi]
    if not ranges:
        return None
    rows = np.concatenate(ranges)
    starts = np.cumsum([0, *(len(r) for r in ranges[:-1])]).tolist()
    return force_payload(series.settings.camera, series.settings.mass_kg, series.times[rows],
                         series.newtons[rows], series.per_kg[rows], series.segments[rows],
                         series.source_frames[rows], series.edge[rows], starts, series.intervals)


def _write_force_sheets(sheet, data):
    from .lab_force import CHANNELS, force_summary, total_columns

    sheet("地面反作用力估算", pd.DataFrame(force_summary(data)))
    spans = np.zeros(len(data["times"]), dtype=int)
    spans[data["starts"]] = 1
    table = {"时间 (s)": data["times"], "联动段": spans.cumsum(), "受力片段": data["segments"],
             "源帧位置": data["source_frames"], "窗口含补帧": ["是" if value else "否" for value in data["edge"]]}
    for key, unit in (("newtons", "N"), ("per_kg", "N/kg")):
        for column, values in zip(CHANNELS, np.asarray(data[key]).T):
            table[f"{column} ({unit})"] = values
    table.update(total_columns(data))
    sheet("受力明细", pd.DataFrame(table))


def _write_sheets(writer, analysis, data, stats, definitions, prefix):
    def sheet(name, frame):
        frame.to_excel(writer, sheet_name=prefix + name, index=False, freeze_panes=(1, 1))

    sheet("统计摘要", pd.DataFrame(stats))
    sheet("双侧对照", pd.DataFrame(data["pairs"], columns=["指标", "左侧 ROM (°)", "右侧 ROM (°)", "绝对差 (°)", "左列", "右列"]))
    for field, title in (("degrees", "逐帧关节活动度"), ("speed", "逐帧角速度(°每秒)")):
        names = {row["指标"]: getattr(c, field) for row, c in zip(stats, analysis.channels.values())}
        sheet(title, pd.DataFrame({"time": analysis.times, **names}))
    if data["space"]:
        space = data["space"]
        sheet("骨盆原点", pd.DataFrame({"time": analysis.times,
            "X (m)": space["x"], "Y (m)": space["y"], "Z (m)": space["z"],
            "相对段起点位移 (m)": space["displacement"], "速率 (m/s)": space["speed"]}))
    if data.get("force"):
        _write_force_sheets(sheet, data["force"])
    if data.get("muscles"):
        from .report_muscles import muscle_sheets
        for title, values in muscle_sheets(data):
            sheet(title, values)
    sheet("指标定义", pd.DataFrame(definitions))


def _format_workbook(workbook):
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    from unicodedata import east_asian_width

    for ws in workbook:
        ws.sheet_view.showGridLines = False
        ws.auto_filter.ref = ws.dimensions
        ws.row_dimensions[1].height = 28
        wide = ws.title.endswith(("指标定义", "质量诊断", "记录说明"))
        for j, cell in enumerate(ws[1], 1):
            cell.font = Font(name="Microsoft YaHei", color="FFFFFF", bold=True, size=10)
            cell.fill = PatternFill("solid", fgColor="323632")
            size = sum(2 if east_asian_width(s) in "WF" else 1 for s in str(cell.value))
            ws.column_dimensions[get_column_letter(j)].width = max(
                size + 5, 44 if wide and j > 1 else 27 if j <= 2 else 15
            )
        # Large raw sheets retain full precision without per-cell formatting passes.
        for row in ws.iter_rows(min_row=2):
            if wide:
                ws.row_dimensions[row[0].row].height = 65
            for cell in row:
                if cell.data_type == "f":
                    cell.data_type = "s"
                if wide:
                    cell.alignment = Alignment(wrap_text=True, vertical="center")
                if isinstance(cell.value, float):
                    cell.number_format = "0.000"


def generate_reports(project_dir: Path, output_dir: Path, *, selected: Path | None = None, focus=None,
                     only=None, force_settings=None, muscle_data=None, muscle_focus=None) -> tuple[Path, Path]:
    """An explicit muscle request accepts a loaded record, its future, or True to compute."""
    assert_under_workspace(project_dir)
    assert_under_workspace(output_dir)
    mot_files = sorted((project_dir / "kinematics").glob("*.mot"))
    if selected is not None:
        if selected not in mot_files:
            raise ValueError("当前试次中未找到所选运动文件。")
        mot_files = [selected]
    if not mot_files:
        raise FileNotFoundError(f"未找到运动文件。{project_dir / 'kinematics'}")
    reports_dir = output_dir / "reports"
    name = f"{project_dir.name}_关节活动度"
    if selected is not None:
        # Keep existing project exports and manually edited spreadsheets intact.
        tag = hashlib.sha256(selected.name.encode()).hexdigest()[:12]
        reports_dir = reports_dir / "MotionLab" / tag
        name = f"{project_dir.name}_运动学报告"
    assert_under_workspace(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    videos = [] if selected else _copy_report_videos(project_dir, reports_dir / "media")
    diagnostics = _parse_quality_diagnostics(project_dir, selected=selected)
    alignment = diagnostics.alignment
    subjects, work, records = [], [], []
    for index, path in enumerate(mot_files, start=1):
        mot = read_mot(path)
        analysis = summarize(mot)
        data, stats, definitions = _summary_export(mot, analysis, _mot_label(path, index, len(mot_files)))
        force = _linked_force(project_dir, path, force_settings)
        if force:
            data["force"] = force
        if muscle_data:
            from .report_muscles import export_payload
            muscles = export_payload(path, analysis.times, muscle_data, muscle_focus)
            if muscles:
                data["muscles"] = muscles
        hidden = len(angle_columns(mot.frame)) - len(analysis.channels)
        data["notice"] = f"已隐藏 {hidden} 个辅助坐标或未知指标。" if hidden > 0 else ""
        if selected and focus:
            data["focus"] = focus
        subjects.append(data)
        prefix = f"{index:02d}_" if len(mot_files) > 1 else ""
        work.append((analysis, data, stats, definitions, prefix))
        records.append({"表名前缀": prefix or "单一记录", "运动文件": path.name, "模型文件": data["model"],
                        "时长(s)": analysis.duration, "帧数": len(analysis.times),
                        "时间间断数": len(analysis.gaps), "有效角度占比": analysis.coverage,
                        "标记平均 RMS (cm)": analysis.fit[0] if analysis.fit else None,
                        "最大标记误差 (cm)": analysis.fit[1] if analysis.fit else None})
    template = Path(__file__).with_name("motion_report.html").read_text(encoding="utf-8")
    payload = "" if only == 1 else json.dumps(
        subjects, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    warnings = pairing_warnings(project_dir)
    warning = "　".join(f"{cam}　{msg}" for cam, msg in warnings.items())
    if warning:
        warning = "帧号对应异常　" + warning + "。请复核录像版本及同步记录后再解释结果。"
    from .lab_brand import mark
    import base64
    import io
    icon = io.BytesIO()
    mark(80).save(icon, format="PNG")
    parts = {
        "LOGO": base64.b64encode(icon.getvalue()).decode("ascii"),
        "ALERT": html.escape(warning),
        "PROJECT": html.escape(project_dir.name),
        "ALIGNMENT": "　·　" + html.escape(alignment.label) if alignment else "",
        "DATA": payload,
        "VIDEO": _video_grid(videos),
        "QUALITY": diagnostics.table[["类别", "指标", "当前值", "解释", "建议"]].to_html(index=False, border=0),
    }
    page = re.sub(r"@@(\w+)@@", lambda m: parts[m[1]], template)
    for record in records:
        record["帧号异常提示"] = warning
        if alignment:
            record["对齐方法"] = alignment.method
    excel, web = reports_dir / (name + ".xlsx"), reports_dir / (name + ".html")
    with tempfile.TemporaryDirectory(dir=reports_dir) as temp:
        book = Path(temp) / "report.xlsx"
        if only != 0:
            with pd.ExcelWriter(book, engine="openpyxl") as writer:
                for item in work:
                    _write_sheets(writer, *item)
                pd.DataFrame(records).to_excel(writer, sheet_name="记录说明", index=False, freeze_panes=(1, 1))
                diagnostics.table[["类别", "指标", "当前值", "解释", "建议"]].to_excel(
                    writer, sheet_name="质量诊断", index=False, freeze_panes=(1, 1))
                _format_workbook(writer.book)
            book.replace(excel)
        if only != 1:
            report = Path(temp) / "report.html"
            report.write_text(page, encoding="utf-8")
            report.replace(web)
    return web, excel


def _video_grid(videos: list[ReportVideo]) -> str:
    if not videos:
        return ""
    count_class = f"video-count-{min(len(videos), 4)}"
    card_items: list[str] = []
    for video in videos:
        note_html = f"<div class='notice'>{html.escape(video.note)}</div>" if video.note else ""
        card_items.append(
            "<div class='video-card'>"
            f"<h3>{html.escape(video.label)}</h3>"
            f"<video class='sync-video' controls preload='metadata' src='media/{html.escape(video.media_name)}'></video>"
            f"{note_html}"
            "</div>"
        )
    cards = "\n".join(card_items)
    return f"<div class='video-grid {count_class}'>{cards}</div>"


def quality_diagnostics_for_project(project_dir: Path) -> QualityDiagnostic:
    return _parse_quality_diagnostics(project_dir)


def diagnostic_issue_lines(diagnostics: QualityDiagnostic, limit: int = 4) -> list[str]:
    if diagnostics.table.empty:
        return []
    rows = []
    for _, row in diagnostics.table.iterrows():
        grade = str(row.get("等级", ""))
        if grade in {"正常", "未知"}:
            continue
        rows.append(
            f"{row.get('类别', '')} - {row.get('指标', '')}: 当前值 {row.get('当前值', '')}；"
            f"合理区间 {row.get('合理区间', '')}；建议 {row.get('建议', '')}"
        )
        if len(rows) >= limit:
            break
    return rows


def find_report_outputs(project_dir: Path, output_dir: Path) -> tuple[Path | None, Path | None]:
    reports_dir = output_dir / "reports"
    single_html = reports_dir / f"{project_dir.name}_关节活动度.html"
    single_excel = reports_dir / f"{project_dir.name}_关节活动度.xlsx"
    if single_html.exists():
        return single_html, single_excel if single_excel.exists() else None
    index_html = output_dir / "index.html"
    if index_html.exists():
        excel_files = sorted(output_dir.rglob("*.xlsx"))
        return index_html, excel_files[0] if excel_files else None
    html_files = sorted(output_dir.rglob("*.html"))
    excel_files = sorted(output_dir.rglob("*.xlsx"))
    return (html_files[0] if html_files else None, excel_files[0] if excel_files else None)


def generate_reports_for_project(project_dir: Path, output_dir: Path) -> tuple[Path, Path]:
    assert_under_workspace(project_dir)
    assert_under_workspace(output_dir)
    export_pose2sim_outputs(project_dir, output_dir)
    root_mots = sorted((project_dir / "kinematics").glob("*.mot"))
    if root_mots:
        return generate_reports(project_dir, output_dir)

    child_dirs = [
        child
        for child in sorted(project_dir.iterdir())
        if child.is_dir() and sorted((child / "kinematics").glob("*.mot"))
    ]
    if not child_dirs:
        raise FileNotFoundError(f"未找到可生成中文报告的 .mot 文件: {project_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    index_rows: list[str] = []
    first_excel: Path | None = None
    for child in child_dirs:
        html_path, excel_path = generate_reports(child, output_dir / child.name)
        if first_excel is None:
            first_excel = excel_path
        rel_html = html_path.relative_to(output_dir).as_posix()
        rel_excel = excel_path.relative_to(output_dir).as_posix()
        index_rows.append(
            "<tr>"
            f"<td>{html.escape(child.name)}</td>"
            f"<td><a href='{html.escape(rel_html)}'>HTML 报告</a></td>"
            f"<td><a href='{html.escape(rel_excel)}'>Excel 报告</a></td>"
            "</tr>"
        )

    index_path = output_dir / "index.html"
    index_path.write_text(
        f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(project_dir.name)} · 试次报告</title>
  <style>
    body {{ font: 15px/1.75 "Microsoft YaHei UI", sans-serif; margin: 7vh auto; padding: 20px; max-width: 920px; color: #252522; }} a {{ color: #11695e; }}
    table {{ border-collapse: collapse; width: 100%; max-width: 920px; }}
    th, td {{ border-bottom: 1px solid #e5e7eb; padding: 10px; text-align: left; }}
    th {{ background: #f3f3ef; }}
  </style>
</head>
<body>
  <h1>{html.escape(project_dir.name)} · 试次报告</h1>
  <p>MotionLab　/　运动学报告</p>
  <table>
    <thead><tr><th>试次</th><th>HTML</th><th>Excel</th></tr></thead>
    <tbody>{''.join(index_rows)}</tbody>
  </table>
</body>
</html>
""",
        encoding="utf-8",
    )
    return index_path, first_excel if first_excel is not None else index_path
