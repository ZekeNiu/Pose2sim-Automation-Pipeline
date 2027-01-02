"""Units, model capabilities and validation shared by the editor and the runner."""

from __future__ import annotations

import math

from .models import PipelineSettings


PRESETS = {"fast": ("lightweight", 8), "balanced": ("balanced", 4), "accurate": ("performance", 2)}

# Pose2Sim reads these exact sections. In particular undistortion and left/right
# reassignment belong to triangulation, and the IK switch belongs to kinematics.
SCIENCE_FIELDS = {
    "sync_confidence": ("synchronization", "likelihood_threshold_synchronization"),
    "sync_cutoff_hz": ("synchronization", "filter_cutoff"),
    "sync_keypoints": ("synchronization", "keypoints_to_consider"),
    "association_confidence": ("personAssociation", "single_person", "likelihood_threshold_association"),
    "association_reprojection_px": ("personAssociation", "single_person", "reproj_error_threshold_association"),
    "triangulation_confidence": ("triangulation", "likelihood_threshold_triangulation"),
    "triangulation_reprojection_px": ("triangulation", "reproj_error_threshold_triangulation"),
    "min_cameras": ("triangulation", "min_cameras_for_triangulation"),
    "undistort_points": ("triangulation", "undistort_points"),
    "handle_lr_swap": ("triangulation", "handle_LR_swap"),
    "interpolation": ("triangulation", "interpolation"),
    "max_gap_frames": ("triangulation", "interp_if_gap_smaller_than"),
    "fill_large_gaps": ("triangulation", "fill_large_gaps_with"),
    "filter_enabled": ("filtering", "filter"),
    "reject_outliers": ("filtering", "reject_outliers"),
    "filter_type": ("filtering", "type"),
    "filter_order": ("filtering", "butterworth", "order"),
    "acceleration_cutoff_hz": ("filtering", "acc_minimizing", "cut_off_frequency"),
    "filter_ik": ("kinematics", "filter_ik"),
    "ik_filter_type": ("kinematics", "ik_filter_type"),
}

MODEL_NAMES = {
    "Body_with_feet": "身体和足部",
    "Lower_body": "下肢",
    "Body": "身体 17 点",
    "Whole_body_wrist": "全身和手腕",
    "Whole_body": "全身",
}
POINT_NAMES = {
    "Neck": "颈部",
    "Hip": "双髋中点",
    "RShoulder": "右肩",
    "LShoulder": "左肩",
    "RHip": "右髋",
    "LHip": "左髋",
    "RKnee": "右膝",
    "LKnee": "左膝",
    "RAnkle": "右踝",
    "LAnkle": "左踝",
    "RElbow": "右肘",
    "LElbow": "左肘",
    "RWrist": "右腕",
    "LWrist": "左腕",
    "Nose": "鼻尖",
    "Head": "头顶",
    "LHeel": "左足跟",
    "RHeel": "右足跟",
    "LBigToe": "左拇趾",
    "RBigToe": "右拇趾",
    "LSmallToe": "左小趾",
    "RSmallToe": "右小趾",
    "LEye": "左眼",
    "REye": "右眼",
    "LEar": "左耳",
    "REar": "右耳",
}


def model_family(model):
    """Map upstream spelling variants for UI capabilities, without rewriting imported model IDs."""
    native = {
        "HALPE_26": "Body_with_feet",
        "HALPE_26_LOWER": "Lower_body",
        "COCO_17": "Body",
        "COCO_133_WRIST": "Whole_body_wrist",
        "COCO_133": "Whole_body",
    }
    name = str(model).upper()
    return native.get(name, next((key for key in MODEL_NAMES if name == key.upper()), model))


def supports_mirror_pose(model, preset):
    return preset == "accurate" and model_family(model) == "Body_with_feet"


def association_points(model):
    # Virtual midpoints (id=None) cannot be used by personAssociation.
    model = model_family(model)
    lower = ["RHip", "LHip", "RKnee", "LKnee", "RAnkle", "LAnkle"]
    if model == "Lower_body":
        return ["Hip", *lower]
    result = ["RShoulder", "LShoulder", *lower, "RElbow", "LElbow", "RWrist", "LWrist"]
    return result if model in ("Body", "Whole_body", "Whole_body_wrist") else ["Neck", "Hip", *result]


def validate_analysis(s: PipelineSettings, *, fps=None, cameras=None, frames=None, force=False, only_2d=False):
    """Check active settings only. fps is the common analysis rate, never a guessed camera rate."""

    def within(name, value, lo=0, hi=1):
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f"{name}应在 {lo} 至 {hi} 之间。")

    def positive(name, value, *, integer=False):
        if not math.isfinite(value) or value <= 0 or (integer and int(value) != value):
            raise ValueError(f"{name}应填写正{'整数' if integer else '数'}。")

    def cutoff(name, value, *, integer=True):
        positive(name, value, integer=integer)
        if fps is not None and value >= fps / 2:
            raise ValueError(f"{name}应低于分析帧率的一半（{fps / 2:g} Hz）。")

    if fps is not None:
        positive("分析帧率", fps)
    if (s.frame_start is None) != (s.frame_end is None) or (
        s.frame_start is not None and (s.frame_start < 0 or s.frame_end <= s.frame_start)
    ):
        raise ValueError("请同时填写有效的起始帧和结束帧，或同时留空。")
    if frames is not None and s.frame_end is not None and s.frame_end > frames:
        raise ValueError(f"结束帧超出可用范围，最多填 {frames}（不含该帧）。")
    if s.detection_interval is not None:
        positive("检测间隔", s.detection_interval, integer=True)
    if s.tracking_mode == "deepsort":
        raise ValueError("本版不支持 DeepSort 跟踪，请改用运动轨迹跟踪。")
    within("人体识别置信度", s.pose_confidence)
    if force and s.multi_person:
        raise ValueError("受力估算一次分析一人，请关闭多人分析或取消估算。")
    if only_2d:
        return
    if not s.skip_synchronization:
        if isinstance(s.sync_keypoints, list):
            if not s.sync_keypoints:
                raise ValueError("请至少选择一个动作同步点。")
            if model_family(s.pose_model) == "Lower_body" and any(
                key in ("Neck", "RShoulder", "LShoulder", "RElbow", "LElbow", "RWrist", "LWrist")
                for key in s.sync_keypoints
            ):
                raise ValueError("下肢模型没有上身同步点，请改选双髋与双膝或全部关节。")
        within("同步点置信度", s.sync_confidence)
        cutoff("同步低通截止频率", s.sync_cutoff_hz)
        if s.sync_times_seconds or s.manual_sync_selection:
            positive("同步搜索半径", s.sync_search_range_seconds)
        if s.sync_times_seconds:
            if cameras is not None and len(s.sync_times_seconds) not in (1, cameras):
                raise ValueError("同步事件时间应填一个通用时间，或每个机位各填一个。")
            for stamp in s.sync_times_seconds:
                if not math.isfinite(stamp) or stamp < 0:
                    raise ValueError("同步时间不能为负数。")
                if fps is not None:
                    start, end = s.frame_start or 0, s.frame_end or frames
                    if stamp * fps < start or (end is not None and stamp * fps >= end):
                        raise ValueError("同步事件应落在各机位的分析帧范围内。")
    if not s.multi_person:
        if s.tracked_keypoint in ("Neck", "Hip", "LShoulder", "RShoulder") and (
            s.tracked_keypoint not in association_points(s.pose_model)
        ):
            raise ValueError("所选骨架没有该匹配点，请在「人物匹配」中重新选择。")
        within("匹配点置信度", s.association_confidence)
        positive("匹配重投影误差上限", s.association_reprojection_px)
    within("重建点置信度", s.triangulation_confidence)
    positive("重建重投影误差上限", s.triangulation_reprojection_px)
    positive("最少机位数", s.min_cameras, integer=True)
    if s.min_cameras < 2 or (cameras is not None and s.min_cameras > cameras):
        raise ValueError("三维重建至少需要两个机位，要求的机位数不能超过可用机位数。")
    if s.interpolation != "none":
        positive("最大插补帧数", s.max_gap_frames, integer=True)
    filters = {s.filter_type if s.filter_enabled else None, s.ik_filter_type if s.filter_ik else None}
    if "butterworth" in filters:
        cutoff("巴特沃斯截止频率", s.filter_cutoff_hz)
        positive("巴特沃斯阶数", s.filter_order, integer=True)
        if s.filter_order % 2:
            raise ValueError("巴特沃斯双向滤波的总阶数应为偶数。")
    if "acc_minimizing" in filters:
        cutoff("加速度平滑截止频率", s.acceleration_cutoff_hz, integer=False)
    if not 0 <= s.trimmed_extrema_percent < 100:
        raise ValueError("体段长度的两端剔除总比例应大于等于 0% 且小于 100%。")
    if not 0 < s.large_hip_knee_angles <= 180:
        raise ValueError("缩放选帧屈曲角应大于 0° 且不超过 180°。")
    if not s.participant_height_m or s.multi_person:
        positive("备用身高", s.default_height_m)
