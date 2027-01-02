"""Preserve the effective settings of each staged trial, including upstream fallbacks."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .analysis_options import SCIENCE_FIELDS, supports_mirror_pose


class _Warnings(logging.Handler):
    def __init__(self, record):
        super().__init__(logging.WARNING)
        self.record = record

    def emit(self, event):
        message = event.getMessage().lower()
        if "height" in message and ("default" in message or "missing" in message):
            self.record.warn("受试者身高缺失或自动估计失败，使用了备用身高。")
        elif "mass" in message and ("default" in message or "missing" in message):
            self.record.warn("缺少受试者体重，使用了 70 kg。")
        elif "angles" in message and ("fallback" in message or "not restricting" in message):
            self.record.warn("缩放选帧缺少有效标记，未按原角度阈值筛选。")
        elif "marker augmentation requires" in message:
            self.record.warn("部分标记点缺失，无法完成全部增强。")


class EffectiveSettings:
    def __init__(self, config, skip):
        self.config = config
        self.skip = skip
        self.options = config.setdefault("kinematics", {})
        self.requested = bool(self.options.get("use_augmentation", True))
        pose = config.get("pose", {})
        self.pose_run = dict(performed=False, mirror_requested=pose.get("mirror_pose") is True)
        self.warnings = []

    def note_pose(self, mirror_used, *, crops=None, **details):
        """Called by the inference adapter only after processing this trial."""
        pose = self.config.get("pose", {})
        if type(mirror_used) is not bool or (crops is not None and (type(crops) is not int or crops < 0)):
            raise ValueError("二维识别记录不完整，请核对识别结果。")
        allowed = supports_mirror_pose(pose.get("pose_model", "Body_with_feet"),
                                       "accurate" if pose.get("mode") == "performance" else "")
        if mirror_used and (not allowed or not self.pose_run["mirror_requested"] or crops == 0):
            raise ValueError("镜像融合记录与本次模型或识别设置不一致。")
        self.pose_run.update(
            performed=True, mirror_used=mirror_used, crops=crops,
            pose_model=pose.get("pose_model", "Body_with_feet"), mode=pose.get("mode", "balanced"),
            engine=dict(details),
        )
        folder = self.root / "pose"
        if folder.is_dir():
            # The staging directory is published only after all requested
            # steps succeed. Keep the source with a pose-only export too.
            (folder / "motionlab_inference.json").write_text(
                json.dumps(self.pose_run, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
            )

    def warn(self, message):
        if message not in self.warnings:
            self.warnings.append(message)
            print(message, flush=True)

    @property
    def root(self):
        return Path(self.config["project"]["project_dir"])

    def fallback(self, reason):
        self.options["use_augmentation"] = False
        self.warn(reason + "本次逆运动学改用未增强的标记。")

    def verify_augmentation(self):
        if not self.options.get("use_augmentation", True):
            return
        folder = self.root / "pose-3d"
        trcs = list(folder.glob("*_LSTM.trc"))
        if not trcs:
            self.fallback("未找到增强标记文件。")
            return
        candidates = list(folder.glob("*_filt_*.trc"))
        expected = [p for p in candidates if "_LSTM" not in p.stem and "_scaling" not in p.stem]
        if expected and any(not p.with_stem(p.stem + "_LSTM").is_file() for p in expected):
            self.fallback("部分受试者缺少增强标记。")
            return
        for path in trcs:
            # The path on line one may be written in the Windows ANSI code
            # page. Marker identifiers on line four are ASCII in all versions.
            with path.open("rb") as f:
                header = [f.readline() for _ in range(4)][-1].split()
            if not {b"RHJC_study", b"LHJC_study"}.issubset(header):
                self.fallback("缺少增强的下肢标记。")
                return
            if b"r_lelbow_study" not in header:
                self.warn("缺少上身增强标记，本次仅使用下肢增强。")

    def save(self):
        folder = self.root / "kinematics"
        if not folder.is_dir():
            return
        config = self.config
        effective = {}
        if self.pose_run["performed"]:
            effective["mirror_pose"] = self.pose_run["mirror_used"]
        for name, path in SCIENCE_FIELDS.items():
            value = config
            for key in path:
                value = value.get(key) if isinstance(value, dict) else None
            if value is not None:
                effective[name] = value
        for section, names in {
            "pose": ("pose_model", "mode", "det_frequency", "average_likelihood_threshold"),
            "project": ("frame_range", "frame_rate"),
            "kinematics": (
                "use_simple_model",
                "right_left_symmetry",
                "large_hip_knee_angles",
                "trimmed_extrema_percent",
            ),
        }.items():
            effective.update({k: v for k, v in config.get(section, {}).items() if k in names})
        filtering = config.get("filtering", {})
        effective["filter_cutoff_hz"] = filtering.get("butterworth", {}).get("cut_off_frequency", 6)
        effective["apply_vertical_offset"] = bool(
            self.options.get("use_augmentation", True)
            and config.get("markerAugmentation", {}).get("feet_on_floor")
        )
        selection = self.root / "pose-sync" / "motionlab_selection.json"
        manual = not self.skip and selection.is_file()
        if manual:
            choice = json.loads(selection.read_bytes())
            effective["sync_keypoints"] = choice["selected"]
            effective["sync_center_frames"] = choice["frames"]
            effective["sync_radius_seconds"] = choice["radii"]
        metadata = dict(
            version=1,
            requested_augmentation=self.requested,
            augmented=bool(self.options.get("use_augmentation", True)),
            warnings=self.warnings,
            settings=effective,
            pose_estimation=self.pose_run,
            skipped_motion_sync=self.skip,
            manual_sync=manual,
        )
        (folder / "motionlab_analysis.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )


def run_trial_stage(pipeline, records, stage):
    """A failure in one batch member must not turn augmentation off for every trial."""
    configs = pipeline.config_dicts
    try:
        for record in records:
            pipeline.config_dicts = [record.config]
            handler = _Warnings(record)
            logger = logging.getLogger()
            logger.addHandler(handler)
            try:
                if stage == "markerAugmentation":
                    if not record.requested:
                        continue
                    try:
                        pipeline.markerAugmentation()
                    except Exception as exc:
                        logging.exception("Marker augmentation failed: %s", exc)
                        record.fallback("标记点增强失败。")
                else:
                    record.verify_augmentation()
                    # Filtering IK in Pose2Sim replaces filtering.type temporarily.
                    # Capture the coordinate filter selected before that happens.
                    filtering = record.config.get("filtering", {})
                    original = filtering.copy()
                    try:
                        pipeline.kinematics()
                    finally:
                        filtering.clear()
                        filtering.update(original)
                    record.save()
            finally:
                logger.removeHandler(handler)
    finally:
        pipeline.config_dicts = configs
