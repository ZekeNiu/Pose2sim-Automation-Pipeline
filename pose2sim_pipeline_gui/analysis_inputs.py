"""Validated handoff between live measurements, project calibration and the offline pipeline."""
from __future__ import annotations

from datetime import datetime
import json
import tempfile

import toml

from . import paths
from .lab_projects import latest_calibration, videos
from .realtime_calibration_core import camera_table, read_parameters, restore_cameras


def video_sizes(files):
    from .project_calibration_data import _spec
    sizes = {p.stem: _spec(p)[0] for p in files}
    if len(sizes) != len(files):
        raise ValueError("录像机位名重复。")
    return sizes


def candidates(project):
    from .analysis_time import capture_record
    record = capture_record(project)
    if not record:
        return []
    from .capture_geometry import capture_geometry
    geometry = capture_geometry(project, record)
    if geometry.get("events") or geometry.get("state") == "open":
        return []
    folder = paths.workspace_path(project / "source/realtime" / record["capture"])
    session = folder / "session.json"
    if not session.exists():
        session = paths.workspace_path(project / "source/recording_calibration" / f"{record['capture']}.json")
    if not session.exists():
        return []
    meta = json.loads(paths.workspace_path(session).read_text(encoding="utf-8"))
    if meta.get("capture") != record["capture"] or meta.get("trial") != record["trial_id"] or meta.get("issues"):
        return []
    expected = {f"cam{n:02d}": d for d, n in record["cameras"].items()}
    if {k: v.get("device") for k, v in meta.get("sources", {}).items()} != expected:
        return []
    if any(folder.glob("calibration_*.json")) or meta.get("interruptions"):
        return []  # A single TOML cannot cover a mid-recording change.
    return [session] if meta.get("calibration") else []


def publish_calibration(project, cameras, meta):
    """Commit a new, reviewed solution last. Existing TOMLs and inputs remain intact."""
    from .project_calibration_data import check_cameras
    if not meta.get("scale") or not meta.get("vertical"):
        raise ValueError("尚未确认实际尺度和竖直方向，请在校准页核对。")
    checked = restore_cameras(meta)
    from .capture_geometry import capture_geometry, check_import
    check_import({}, capture_geometry(project))
    sizes = video_sizes(videos(project)) or {k: v.size for k, v in cameras.items()}
    check_cameras(checked, sizes)
    if meta["cameras"] != {k: camera_table(c) for k, c in cameras.items()}:
        raise ValueError("标定证据与待保存参数不符。")
    table = {k: dict(name=k, **meta["cameras"][k], fisheye=False) for k in sorted(checked)}
    root = paths.workspace_path(project / "calibration")
    root.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest = root / f"Calib_MotionLab_{stamp}.toml"
    evidence = paths.workspace_path(project / "source" / "calibration_reviews")
    evidence.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=evidence) as tmp:
        from pathlib import Path
        data = Path(tmp) / dest.name
        data.write_text(toml.dumps(table), encoding="utf-8")
        reloaded, _, digest = read_parameters(data)
        check_cameras(reloaded, sizes)
        proof = data.with_suffix(".json")
        proof.write_text(json.dumps(dict(meta, parameters_sha256=digest), ensure_ascii=False,
                                    allow_nan=False, indent=2), encoding="utf-8")
        proof.rename(evidence / proof.name)
        try:
            data.rename(dest)
        except Exception:
            (evidence / proof.name).unlink()
            raise
    return dest


def check_calibration(project, files):
    from .project_calibration_data import check_cameras
    cal = latest_calibration(project, for_reuse=True)
    if not cal:
        raise ValueError("缺少相机参数，请在「校准」中导入已有参数或完成内外参标定。")
    cameras, _, digest = read_parameters(cal)
    sizes = video_sizes(files)
    if set(cameras) != set(sizes):
        # Older Pose2Sim/Caliscope files may use serial numbers. Keep their
        # established order, but only for projects without a camera assignment.
        if any((project / f).exists() for f in ("source/videos/recordings.json", "source/analysis_time.json")
               ) or len(cameras) != len(files):
            raise ValueError("标定机位名与录像不同，请在「校准」核对机位。")
        sizes = dict(zip(cameras, sizes.values()))
    if list(cameras) != list(sizes):
        raise ValueError("标定文件中的机位顺序与录像不同，请在「校准」重新导入。")
    check_cameras(cameras, sizes)
    from .capture_geometry import capture_geometry, check_import
    geometry = capture_geometry(project)
    check_import({}, geometry)
    evidence = project / "source/calibration_reviews" / cal.with_suffix(".json").name
    if cal.name.startswith("Calib_MotionLab_") and not evidence.exists():
        raise ValueError("缺少标定复核记录，请在校准页重新核对。")
    if evidence.is_file():
        review = json.loads(evidence.read_text(encoding="utf-8"))
        if review["parameters_sha256"] != digest:
            raise ValueError("相机参数在标定后被修改，请重新核对标定。")
        details = review.get("quality", {})
        if review.get("source") == "project-import":
            check_import({"profiles": details.get("source_profiles", {})}, geometry,
                         resize=details.get("resized", False))
    return cal


def validate_trial(project, skip):
    from .analysis_options import validate_analysis
    from .config_adapter import load_config, settings_from_config
    from .project_calibration_data import _spec
    from .project_state import calibration_import_pending

    files = videos(project)
    if not files:
        return  # Batch jobs are resolved per trial by the pipeline.
    if calibration_import_pending(project):
        raise ValueError("标定资料已刷新，请先核对标定。")
    check_calibration(project, files)
    cfg = load_config(project / "Config.toml")
    s = settings_from_config(project.name, cfg)
    s.skip_synchronization = skip
    rates, lengths = zip(*(_spec(f)[1:] for f in files))
    from .analysis_time import regular_rate
    if max(rates) - min(rates) > 0.01 or not regular_rate(files):
        raise ValueError("机位帧率不同或帧间隔不稳定，请打开「视频同步」选择「统一帧率」。")
    rate = cfg.get("project", {}).get("frame_rate", "auto")
    if rate != "auto" and abs(float(rate) - rates[0]) > 0.05:
        raise ValueError("配置帧率与工作视频不符，请重新核对。")
    validate_analysis(s, fps=rates[0], cameras=len(files), frames=min(lengths))
