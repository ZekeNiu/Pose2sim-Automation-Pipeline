"""Session-local camera geometry. Camera coordinates follow Pose2Sim (Z up)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import numpy as np
import toml

from .live_geometry import Camera, triangulate


# Only geometry-relevant observations belong in a portable calibration. Never
# copy a camera URL, pairing information, or the entire capture configuration.
_FIELDS = {
    "config": (
        "lens",
        "width",
        "height",
        "zoom",
        "stabilize",
        "rotation",
        "mirror",
        "fps",
        "focus",
        "focusDistance",
        "physicalLens",
        "focalLength",
        "crop",
        "lockFocus",
        "focusRegion",
        "opticalStabilization",
    ),
    "meta": (
        "lens",
        "rotation",
        "mirror",
        "crop",
        "width",
        "height",
        "zoomRatio",
        "focusDistance",
        "physicalId",
        "focalMm",
        "distortionCorrection",
        "physicalLens",
        "focal_mm",
        "focus_raw",
        "focus_diopters",
    ),
    "optics": ("cameraId", "sensorOrientationDeg", "activePx", "preCorrectionPx", "distortion"),
    "frame": (
        "physicalId",
        "focusDistance",
        "focusUnit",
        "focalMm",
        "cropPx",
        "cropSpace",
        "zoomRatio",
        "distortion",
        "intrinsicsPx",
    ),
}


def profile(view: dict) -> dict:
    image = view.get("image")
    if not isinstance(image, np.ndarray) or image.ndim < 2 or not image.size:
        raise ValueError("还没有收到画面")
    if view.get("stale"):
        raise ValueError("画面已冻结，请检查连接")
    device = str(view.get("device") or "").strip()
    if not device:
        raise ValueError("缺少设备身份，请重新连接")
    config = view.get("config") or {}
    meta = view.get("meta") or {}
    optics = config.get("optics") or {}
    frame = optics.get("frame") or {}
    if config.get("focusLockLost"):
        raise ValueError("对焦锁定已中断，请恢复锁定并核对视场")
    if config.get("mirror") or meta.get("mirror"):
        raise ValueError("请关闭镜像并重新核对机位")
    if config.get("stabilize") or config.get("stabilization"):
        raise ValueError("防抖可能逐帧改变视场，请先关闭防抖并复核")
    result = {
        "device": hashlib.sha256(device.encode()).hexdigest(),
        "size": list(image.shape[1::-1]),
        "mode": str(view.get("mode") or ""),
        "segment": str(view.get("segment", meta.get("session", ""))),
        "placement": int(view.get("moved", 0)),
    }
    for section, source in zip(_FIELDS, (config, meta, optics, frame)):
        for key in _FIELDS[section]:
            if source.get(key) is not None:
                result[f"{section}.{key}"] = source[key]
    return result


def profiles(snapshot: dict) -> dict:
    result = {}
    for name, view in snapshot.items():
        try:
            result[name] = profile(view)
        except ValueError as exc:
            raise ValueError(f"{name}　{exc}") from exc
    if not result:
        raise ValueError("请先连接相机并等到画面更新")
    if len({p["device"] for p in result.values()}) != len(result):
        raise ValueError("多个机位指向同一设备，请核对分配")
    return json.loads(json.dumps(result, allow_nan=False))


def difference(before, current, *, allow_reconnect=False, only_lens=False):
    if not isinstance(before, dict) or not before.get("device"):
        return "缺少设备与视场记录，请核对原标定"
    if before["device"] != current["device"]:
        return "设备已更换，请使用这台设备的标定"
    if before.get("size") != current["size"]:
        return "画面尺寸已变，请核对预览裁切与方向"
    if not only_lens and before.get("placement") != current["placement"]:
        return "机位已移动，请重新求解外参"
    # An initial idle status can precede Camera2's first result. Permit new
    # detail after human review, never conceal a conflicting value or a loss.
    required = ("meta.lens", "meta.rotation", "meta.crop", "meta.focal_mm", "meta.zoomRatio")
    same_view = all(k in before and before[k] == current.get(k) for k in required)
    for key in sorted(before.keys() | current.keys()):
        if key in ("segment", "placement"):
            continue
        if allow_reconnect and same_view and key not in before and key.startswith(("config.", "frame.")):
            continue
        # Preparation creates a fresh Camera2 session. A new lock may be
        # confirmed explicitly only when the focus readback itself agrees.
        if (
            allow_reconnect
            and key in ("config.lockFocus", "config.focusRegion")
            and current.get("config.lockFocus")
            and any(
                k in current and current[k] == before.get(k)
                for k in ("meta.focus_diopters", "meta.focus_raw", "frame.focusDistance")
            )
        ):
            continue
        if before.get(key) != current.get(key):
            if key not in before or key not in current:
                return "成像参数不完整，请核对镜头、对焦和视场"
            if "focus" in key.lower():
                return "对焦读数或锁定状态已变，请核对清晰度与内参"
            if "crop" in key.lower() or "zoom" in key.lower():
                return "变焦或裁切已变，请重新标定"
            return "镜头或成像设置已变，请重新标定"
    if not allow_reconnect and before.get("segment") != current["segment"]:
        return "相机会话已更新，请核对现用参数"
    return ""


def camera_issues(cameras: dict, meta: dict, snapshot: dict) -> dict[str, str]:
    """Check per-view eligibility. Time, subject and per-point gates come later."""
    issues = {}
    for name, camera in cameras.items():
        try:
            current = profile(snapshot.get(name) or {})
            old = meta.get("profiles", {}).get(name)
            issue = difference(old, current)
            if not issue and list(camera.size) != current["size"]:
                issue = "标定与当前画面尺寸不一致"
            if issue:
                issues[name] = issue
        except ValueError as exc:
            issues[name] = str(exc)
        except (TypeError, KeyError, AttributeError):
            issues[name] = "设备或标定记录不完整"
    return issues


def usable_cameras(cameras: dict, meta: dict, snapshot: dict) -> dict[str, Camera]:
    issues = camera_issues(cameras, meta, snapshot)
    return {name: cam for name, cam in cameras.items() if name not in issues}


def camera_table(camera: Camera) -> dict:
    import cv2

    return dict(
        size=list(camera.size),
        matrix=camera.matrix.tolist(),
        distortions=camera.distortion.tolist(),
        rotation=cv2.Rodrigues(camera.extrinsic[:, :3])[0].ravel().tolist(),
        translation=camera.extrinsic[:, 3].tolist(),
    )


def restore_cameras(meta: dict) -> dict[str, Camera]:
    """Restore parameter values only. Recheck the live profile before use."""
    if meta.get("schema") != "motionlab.live-calibration.1":
        raise ValueError("不支持这份实时标定的格式")
    tables = meta.get("cameras")
    if (
        not isinstance(tables, dict)
        or not tables
        or not isinstance(meta.get("version"), str)
        or not meta["version"]
        or not isinstance(meta.get("source"), str)
        or not isinstance(meta.get("profiles"), dict)
        or not isinstance(meta.get("quality"), dict)
    ):
        raise ValueError("实时标定缺少相机参数或版本")
    if any(type(meta.get(k)) is not bool for k in ("scale", "vertical", "floor")):
        raise ValueError("标定的尺度、竖直或地面依据不完整")
    try:
        return {name: Camera.from_table(t) for name, t in tables.items()}
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("实时标定中的相机参数不完整") from exc


def candidate(cameras, observed, source, quality, *, scale=False, vertical=False, floor=False):
    import cv2

    if len(cameras) < 2:
        raise ValueError("请至少选择两个共同观察的机位")
    centers = np.array([c.center for c in cameras.values()])
    if np.max(np.linalg.norm(centers - centers[0], axis=1)) < 1e-6:
        raise ValueError("机位没有有效间距，请重新求解外参")
    data = {
        "schema": "motionlab.live-calibration.1",
        "version": uuid4().hex,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "scale": bool(scale),
        "vertical": bool(vertical),
        "floor": bool(floor),
        "opencv": cv2.__version__,
        "quality": quality,
        "profiles": {k: observed[k] for k in cameras},
        "cameras": {k: camera_table(c) for k, c in cameras.items()},
    }
    return cameras, json.loads(json.dumps(data, allow_nan=False))


def read_parameters(path: Path):
    """Read both existing Pose2Sim tables and a previous live session export."""
    if path.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("标定文件过大，请选择相机参数文件")
    raw = path.read_bytes()
    try:
        data = raw.decode("utf-8-sig")
    except UnicodeError as exc:
        raise ValueError("请将相机参数另存为 UTF-8 编码") from exc
    if path.suffix.lower() == ".json":
        old = json.loads(data)
        if not isinstance(old, dict):
            raise ValueError("请选择实时标定或采集记录 JSON")
        if isinstance(old.get("calibration"), dict):
            if (old.get("issues") or old.get("interruptions") or old.get("state") == "open"
                    or (path.name == "session.json" and any(path.parent.glob("calibration_*.json")))):
                raise ValueError("采集期间标定失效、发生中断或尚未停录，请选择已核对的独立标定文件。")
            related = path.with_name(path.stem + ".geometry.json")
            if path.name == "session.json" and path.parent.parent.name == "realtime":
                related = path.parents[2] / "recording_calibration" / (path.parent.name + ".geometry.json")
            if related.exists():
                status = json.loads(related.read_text(encoding="utf-8"))
                if (status.get("capture") != old.get("capture") or status.get("trial") != old.get("trial")
                        or status.get("state") != "closed" or status.get("events")):
                    raise ValueError("拍摄期间的成像状态发生变化或记录不完整，请重新核对。")
            old = old["calibration"]
        cameras = restore_cameras(old)
    else:
        old, cameras = {}, {}
        for section, table in toml.loads(data).items():
            if not isinstance(table, dict) or "matrix" not in table:
                continue
            key = str(table.get("name", section))
            if not key or key in cameras:
                raise ValueError("机位名称缺失或重复，请核对文件")
            try:
                cameras[key] = Camera.from_table(table)
            except (KeyError, TypeError) as exc:
                raise ValueError(f"{key}　相机参数不完整，请先通过项目的校准页转换") from exc
    if not cameras:
        raise ValueError("未找到可用的相机参数")
    return cameras, old, hashlib.sha256(raw).hexdigest()


def match_parameters(cameras, old, observed, *, resize=False, mapping=None, only_lens=False):
    """A resize is allowed only after a full-field check. No implicit reorder."""
    result = {}
    mapping = mapping or {}
    keys = [mapping.get(name, name) for name in observed]
    if len(set(keys)) != len(keys):
        raise ValueError("同一份相机参数不能用于多个机位")
    for (name, current), key in zip(observed.items(), keys):
        if key not in cameras:
            raise ValueError(f"{name}　找不到同名相机，请指定文件中对应的机位")
        cam = cameras[key]
        if old:
            issue = difference(old["profiles"].get(key), current, allow_reconnect=True, only_lens=only_lens)
            if issue:
                raise ValueError(f"{name}　{issue}")
        w, h = current["size"]
        ow, oh = cam.size
        if (ow, oh) != (w, h):
            if not resize or ow * h != oh * w:
                raise ValueError(f"{name}　标定 {ow} × {oh}，当前 {w} × {h}。请核实同一视场和方向")
            # Pixel-centre convention for resampling full frames.
            matrix = cam.matrix.copy()
            matrix[:2] *= w / ow
            matrix[:2, 2] += (w / ow - 1) / 2
            cam = Camera((w, h), matrix, cam.distortion, cam.extrinsic, cam.center)
        result[name] = cam
    return result


def check_reference(cameras, pixels, length_mm, expected_xyz_mm=None):
    """Reconstruct an independent static segment. Never feed it back to a solver."""
    if not np.isfinite(length_mm) or length_mm <= 0:
        raise ValueError("请填写另行实测的长度（毫米）")
    if len(pixels) < 2 or set(pixels) - cameras.keys() or any(len(v) != 2 for v in pixels.values()):
        raise ValueError("请在每路画面上依次点选同一段的起点和终点")
    views = {k: dict(zip(("A", "B"), xy)) for k, xy in pixels.items()}
    diagnostic = {}
    points, rms = triangulate(cameras, views, 8.0, diagnostics=diagnostic)
    if len(points) != 2 or any(set(v.get("views", [])) != set(views) for v in diagnostic.values()):
        raise ValueError("端点无法可靠交会，请核对次序、机位与视场")
    # live_geometry converts Pose2Sim XYZ to YZX at its return boundary.
    xyz = np.array([points["A"], points["B"]])[:, [2, 0, 1]] * 1000
    distance = float(np.linalg.norm(xyz[1] - xyz[0]))
    if distance < 1e-3:
        raise ValueError("两个端点重合，请重新点选")
    result = dict(
        length_mm=length_mm,
        measured_mm=distance,
        error_mm=distance - length_mm,
        rms_px=rms,
        xyz_mm=xyz.tolist(),
        pixels=pixels,
    )
    if expected_xyz_mm is not None:
        expected = np.asarray(expected_xyz_mm, dtype=float)
        if expected.shape != (2, 3) or not np.isfinite(expected).all():
            raise ValueError("请填写两个端点各自的 X、Y、Z 坐标（毫米）")
        result.update(
            reference_mm=expected.tolist(),
            delta_mm=(xyz - expected).tolist(),
            position_error_mm=np.linalg.norm(xyz - expected, axis=1).tolist(),
        )
    return result
