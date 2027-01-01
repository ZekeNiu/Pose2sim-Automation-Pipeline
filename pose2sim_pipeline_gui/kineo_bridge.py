"""Stage Kineo solutions outside Pose2Sim's active calibration directory."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from typing import Callable
from uuid import uuid4

import cv2
import numpy as np
import toml

from . import kineo_runtime as runtime
from .config_builder import build_config_dict
from .kineo_board import BoardSettings, board_clips
from .kineo_geometry import camera_intrinsics, convert_exports, evaluate, compare
from .models import PipelineSettings
from .paths import CODE_ROOT, OUTPUTS_DIR, SPORTS3D_PYTHON, WORKSPACE_ROOT, assert_under_workspace
from .project_state import VIDEO_EXTENSIONS

NAME = "Calib_kineo.toml"
WORK = ".kineo"
Log = Callable[[str], None]


@dataclass(frozen=True)
class KineoOptions:
    baseline_m: float
    intrinsics: str = "moge"
    poses: str = "video"
    reference: str | None = None
    board: BoardSettings | None = None

    def __post_init__(self):
        if not math.isfinite(self.baseline_m) or self.baseline_m <= 0:
            raise ValueError("请填写前两台相机镜头中心之间的实测直线距离，单位为米。")
        if self.intrinsics not in ("known", "moge", "board") or self.poses not in ("video", "sync", "hardware"):
            raise ValueError("不支持的内参或同步方式。")
        if (self.intrinsics == "board") != isinstance(self.board, BoardSettings):
            raise ValueError("请先核对标定板类型、内角点数和实际方格边长。")


@dataclass(frozen=True)
class Candidate:
    project: Path
    folder: Path
    signature: str
    options: KineoOptions
    quality: dict
    calibration_hash: str
    comparison: dict | None = None
    board_result: dict | None = None


def _project(project: Path) -> Path:
    project = assert_under_workspace(project)
    if project in (WORKSPACE_ROOT, WORKSPACE_ROOT / "projects", OUTPUTS_DIR):
        raise ValueError("请选择具体试次目录。")
    for path in (project / WORK, project / "calibration", project / "Config.toml"):
        if path.resolve() != path:
            raise ValueError("项目配置或校准路径不能是链接。")
    return project


def _check(stop: threading.Event) -> None:
    if stop.is_set():
        raise InterruptedError("本次标定已取消。")


def _run(command: list[str], cwd: Path, log: Log, stop: threading.Event) -> None:
    _check(stop)
    env = {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "MPLBACKEND": "Agg",
        "TQDM_DISABLE": "1",
        "HF_HUB_OFFLINE": "1",
    }
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:
        tail = []

        def read_lines():
            for line in process.stdout:
                line = line.strip()
                if line:
                    tail[:] = [*tail[-10:], line]
                    if line.startswith(("[Kineo]", "====", "WARNING")):
                        log(line)

        reader = threading.Thread(target=read_lines, daemon=True)
        reader.start()
        while process.poll() is None:
            if stop.wait(0.15):
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                        capture_output=True,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                if process.poll() is None:
                    process.kill()
                break
        process.wait()
        reader.join()
        _check(stop)
        if process.returncode:
            raise RuntimeError("解算进程未成功完成。\n" + "\n".join(tail[-4:]))


def _videos(project: Path) -> list[Path]:
    videos = sorted(
        (f for f in (project / "videos").glob("*") if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS),
        key=lambda p: (len(p.stem), p.stem),
    )
    if len(videos) < 2 or any(
        v.stem != f"cam{i:02d}" or v.suffix.lower() != ".mp4" for i, v in enumerate(videos, 1)
    ):
        raise ValueError("请先按机位顺序导入至少两路视频，从 cam01 连续编号。")
    return videos


def _active(project: Path) -> Path | None:
    return max((project / "calibration").glob("*.toml"), key=lambda p: p.stat().st_mtime, default=None)


def references(project: Path) -> list[Path]:
    return sorted(p for p in (project / "calibration").glob("*.toml") if p.is_file() and p.resolve() == p)


def _reference(project: Path, options: KineoOptions) -> Path | None:
    sources = references(project)
    if options.reference is not None:
        selected = next((p for p in sources if p.name == options.reference), None)
        if selected is None:
            raise ValueError("所选对照文件已更改或不存在，请重新选择。")
        return selected
    if len(sources) > 1:
        raise ValueError("项目有多份标定，请明确选择内参或对照文件。")
    return sources[0] if sources else None


def _camera_table(path: Path) -> dict:
    table = toml.loads(path.read_text(encoding="utf-8-sig"))
    rows = {}
    for key, row in table.items():
        if not isinstance(row, dict) or "matrix" not in row:
            continue
        name = row.get("name", key)
        if not isinstance(name, str) or not name or name in rows:
            raise ValueError("标定文件中机位名称为空或重复。")
        rows[name] = row
    return rows


def _describe(videos: list[Path], known: Path | None) -> tuple[list[dict], float]:
    table = _camera_table(known) if known else {}
    if known and set(table) != {video.stem for video in videos}:
        raise ValueError("所选内参文件的机位名或数量与测试视频不符。")
    cameras, rates = [], []
    for video in videos:
        capture = cv2.VideoCapture(str(video))
        try:
            ok, frame = capture.read()
            fps = capture.get(cv2.CAP_PROP_FPS)
        finally:
            capture.release()
        if not ok or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"{video.name} 画面或帧率无法读取。")
        rates.append(fps)
        name = video.stem
        camera = dict(name=name, size=[frame.shape[1], frame.shape[0]], video=str(video))
        if known:
            c = table.get(name, {})
            if (
                c.get("name", name) != name
                or c.get("size") != camera["size"]
                or c.get("fisheye")
                or "distortions" not in c
            ):
                raise ValueError(f"{name} 无匹配内参，请核对机位、方向和分辨率。仅支持普通镜头。")
            camera["matrix"], camera["distortions"] = camera_intrinsics(
                c["matrix"], c["distortions"], camera["size"]
            )
        cameras.append(camera)
    if not np.allclose(rates, rates[0], rtol=0.002):
        raise ValueError("各路视频帧率不一致，请先对齐到同一时间轴。")
    return cameras, rates[0]


def _snapshot(project: Path, options: KineoOptions, stop: threading.Event) -> str:
    videos = _videos(project)
    files = [project / "Config.toml", *videos]
    if options.intrinsics == "board":
        files.extend(board_clips(project, videos))
    files.extend(references(project))
    active = _active(project)
    if options.poses == "sync":
        files.extend(sorted((project / "pose-sync").glob("*_json/*.json")))
    h = hashlib.sha256()
    h.update(json.dumps(asdict(options), sort_keys=True).encode())
    h.update(active.name.encode() if active else b"")
    for file in files:
        _check(stop)
        h.update(file.relative_to(project).as_posix().encode() + b"\0")
        if file.exists():
            h.update(bytes.fromhex(runtime.digest(file)))
    return h.hexdigest()


def _detect(
    project: Path, videos: list[Path], job: Path, options: KineoOptions, log: Log, stop: threading.Event
) -> Path:
    if options.poses == "sync":
        return project / "pose-sync"
    log("在临时工作区识别单人姿态。")
    (job / "videos").mkdir()
    (job / "calibration").mkdir()
    for video in videos:
        _check(stop)
        try:
            os.link(video, job / "videos" / video.name)
        except OSError:
            shutil.copy2(video, job / "videos" / video.name)
    config = build_config_dict(job, PipelineSettings(project_name=job.name, save_overlay_video=False))
    config["pose"].update(parallel_workers_pose=1, save_video="none")
    (job / "Config.toml").write_text(toml.dumps(config), encoding="utf-8")
    command = [
        str(SPORTS3D_PYTHON),
        "-m",
        "pose2sim_pipeline_gui.pipeline_cli",
        "run",
        "--project-dir",
        str(job),
        "--steps",
        "poseEstimation",
    ]
    if options.poses == "video":
        command.append("synchronization")
    _run(command, CODE_ROOT, log, stop)
    return job / ("pose-sync" if options.poses == "video" else "pose")


def _keypoints(path: Path, size: list[int]) -> np.ndarray:
    people = json.loads(path.read_text(encoding="utf-8"))["people"]
    valid = []
    for person in people:
        coords = np.asarray(person["pose_keypoints_2d"], dtype=float)
        if coords.size not in (17 * 3, 26 * 3, 133 * 3):
            raise ValueError("仅支持 COCO 17、HALPE 26 或 COCO 133 的人体关键点。")
        points = coords.reshape(-1, 3)[:17].copy()
        mask = (
            np.isfinite(points).all(axis=1)
            & (points[:, :2] >= 0).all(axis=1)
            & (points[:, :2] < size).all(axis=1)
            & (points[:, 2] > 0.5)
        )
        points[~mask] = 0
        if mask.sum() >= 5:
            valid.append(points)
    if len(valid) > 1:
        raise ValueError(f"{path.name} 识别出多个人。请使用同一人单独运动的片段。")
    return valid[0] if valid else np.zeros((17, 3))


def _samples(root: Path, cameras: list[dict], stop: threading.Event) -> tuple[np.ndarray, np.ndarray]:
    series = []
    for cam in cameras:
        frames = {}
        for file in (root / (cam["name"] + "_json")).glob("*.json"):
            match = re.search(r"_(\d+)(?:_keypoints)?$", file.stem)
            if not match or int(match[1]) in frames:
                raise ValueError("姿态帧编号缺失或有重复。")
            frames[int(match[1])] = file
        if not frames:
            raise ValueError(f"{cam['name']} 没有同步姿态，请选择从视频重新识别并同步。")
        if root.name == "pose-sync":
            from .live_sources import recorded_video_issue

            issue = recorded_video_issue(Path(cam["video"]), frames.values(), stop)
            if issue:
                raise ValueError(f"{cam['name']} {issue}，请核对视频或重新识别。")
        series.append(frames)
    common = sorted(set.intersection(*(set(s) for s in series)))
    if len(common) < 25:
        raise ValueError("需要至少 25 帧共有的姿态数据。请检查视频长度和同步结果。")
    frame_ids = np.array(common)[np.linspace(0, len(common) - 1, min(600, len(common)), dtype=int)]
    rows = []
    for i in frame_ids:
        _check(stop)
        rows.append([_keypoints(s[i], c["size"]) for s, c in zip(series, cameras)])
    points = np.asarray(rows, dtype=np.float32)
    for j, cam in enumerate(cameras):
        view = points[:, j]
        reliable = view[:, :, 2] > 0.5
        if np.sum(reliable.sum(axis=1) >= 5) < 20:
            raise ValueError(f"{cam['name']} 可见人体不足，请检查遮挡。")
        if not any(
            np.linalg.norm(np.ptp(view[reliable[:, k], k, :2], axis=0)) > 0.03 * min(cam["size"])
            for k in range(5, 17)
            if reliable[:, k].sum() >= 10
        ):
            raise ValueError(f"{cam['name']} 人体运动幅度不足，请让受试者在共同视野内移动。")
    return points, frame_ids


def _write_json(file: Path, value) -> None:
    file.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _fit_board(project, videos, cameras, options, job, log, stop):
    clips = board_clips(project, videos)
    _write_json(
        job / "board_input.json",
        dict(
            settings=asdict(options.board),
            cameras=[dict(name=c["name"], size=c["size"], clip=str(p)) for c, p in zip(cameras, clips)],
        ),
    )
    _run(
        [str(SPORTS3D_PYTHON), "-B", "-m", "pose2sim_pipeline_gui.kineo_board", str(job)], CODE_ROOT, log, stop
    )
    result = json.loads((job / "board_result.json").read_text(encoding="utf-8"))
    for cam in cameras:
        data = result["cameras"][cam["name"]]
        cam["matrix"], cam["distortions"] = camera_intrinsics(data["matrix"], data["distortions"], cam["size"])
    return result


def _locked_intrinsics(cameras, result):
    # Kineo stores parameters as float32. Reject changed intrinsics and
    # serialize original precision for any downstream camera consumer.
    for camera in cameras:
        for key in ("matrix", "distortions"):
            if not np.allclose(camera[key], result[camera["name"]][key], rtol=1e-6, atol=1e-7):
                raise ValueError("解算器改变了固定内参，已停止。请检查 Kineo 版本。")
            result[camera["name"]][key] = camera[key]


def _comparison(result, reference, samples):
    if not reference:
        return None
    report = dict(file=reference.name, sha256=runtime.digest(reference))
    try:
        report["cameras"] = compare(result, _camera_table(reference), samples)
    except (KeyError, TypeError, ValueError, OverflowError, OSError, cv2.error, np.linalg.LinAlgError) as exc:
        report["unavailable"] = str(exc)[:180] or "对照标定格式异常"
    return report


def calibrate(
    project: Path, options: KineoOptions, log: Log = print, stop: threading.Event | None = None
) -> Candidate:
    stop = stop or threading.Event()
    project = _project(project)
    videos = _videos(project)
    signature = _snapshot(project, options, stop)
    config_path = project / "Config.toml"
    config = toml.load(config_path) if config_path.exists() else {}
    if options.poses == "sync":
        model = config.get("pose", {}).get("pose_model", "").lower()
        if model not in (
            "body_with_feet",
            "body",
            "whole_body",
            "whole_body_wrist",
            "halpe_26",
            "coco_17",
            "coco_133",
        ):
            raise ValueError("无法确认已有同步姿态的人体模型。请从视频重新识别。")
    reference = _reference(project, options)
    known = reference if options.intrinsics == "known" else None
    if options.intrinsics == "known" and known is None:
        raise ValueError("项目没有可复用的内参。可选择 MoGe 自动估计。")
    log("核对相机、输入文件及解算组件。")
    cameras, fps = _describe(videos, known)
    runtime.verify_runtime(options.intrinsics == "moge")
    scratch = assert_under_workspace(WORKSPACE_ROOT / ".lab" / "kineo")
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch, prefix="solve-") as temporary:
        job = Path(temporary)
        board_result = (
            _fit_board(project, videos, cameras, options, job, log, stop)
            if options.intrinsics == "board"
            else None
        )
        root = _detect(project, videos, job, options, log, stop)
        points, frame_ids = _samples(root, cameras, stop)
        held = np.arange(len(points)) % 5 == 4
        log(f"{len(cameras)} 个机位，拟合 {int((~held).sum())} 帧，验证 {int(held.sum())} 帧。")
        _write_json(job / "input.json", {**asdict(options), "cameras": cameras})
        np.savez(job / "points.npz", points=points[~held], times=frame_ids[~held] / fps)
        _run(
            [
                str(runtime.PYTHON),
                "-I",
                "-B",
                "-X",
                "utf8",
                "-u",
                str(Path(__file__).with_name("kineo_worker.py")),
                str(job),
                str(runtime.KINEO),
                str(runtime.MOGE),
                str(runtime.MODEL),
            ],
            job,
            log,
            stop,
        )
        result = convert_exports(job / "exports", cameras, options.baseline_m)
        if options.intrinsics != "moge":
            _locked_intrinsics(cameras, result)
        quality = evaluate(result, points[held])
        comparison = _comparison(result, reference, points[held])
        if signature != _snapshot(project, options, stop):
            raise ValueError("解算期间输入发生变化，请重新标定。")
        folder = project / WORK / uuid4().hex
        folder.mkdir(parents=True)
        shutil.copytree(job / "exports", folder / "exports")
        (folder / NAME).write_text(toml.dumps(result), encoding="utf-8")
        _write_json(
            folder / "quality.json",
            dict(
                kineo_commit=runtime.REVISION,
                inputs=signature,
                parameters=asdict(options),
                model_sha256=runtime.MODEL_HASH if options.intrinsics == "moge" else None,
                frame_ids=frame_ids.tolist(),
                validation_ids=frame_ids[held].tolist(),
                quality=quality,
                camera_order=[c["name"] for c in cameras],
                known_intrinsics=known.name if known else None,
                board_fit=board_result,
                comparison=comparison,
                schema=2,
            ),
        )
    return Candidate(
        project, folder, signature, options, quality, runtime.digest(folder / NAME), comparison, board_result
    )


def _replace(file: Path, content: bytes | None, timestamp: int | None = None) -> None:
    if content is None:
        file.unlink(missing_ok=True)
        return
    staged = file.with_name(f".{file.name}.{uuid4().hex}.tmp")
    try:
        staged.write_bytes(content)
        if timestamp is not None:
            os.utime(staged, ns=(timestamp, timestamp))
        staged.replace(file)
    finally:
        staged.unlink(missing_ok=True)


def _commit(updates: list[tuple[Path, bytes | None, int | None]]) -> None:
    undo = []
    try:
        for file, content, timestamp in updates:
            if file.is_symlink():
                raise ValueError("安全检查失败，无法覆盖链接文件。")
            previous = (
                (file, file.read_bytes(), file.stat().st_mtime_ns) if file.exists() else (file, None, None)
            )
            _replace(file, content, timestamp)
            undo.append(previous)
    except Exception:
        for backup in reversed(undo):
            _replace(*backup)
        raise


def _save_backup(path: Path, target: Path) -> dict | None:
    if not path.exists():
        return None
    shutil.copy2(path, target)
    return {"digest": runtime.digest(target), "mtime_ns": path.stat().st_mtime_ns}


def apply_candidate(candidate: Candidate, stop: threading.Event | None = None) -> None:
    stop = stop or threading.Event()
    project = _project(candidate.project)
    folder = candidate.folder
    if folder.resolve().parent != project / WORK or not re.fullmatch("[0-9a-f]{32}", folder.name):
        raise ValueError("候选标定不属于此项目。")
    data = (folder / NAME).read_bytes()
    if hashlib.sha256(data).hexdigest() != candidate.calibration_hash:
        raise ValueError("候选标定文件已被修改，请重新标定。")
    if candidate.signature != _snapshot(project, candidate.options, stop):
        raise ValueError("视频、配置、同步资料或当前标定已改变，请重新标定。")
    target = project / "calibration" / NAME
    target.parent.mkdir(exist_ok=True)
    config_path = project / "Config.toml"
    config = (
        toml.load(config_path)
        if config_path.exists()
        else build_config_dict(project, PipelineSettings(project_name=project.name))
    )
    calibration = config.setdefault("calibration", {})
    calibration["calibration_type"] = "convert"
    calibration.setdefault("convert", {})["convert_from"] = "anipose"
    if candidate.options.board is not None:
        board = candidate.options.board
        intr = calibration.setdefault("calculate", {}).setdefault("intrinsics", {})
        intr.update(
            board_type=board.kind,
            corners_nb=list(board.corners),
            square_size=board.size_mm,
            marker_resolution=board.marker_bits,
        )
        if "intrinsics_corners_nb" in intr:
            intr["intrinsics_corners_nb"] = list(board.corners)
        if "intrinsics_square_size" in intr:
            intr["intrinsics_square_size"] = board.size_mm
    config.setdefault("triangulation", {})["undistort_points"] = True
    new_config = toml.dumps(config).encode()
    # Kineo is a producer of Anipose-compatible parameters. Pose2Sim picks the
    # newest top-level .toml by timestamp, so keep all drafts outside that folder.
    others = [f for f in target.parent.glob("*.toml") if f != target]
    new_time = max(time.time_ns(), max((f.stat().st_mtime_ns for f in others), default=0) + 1_000_000)
    record = dict(
        run=folder.name,
        active=candidate.calibration_hash,
        config=hashlib.sha256(new_config).hexdigest(),
        old_config=_save_backup(config_path, folder / "previous_config.bin"),
        old_target=_save_backup(target, folder / "previous_camera.bin"),
    )
    _check(stop)
    _commit(
        [
            (target, data, new_time),
            (config_path, new_config, None),
            (project / WORK / "active.json", json.dumps(record).encode(), None),
        ]
    )


def rollback(project: Path) -> None:
    project = _project(project)
    pointer = project / WORK / "active.json"
    record = json.loads(pointer.read_text(encoding="utf-8"))
    folder = project / WORK / record["run"]
    if not re.fullmatch("[0-9a-f]{32}", record["run"]) or folder.resolve().parent != project / WORK:
        raise ValueError("备份路径异常。")
    config_path = project / "Config.toml"
    target = project / "calibration" / NAME
    if _active(project) != target or runtime.digest(target) != record["active"]:
        raise ValueError("当前标定已经改变，未覆盖现有结果。")
    if runtime.digest(config_path) != record["config"]:
        raise ValueError(f"配置已修改，无法安全撤销。原配置备份保存在 {folder}。")

    def restore(file: Path, key: str, filename: str):
        info = record[key]
        if not info:
            return file, None, None
        storage = folder / filename
        if storage.resolve().parent != folder or runtime.digest(storage) != info["digest"]:
            raise ValueError("备份校验失败，未覆盖当前文件。")
        return file, storage.read_bytes(), info["mtime_ns"]

    _commit(
        [
            restore(target, "old_target", "previous_camera.bin"),
            restore(config_path, "old_config", "previous_config.bin"),
            (pointer, None, None),
        ]
    )
