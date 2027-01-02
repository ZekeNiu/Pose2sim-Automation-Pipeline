"""Non-destructive 2D review. Only a saved MotionLab revision may be updated."""

from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import io
from itertools import pairwise
import json
from pathlib import Path
import re
import shutil
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import toml

from .config_builder import build_config_dict
from .lab_projects import archive_results, fresh, inputs_changed, remember_inputs, signature, videos
from .live_sources import _pose_files, recorded_video_issue
from .models import PipelineSettings
from .paths import WORKSPACE_ROOT, assert_under_workspace
from .project_state import calibration_import_pending
from .runner import PipelineRunner
from .workspace import ProjectWorkspace

LOG = "source/pose_editor.json"
PENDING = "source/pose_editor.pending"
VERSIONS = "source/pose_versions"
RAW = "pose"
ALIGNED = "pose-associated"
SYNC = "pose-sync"
Key = tuple[int, int, int, int]  # camera, frame number (not a list offset), person, keypoint
Point = tuple[float, float, float]
EMPTY: Point = (0.0, 0.0, 0.0)
MODELS = {
    "BODY_WITH_FEET": 26,
    "LOWER_BODY": 26,
    "HALPE_26": 26,
    "BODY": 17,
    "COCO_17": 17,
    "WHOLE_BODY": 133,
    "WHOLE_BODY_WRIST": 133,
    "COCO_133": 133,
    "BODY_25": 25,
    "HAND": 21,
    "FACE": 106,
}


def is_revision(project_dir: Path) -> bool:
    return any((Path(project_dir) / name).is_file() for name in (LOG, PENDING))


def _camera_dir(layer: str, camera: Path):
    return Path(layer) / (camera.stem + "_json")


def has_poses(trial: Path) -> bool:
    return any(next((trial / _camera_dir(RAW, p)).glob("*.json"), None) for p in videos(trial))


def _merge(base: dict, other: dict):
    for key, value in other.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value


def trial_config(project: Path, trial: Path, settings: PipelineSettings | None = None):
    config = {}
    for folder in dict.fromkeys((project, trial)):
        path = folder / "Config.toml"
        if path.is_file():
            _merge(config, toml.load(path))
    if not config:
        config = build_config_dict(trial, settings or PipelineSettings(project_name=trial.name))
    # Only the active copy is modified. Re-entering the upstream Tk utility
    # after a deliberate use of the desktop editor would duplicate the work.
    config.setdefault("pose", {})["run_pose_editor"] = False
    return config


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _video_hashes(paths):
    hashes = {}
    for path in paths:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                digest.update(block)
        hashes[path.name] = digest.hexdigest()
    return hashes


def _snapshot(folder: Path, token: str):
    """Read only the editor log and frame JSONs, never extract arbitrary paths."""
    if not re.fullmatch("[0-9a-f]{64}", token):
        raise ValueError("校对备份编号无效。")
    blob = assert_under_workspace(folder / VERSIONS / (token + ".zip")).read_bytes()
    if _hash(blob) != token:
        raise ValueError("校对备份校验失败，未改动当前数据。")
    result = {}
    with ZipFile(io.BytesIO(blob)) as z:
        for key in z.namelist():
            path = Path(key)
            if key != LOG and not (
                len(path.parts) == 3 and path.parts[0] in (RAW, SYNC, ALIGNED)
                and path.parent.name.endswith("_json") and path.suffix == ".json"
            ):
                raise ValueError("校对备份中存在无效路径。")
            if ":" in key or (folder / path).resolve() != folder / path:
                raise ValueError("校对备份中的路径已改变。")
            result[key] = z.read(key)
    if LOG not in result:
        raise ValueError("校对备份缺少修改记录。")
    return result


def _replace_files(folder: Path, files):
    # Each replace is atomic. The pending marker protects the whole set.
    with tempfile.TemporaryDirectory(dir=WORKSPACE_ROOT) as temp:
        staged = Path(temp) / "next"
        for key in sorted(files, key=lambda name: name == LOG):
            staged.write_bytes(files[key])
            staged.replace(folder / key)


def _recover(folder: Path):
    pending = folder / PENDING
    if not pending.is_file():
        return
    state = json.loads(pending.read_text(encoding="utf-8"))
    old = _snapshot(folder, state["previous"])
    for key, data in old.items():
        current = (folder / key).read_bytes()
        if current != data and _hash(current) != state["writing"][key]:
            raise ValueError("中断后关键点被其他程序修改，已停止恢复并保留备份。")
    _replace_files(folder, old)
    pending.unlink()
    history = state.get("history")
    return history if history and Path(history).is_dir() else None


@contextmanager
def _revision_lock(folder: Path):
    from PySide6.QtCore import QLockFile

    lock = QLockFile(str(folder / "source/pose_editor.lock"))
    lock.setStaleLockTime(0)  # A long-running analysis must not time out.
    if not lock.tryLock(0):
        raise ValueError("该校对版正在保存或分析，请稍后再试。")
    try:
        yield _recover(folder)
    finally:
        lock.unlock()


def _archive_downstream(w, layer, log, before_move=None):
    # Pose2Sim prefers existing synchronized and associated files. For a
    # raw edit these are downstream outputs, never authoritative inputs.
    keep = (RAW,) if layer == RAW else (RAW, SYNC, ALIGNED)
    history = archive_results(w, preserve=keep, before_move=before_move)
    if history.exists():
        log(f"已保留校对输入，旧的下游结果已归档至 {history}")
    return history


def _read(path):
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
        people = data["people"]
        if not isinstance(people, list):
            raise ValueError
        points = []
        for p in people:
            a = np.asarray(p.get("pose_keypoints_2d") or [], dtype=np.float64).reshape(-1, 3)
            # Pose2Sim writes NaN triplets for absent observations. A partially
            # malformed triplet must not silently become a valid observation.
            a[np.isnan(a).all(axis=1)] = EMPTY
            if not np.isfinite(a).all():
                raise ValueError
            points.append(a)
        return points, _hash(raw)
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        raise ValueError(f"二维关键点文件无效。{path.name}") from exc


def _identity(points):
    if not len(points) or not (points[:, 2] > 0).any():
        return None
    return _hash(points.tobytes())


def _mapping(raw: dict, other: dict):
    """Resolve a layer only when all unambiguous detections agree on the time shift.

    An identity is the exact vector of every x, y, confidence tuple. Rows
    repeated across raw frames cannot establish a shift. Never infer a person
    slot from its array index in an independently processed JSON.
    """
    lookup = {}
    for number, people in raw.items():
        for slot, point in enumerate(people):
            key = _identity(point)
            if key is not None:
                lookup[key] = None if key in lookup else (number, slot)
    votes = {}
    for frame, people in other.items():
        for point in people:
            key = _identity(point)
            if key is None:
                continue
            if key not in lookup:
                return None
            if lookup[key] is not None:
                offset = lookup[key][0] - frame
                votes.setdefault(offset, set()).add(frame)
    if len(votes) != 1 or len(next(iter(votes.values()))) < 2:
        return None
    offset = next(iter(votes))
    links = {}
    for frame, people in other.items():
        originals = raw.get(frame + offset)
        if originals is None:
            return None
        taken = set()
        for slot, point in enumerate(people):
            key = _identity(point)
            if key is None:
                continue
            matches = [i for i, p in enumerate(originals) if _identity(p) == key]
            if len(matches) != 1 or matches[0] in taken:
                return None
            taken.add(matches[0])
            links[frame, slot] = (frame + offset, matches[0])
    return offset, links


def _check_cancel(runner):
    if runner and runner.cancelled:
        raise InterruptedError("已停止校对，原试次未更改。")


def _write_config(destination, config, actual):
    cfg = copy.deepcopy(config)
    cfg.setdefault("project", {})["project_dir"] = str(actual)
    (destination / "Config.toml").write_text(toml.dumps(cfg), encoding="utf-8")


def _copy_videos(paths, destination, runner):
    dest = destination / "videos"
    dest.mkdir()
    for p in paths:
        _check_cancel(runner)
        shutil.copy2(p, dest / p.name)


@dataclass
class Clip:
    video: Path
    count: int
    width: int
    height: int
    fps: float
    stamp: tuple[int, int]
    offset: int = 0

    @classmethod
    def open(cls, video):
        import cv2

        cap = cv2.VideoCapture(str(video))
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            ok, img = cap.read()
            if not ok or count < 1:
                raise ValueError(f"不能解码视频。{video.name}")
            h, w = img.shape[:2]
            return cls(video, count, w, h, float(cap.get(cv2.CAP_PROP_FPS)), _stamp(video))
        finally:
            cap.release()


def _calibration(project, trial, clips):
    from Pose2Sim.Utilities import pose_editor_checks

    from .trial_group import calibration_changed

    for folder in dict.fromkeys((trial, project)):
        if calibration_changed(folder):
            return None, None, "机位已变动，请先重新校准。"
        if calibration_import_pending(folder):
            return None, None, "新增校准资料待处理"
        files = list((folder / "calibration").glob("*.toml"))
        if not files:
            continue
        path = max(files, key=lambda p: p.stat().st_mtime_ns)
        try:
            cams = pose_editor_checks.load_cameras(path)
            if len(cams) != len(clips):
                return None, None, "标定与录像的机位数量不一致"
            size_warning = ""
            for clip, cam in zip(clips, cams):
                if clip.video.stem.casefold() not in (str(cam.key).casefold(), str(cam.name).casefold()):
                    return None, None, "标定中的机位名称或顺序未通过核对"
                if tuple(cam.size) != (clip.width, clip.height):
                    size_warning = "标定与录像的分辨率不同"
            return path, cams, size_warning
        except (OSError, KeyError, ValueError, TypeError, RuntimeError):
            return None, None, "校准参数无法读取"
    return None, None, "缺少有效标定"


def _prepare_pose(root, config, runner, log):
    cfg = copy.deepcopy(config)
    cfg.setdefault("pose", {}).update(
        display_detection=False,
        save_video="none",
        blur_faces=False,
        output_format="openpose",
        parallel_workers_pose=1,
        run_pose_editor=False,
    )
    cfg.setdefault("project", {})["frame_range"] = "auto"
    _write_config(root, cfg, root)
    result = runner.run_steps(root, ["poseEstimation"], False, log)
    _check_cancel(runner)
    if not result.ok:
        raise ValueError(result.error_summary or "识别失败，请检查环境中的姿态模型和运行日志。")


@dataclass(frozen=True)
class Review:
    problems: dict[Key, tuple[str, ...]]
    note: str
    suggestions: dict[Key, tuple[float, float]]
    gaps: dict[Key, str] = field(default_factory=dict)

    def intervals(self, choice="全部提示"):
        """Keep exact edit keys, group contiguous samples for navigation only."""
        groups = {}
        for source in (self.problems, self.gaps):
            for key, tags in source.items():
                c, n, p, k = key
                for tag in ((tags,) if isinstance(tags, str) else tags):
                    if choice in ("全部提示", tag):
                        groups.setdefault((c, p, k, tag), []).append(n)
        rows = []
        for (c, p, k, tag), frames in groups.items():
            frames.sort()
            start = last = frames[0]
            for n in frames[1:]:
                if n != last + 1:
                    rows.append(((c, start, p, k), last, tag))
                    start = n
                last = n
            rows.append(((c, start, p, k), last, tag))
        return sorted(rows, key=lambda r: (r[0][1], r[0][0], r[0][3], r[2]))


class Session:
    """Load one selected trial. Editing is sparse and reversible in memory."""

    def __init__(self, project: Path, trial: Path, *, mode="best", settings=None, runner=None, log=print):
        from Pose2Sim.Utilities.pose_editor import skeleton_for

        self.trial = assert_under_workspace(trial)
        self.project = assert_under_workspace(project)
        if self.trial != self.project and self.trial.parent != self.project:
            raise ValueError("请选择项目中的一个试次。")
        self.recovery_note = ""
        if (self.trial / PENDING).exists():
            with _revision_lock(self.trial) as history:
                self.recovery_note = "上次保存中断，已恢复至此前的校对版。"
                if history:
                    self.recovery_note += f"下游历史结果位置为 {history}"
                log(self.recovery_note)
        self.previous_log = (self.trial / LOG).read_bytes() if is_revision(self.trial) else None
        self.revision_info = json.loads(self.previous_log) if self.previous_log else {}
        self.clips = [Clip.open(p) for p in videos(self.trial)]
        from .analysis_time import verify_timeline
        self.timeline = verify_timeline(self.trial)
        if self.timeline:
            indices = self.timeline.get("indices")
            if (not isinstance(indices, list) or len(indices) != len(self.clips)
                    or any(not isinstance(ix, list) or len(ix) != clip.count
                           or any(type(n) is not int or n < -1 for n in ix)
                           or any(b <= a for a, b in pairwise(n for n in ix if n >= 0))
                           for ix, clip in zip(indices, self.clips))):
                raise ValueError("工作帧与原片帧对应不完整，请重新核对视频同步。")
        if not self.clips:
            raise ValueError("先在视频页导入录像，再校对关键点。")
        if len({c.video.stem.casefold() for c in self.clips}) != len(self.clips):
            raise ValueError("机位文件名重复，请先为每路录像设置唯一名称。")
        self.config = trial_config(self.project, self.trial, settings)
        self.configs = {
            d / "Config.toml": _stamp(d / "Config.toml") if (d / "Config.toml").is_file() else None
            for d in {self.trial, self.project}
        }
        self.calibration, self.cameras, self.calibration_note = _calibration(
            self.project, self.trial, self.clips
        )
        self.calib_hash = _hash(self.calibration.read_bytes()) if self.calibration else None
        self.mode = mode
        self.layer = RAW
        self.layers = {}
        self.hashes = {}
        self.paths = {}
        self.links = {}
        self.notice = ""
        self.edits: dict[Key, Point] = {}
        self.history = []
        self.redo_stack = []
        self.model = str(self.config["pose"].get("pose_model") or "Body_with_feet")
        self.width = 0
        self._temp = None
        self.source = self.trial
        if mode == "detect":
            runner = runner or PipelineRunner()
            log("正在独立副本识别全部帧…")
            self._temp = tempfile.TemporaryDirectory(dir=WORKSPACE_ROOT)
            self.source = Path(self._temp.name)
            _copy_videos([c.video for c in self.clips], self.source, runner)
            _prepare_pose(self.source, self.config, runner, log)
        if mode == "blank":
            self.layers[RAW] = [{} for clip in self.clips]
        else:
            self._load(RAW, runner)
            if mode == "best" and self.revision_info.get("input_layer") != RAW:
                self._aligned(runner)
        if not self.width:
            self.width = MODELS.get(self.model.upper(), 0)
        if not self.width:
            raise ValueError("此模型没有可辨认的点位定义，请先运行二维姿态识别。")
        self.names, self.lines, *_ = skeleton_for(self.width, self.model, config=self.config)
        self.records = self.layers[self.layer]
        self.person_count = max(
            1, max((len(items) for block in self.records for items in block.values()), default=0)
        )
        if self.layer == RAW:
            self.numbers = list(range(max(c.count for c in self.clips)))
            self.config.setdefault("project", {})["frame_range"] = "auto"
        else:
            self.numbers = sorted(set().union(*(b.keys() for b in self.records)))
        self.index = {n: i for i, n in enumerate(self.numbers)}
        self.can_update = False
        self.saved_keys = set()
        if self.previous_log is not None and self.mode in ("best", "raw") and self.trial == self.project:
            try:
                self.saved_keys = self._check_revision()
            except (ValueError, KeyError, TypeError, IndexError):
                self.notice = "当前来源与保存记录不一致，仅可另存。"
            else:
                self.can_update = True

    def _load(self, layer, runner):
        groups = []
        for camera, clip in enumerate(self.clips):
            folder = self.source / _camera_dir(layer, clip.video)
            files = _pose_files(folder)
            if not files:
                raise ValueError(f"{clip.video.stem} 缺少 {layer} 文件。")
            if self.source == self.trial and layer == RAW:
                issue = recorded_video_issue(clip.video, files.values())
                if issue:
                    raise ValueError(f"{clip.video.stem} {issue}。请先在「查看运动」核对原片，或重新识别。")
            records = {}
            for frame, path in sorted(files.items()):
                _check_cancel(runner)
                if layer == RAW and not (0 <= frame < clip.count):
                    raise ValueError(f"{path.name} 帧号超出影片范围，请重新识别。")
                people, digest = _read(path)
                for points in people:
                    if len(points):
                        if self.width and len(points) != self.width:
                            raise ValueError("文件中有不同的关键点模型，请重新识别。")
                        self.width = len(points)
                records[frame] = people
                self.paths[layer, camera, frame] = path
                self.hashes[path] = digest
            groups.append(records)
        self.layers[layer] = groups

    def _aligned(self, runner):
        for name in (ALIGNED, SYNC):
            if not (self.source / name).is_dir():
                if name == ALIGNED:
                    break
                continue
            try:
                self._load(name, runner)
                maps = [_mapping(a, b) for a, b in zip(self.layers[RAW], self.layers[name])]
                if any(m is None for m in maps):
                    raise ValueError("源帧或人物无法唯一匹配")
                if name == ALIGNED:
                    self.layer = ALIGNED
                    for camera, (offset, links) in enumerate(maps):
                        self.clips[camera].offset = offset
                        self.links[name, camera] = links
                else:
                    if any(offset != clip.offset for (offset, _), clip in zip(maps, self.clips)):
                        self.layer = RAW
                        self.layers.pop(ALIGNED, None)
                        self.links.clear()
                        for clip in self.clips:
                            clip.offset = 0
                        raise ValueError("同步与人物匹配的帧偏移不同，已改用原始检测。")
                    for camera, (_, links) in enumerate(maps):
                        self.links[name, camera] = {value: key for key, value in links.items()}
            except ValueError as exc:
                self.layers.pop(name, None)
                self.notice = f"{name} 未采用。{exc}"
                if name == ALIGNED:
                    break

    def close(self):
        if self._temp is not None:
            self._temp.cleanup()
            self._temp = None

    @property
    def can_analyze(self):
        return self.calibration is not None and len(self.clips) >= 2

    def source_frame(self, camera, frame):
        """Return the mapped zero-based original frame, -1 for a gap, None for no map."""
        index = frame + self.clips[camera].offset
        if not 0 <= index < self.clips[camera].count:
            return -1
        return self.timeline["indices"][camera][index] if self.timeline else None

    def available(self, camera, frame, person):
        if self.source_frame(camera, frame) == -1:
            return False
        if self.layer == ALIGNED:
            return (frame, person) in self.links[ALIGNED, camera]
        return 0 <= frame < self.clips[camera].count

    def points(self, camera, frame, person):
        entries = self.records[camera].get(frame, [])
        pts = np.zeros((self.width, 3), dtype=np.float64)
        if 0 <= person < len(entries) and len(entries[person]):
            pts[:] = entries[person]
        for kp in range(self.width):
            value = self.edits.get((camera, frame, person, kp))
            if value is not None:
                pts[kp] = value
        return pts

    def original_point(self, key: Key) -> Point:
        camera, frame, person, kp = key
        entries = self.records[camera].get(frame, [])
        if not (0 <= person < len(entries) and len(entries[person])):
            return EMPTY
        return tuple(map(float, entries[person][kp]))

    def _check_revision(self):
        info = self.revision_info
        if (
            info.get("version") != 1
            or info["trial"] == self.trial.relative_to(WORKSPACE_ROOT).as_posix()
            or self.layer != info["input_layer"]
            or self.model != info["model"]
            or {clip.video.stem: clip.offset for clip in self.clips} != info["offsets"]
        ):
            raise ValueError("机位、源帧、人物匹配或姿态模型已改变，请重新校对。")
        cameras = {clip.video.stem: i for i, clip in enumerate(self.clips)}
        saved = set()
        for change in info["changes"]:
            cam = cameras[change["camera"]]
            n, p, k = change["frame"], change["person_index"], change["keypoint_index"]
            if (
                not 0 <= p < len(self.records[cam].get(n, []))
                or not 0 <= k < self.width
                or self.names[k] != change["keypoint"]
                or self.original_point((cam, n, p, k)) != tuple(change["xyc"])
            ):
                raise ValueError("保存的手工点与当前二维数据不一致，已保留旧结果，请重新校对。")
            saved.add((cam, n, p, k))
        return saved

    def change(self, key: Key, point: Point):
        camera, frame, person, kp = key
        if not (
            0 <= camera < len(self.clips)
            and 0 <= person < self.person_count
            and 0 <= kp < self.width
            and self.available(camera, frame, person)
        ):
            raise ValueError("该帧没有可核对的人物，切换到原始全帧后可手动补点。")
        x, y, confidence = point
        clip = self.clips[camera]
        if not (0 <= x < clip.width and 0 <= y < clip.height and 0 <= confidence <= 1):
            raise ValueError("点位超出画面。")
        if confidence and x == y == 0:
            raise ValueError("图像原点为空值保留位置，请选取画面内的位置。")
        before = self.edits.get(key)
        if before == point or (before is None and self.original_point(key) == point):
            return
        self.edits[key] = point
        self.history.append((key, before, point))
        self.redo_stack.clear()

    def undo(self, redo=False):
        src, dest = (self.redo_stack, self.history) if redo else (self.history, self.redo_stack)
        if not src:
            return
        key, before, after = src.pop()
        dest.append((key, before, after))
        value = after if redo else before
        if value is None:
            self.edits.pop(key, None)
        else:
            self.edits[key] = value
        return key

    def inspect(self, person: int, threshold=0.4, jump_pct=9.0, camera_pct=9.0, *, allow_mismatch=False):
        """Use 0.10.51's checks. Relative thresholds use projected height, not metric centimetres."""
        from Pose2Sim.Utilities import pose_editor_checks as checks

        if not (0 <= threshold <= 1 and 0 < jump_pct and 0 < camera_pct):
            raise ValueError("请核对筛选范围。")
        if not 0 <= person < self.person_count:
            raise ValueError("请选择已有的人物编号。")
        data = np.zeros((len(self.clips), len(self.numbers), self.width, 3), np.float32)
        for camera, frames in enumerate(self.records):
            for frame, people in frames.items():
                if person < len(people) and len(people[person]):
                    data[camera, self.index[frame]] = people[person]
        for (camera, frame, p, kp), v in self.edits.items():
            if p == person:
                data[camera, self.index[frame], kp] = v
        problems = {}
        suggestions = {}
        gaps = {}
        if len(self.clips) < 3:
            note = "跨机位检查需至少 3 台相机"
        elif self.layer != ALIGNED:
            note = "原始帧未匹配人物，仅检查单机位"
        elif self.cameras is None or (self.calibration_note and not allow_mismatch):
            note = self.calibration_note or "缺少标定"
        else:
            note = ""
        usable = []
        for c in range(len(self.clips)):
            usable.append(np.array([self.available(c, n, person) for n in self.numbers]))
            # A synthetic black frame is never evidence, even if a detector hallucinated a point.
            data[c, ~usable[c]] = 0
        for c, block in enumerate(data):
            valid = checks.present(block)
            seen = valid.any(axis=1)
            for i, n in enumerate(self.numbers):
                work = n + self.clips[c].offset
                if not 0 <= work < self.clips[c].count:
                    continue
                if self.source_frame(c, n) == -1:
                    gaps[c, n, person, 0] = "无原片"
                elif not seen[i] and self.mode != "blank" and work in self.layers[RAW][c]:
                    raw = self.layers[RAW][c][work]
                    if not any(len(row) and checks.present(np.asarray(row)[None]).any() for row in raw):
                        gaps[c, n, person, 0] = "未检出人物"
                    elif self.layer == ALIGNED:
                        gaps[c, n, person, 0] = "人物未匹配"
            low = valid & (block[..., 2] < threshold)
            jump = checks.jumps(block, threshold) > jump_pct
            jump[1:][np.diff(self.numbers) != 1] = False
            gap = (~valid) & valid.any(axis=0) & seen[:, None]
            flags = [(low, "低置信度"), (jump, "跳变"), (gap, "缺失")]
            # A pair of confident simultaneous jumps that land by the opposite
            # side is a review cue. Never swap labels on the user's behalf.
            cross = np.zeros_like(valid)
            for left, name in enumerate(self.names):
                if not name.startswith("L") or "R" + name[1:] not in self.names:
                    continue
                right = self.names.index("R" + name[1:])
                both = jump[1:, left] & jump[1:, right]
                if not both.any():
                    continue
                pair = block[:, [left, right], :2]
                direct = np.linalg.norm(np.diff(pair, axis=0), axis=2).sum(axis=1)
                swapped = np.linalg.norm(pair[1:] - pair[:-1, ::-1], axis=2).sum(axis=1)
                cross[1:, left] = cross[1:, right] = both & (swapped < .5 * direct)
            flags.append((cross, "疑似左右互换"))
            jump[cross] = False
            if not note:
                try:
                    _, pct, proposed = checks.disagreement(data, self.cameras, c, threshold, usable=usable)
                except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                    note = "跨机位检查未完成"
                else:
                    flags.append(((pct > camera_pct) & seen[:, None], "机位分歧"))
                    clip = self.clips[c]
                    xy = proposed
                    inside = (
                        (xy[..., 0] >= 0)
                        & (xy[..., 0] < clip.width)
                        & (xy[..., 1] >= 0)
                        & (xy[..., 1] < clip.height)
                    )
                    for row, kp in zip(*np.nonzero(inside & (gap | low | (pct > camera_pct)))):
                        suggestions[c, self.numbers[row], person, int(kp)] = tuple(map(float, xy[row, kp]))
            for mask, reason in flags:
                for row, kp in zip(*np.nonzero(mask)):
                    key = c, self.numbers[row], person, int(kp)
                    problems[key] = problems.get(key, ()) + (reason,)
        if self.layer == ALIGNED and self.person_count == 1 and not self.edits:
            from .analysis_quality import length_alerts
            try:
                alerts = list(length_alerts(self.trial))
            except (ValueError, OSError, IndexError, RuntimeError):
                alerts = []
                note = "三维体段检查未完成"
            for n, marker in alerts:
                if n not in self.index or marker not in self.names:
                    continue
                # A spatial warning is shared by all views. Open just one
                # available view and show the others alongside, without edits.
                for c in range(len(self.clips)):
                    if usable[c][self.index[n]]:
                        key = c, n, person, self.names.index(marker)
                        problems[key] = problems.get(key, ()) + ("三维体段长度",)
                        break
        return Review(problems, note or "已检查多机位一致性", suggestions, gaps)

    def _verify(self):
        if self.timeline:
            from .analysis_time import verify_timeline
            if verify_timeline(self.trial) != self.timeline:
                raise ValueError("时间映射已改变，请重新打开校对。")
        if self.previous_log is not None and (self.trial / LOG).read_bytes() != self.previous_log:
            raise ValueError("该校对版已被其他窗口修改，请重新打开。")
        for path, before in self.configs.items():
            if (_stamp(path) if path.is_file() else None) != before:
                raise ValueError("配置已改变，请重新打开校对。")
        if videos(self.trial) != [c.video for c in self.clips] or any(
            _stamp(c.video) != c.stamp for c in self.clips
        ):
            raise ValueError("录像已改变，请重新打开校对。")
        if self.calibration:
            path, _, _ = _calibration(self.project, self.trial, self.clips)
            if path != self.calibration or _hash(path.read_bytes()) != self.calib_hash:
                raise ValueError("标定已改变，请重新打开校对。")

    def _edits_by_file(self):
        changes = {}
        for (cam, frame, person, kp), point in self.edits.items():
            changes.setdefault((self.layer, cam, frame), {})[person, kp] = point
            if self.layer == ALIGNED:
                # Exact source-person correspondence was proven during load.
                number, raw_person = self.links[ALIGNED, cam][frame, person]
                changes.setdefault((RAW, cam, number), {})[raw_person, kp] = point
                if SYNC in self.layers:
                    target = self.links[SYNC, cam].get((number, raw_person))
                    if target is not None:
                        sync_frame, sync_person = target
                        changes.setdefault((SYNC, cam, sync_frame), {})[sync_person, kp] = point
        return changes

    def _write_points(self, root, runner, *, changed_only=False):
        changes = self._edits_by_file()
        for layer, blocks in self.layers.items():
            for cam, records in enumerate(blocks):
                clip = self.clips[cam]
                rel = _camera_dir(layer, clip.video)
                dest = root / rel
                dest.mkdir(parents=True)
                if self.mode != "blank" and _pose_files(self.source / rel) != {
                    n: self.paths[layer, cam, n] for n in records
                }:
                    raise ValueError("关键点已改变，请重新打开校对。")
                numbers = range(clip.count) if layer == RAW and self.layer == RAW else records
                for n in numbers:
                    _check_cancel(runner)
                    key = layer, cam, n
                    path = self.paths.get(key)
                    if path:
                        raw = path.read_bytes()
                        if _hash(raw) != self.hashes[path]:
                            raise ValueError(f"{path.name} 已改变，请重新打开校对。")
                        target = dest / path.name
                        if key not in changes:
                            if not changed_only:
                                target.write_bytes(raw)
                            continue
                        data = json.loads(raw.decode("utf-8-sig"))
                        for item, points in zip(data["people"], records[n]):
                            if len(points):
                                item["pose_keypoints_2d"] = points.ravel().tolist()
                    else:
                        if changed_only:
                            raise ValueError("校对版缺少原始点位文件，请另存。")
                        target = dest / f"{clip.video.stem}_{n:06d}.json"
                        data = {"version": 1.3, "people": []}
                    people = data["people"]
                    for (person, kp), point in changes.get(key, {}).items():
                        while len(people) <= person:
                            people.append({"person_id": [-1], "pose_keypoints_2d": []})
                        item = people[person]
                        if not item.get("pose_keypoints_2d"):
                            item["pose_keypoints_2d"] = [0.0] * (3 * self.width)
                        item["pose_keypoints_2d"][kp * 3 : kp * 3 + 3] = list(point)
                    target.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    def _records_for_log(self, prior=()):
        records = {(v["camera"], v["frame"], v["person_index"], v["keypoint_index"]): v for v in prior}
        for key, point in sorted(self.edits.items()):
            c, n, p, k = key
            camera = self.clips[c].video.stem
            records[camera, n, p, k] = {
                "camera": camera,
                "frame": n,
                "person_index": p,
                "keypoint_index": k,
                "keypoint": self.names[k],
                "before_xyc": self.original_point(key),
                "xyc": point,
            }
        return list(records.values())

    def save(self, name, runner=None, log=print):
        """A failed copy or changed input never exposes a half-written revision."""
        from .analysis_time import capture_record
        if capture_record(self.trial):
            raise ValueError("请从视频同步后的试次进入校对，以保留统一时间轴。")
        w = fresh(name)
        self._verify()
        _check_cancel(runner)
        with tempfile.TemporaryDirectory(dir=WORKSPACE_ROOT) as temp:
            root = Path(temp) / "review"
            root.mkdir()
            cfg = copy.deepcopy(self.config)
            if self.calibration is not None:
                (root / "calibration").mkdir()
                from .lab_projects import copy_calibration
                copy_calibration(self.calibration, root)
                cal = cfg.setdefault("calibration", {})
                cal.update(calibration_type="convert")
                cal.setdefault("convert", {})["convert_from"] = "anipose"
            _write_config(root, cfg, w.project_dir)
            log("正在复制录像到校对副本…")
            _copy_videos([c.video for c in self.clips], root, runner)
            log("正在复核原始数据和手动修改…")
            self._write_points(root, runner)
            info = {
                "version": 1,
                "trial": self.trial.relative_to(WORKSPACE_ROOT).as_posix(),
                "input_layer": self.layer,
                "mode": self.mode,
                "model": self.model,
                "offsets": {c.video.stem: c.offset for c in self.clips},
                "video_sha256": _video_hashes(videos(root)),
                "changes": self._records_for_log(self.revision_info["changes"] if self.can_update else ()),
            }
            (root / "source").mkdir(exist_ok=True)
            timing = self.trial / "source/analysis_time.json"
            if timing.exists():
                from .analysis_time import verify_timeline
                verify_timeline(self.trial)
                shutil.copy2(timing, root / "source/analysis_time.json")
            (root / LOG).write_text(
                json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
            )
            self._verify()
            _check_cancel(runner)
            if w.project_dir.exists() or w.output_dir.exists():
                raise FileExistsError(f"{name} 已存在，请更换名称。")
            root.rename(w.project_dir)
        return w

    def update_revision(self, *, restore=False, log=print):
        """Commit changed 2D files in an existing revision without copying media."""
        if not self.can_update or (restore and self.edits) or (not restore and not self.edits):
            raise ValueError("只能保存已有校对版的修改。恢复前请另存或撤销当前修改。")
        folder = self.trial
        w = ProjectWorkspace(folder.relative_to(WORKSPACE_ROOT / "projects").as_posix())
        if w.project_dir != folder or w.status().is_batch:
            raise ValueError("只能更新独立的校对版试次。")
        with _revision_lock(folder), tempfile.TemporaryDirectory(dir=WORKSPACE_ROOT) as temp:
            self._verify()
            video_hashes = _video_hashes(videos(folder))
            if video_hashes != self.revision_info.get("video_sha256", video_hashes):
                raise ValueError("校对录像已改变，请另存并重新核对。")
            root = Path(temp)
            self._write_points(root, None, changed_only=True)
            if restore:
                files = _snapshot(folder, self.revision_info.get("previous", ""))
                current = {key: self.hashes.get(folder / key) for key in files if key != LOG}
                if current != self.revision_info.get("written_sha256"):
                    raise ValueError("待恢复帧中的其他数据已改变，已保留当前文件，请另存。")
                info = json.loads(files[LOG])
            else:
                files = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*.json")}
                info = dict(self.revision_info, changes=self._records_for_log(self.revision_info["changes"]))
            files[LOG] = self.previous_log
            backup = root / "previous.zip"
            with ZipFile(backup, "x", ZIP_DEFLATED) as z:
                for key in files:
                    path = folder / key
                    expected = _hash(self.previous_log) if key == LOG else self.hashes.get(path)
                    data = path.read_bytes()
                    if path.resolve() != path or _hash(data) != expected:
                        raise ValueError("校对文件已改变，请重新打开。")
                    z.writestr(key, data)
            token = _hash(backup.read_bytes())
            history = assert_under_workspace(folder / VERSIONS)
            if history != folder / VERSIONS:
                raise ValueError("校对备份目录已改变，请另存。")
            history.mkdir(exist_ok=True)
            backup.replace(history / (token + ".zip"))
            info.update(
                previous=token, video_sha256=video_hashes,
                written_sha256={k: _hash(v) for k, v in files.items() if k != LOG},
            )
            files[LOG] = json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
            state = {"previous": token, "writing": {k: _hash(v) for k, v in files.items()}}
            self._verify()

            def record_pending(history):
                state["history"] = str(history)
                pending = root / "pending"
                pending.write_text(json.dumps(state), encoding="utf-8")
                pending.replace(folder / PENDING)

            try:
                _archive_downstream(w, self.layer, log, before_move=record_pending)
                _replace_files(folder, files)
                (folder / PENDING).unlink()
            except Exception as exc:
                history = _recover(folder)
                if history:
                    raise ValueError(f"保存中断，点位已恢复。下游历史结果位置为 {history}。{exc}") from exc
                raise
        return w


def resume_revision(revision, runner, log=print, skip_sync=False, full=False):
    """Validate the saved edits before archiving any downstream results."""
    with _revision_lock(revision.project_dir) as history:
        if history:
            log(f"已恢复此前的校对版。下游历史结果位置为 {history}")
        return _resume_revision(revision, runner, log, skip_sync, full)


def _resume_revision(revision, runner, log, skip_sync, full):
    folder = revision.project_dir
    info = json.loads((folder / LOG).read_text(encoding="utf-8"))
    layer = info.get("input_layer")
    status = revision.status()
    if status.is_batch or layer not in (RAW, ALIGNED) or not status.has_config:
        raise ValueError("无法核对校对版来源，请在独立试次中重新打开关键点校对。")
    if layer == ALIGNED:
        skip_sync = not (folder / SYNC).is_dir()
    _check_cancel(runner)
    if not full and status.has_kinematics and not inputs_changed(revision, skip_sync):
        log("校对记录、二维点位和其他输入未变，仅重新生成报告。")
        result = runner.generate_reports(folder, log)
        _check_cancel(runner)
        if not result.ok:
            raise ValueError(result.error_summary or "报告生成失败。")
        if inputs_changed(revision, skip_sync):
            history = _archive_downstream(revision, layer, log)
            raise ValueError(f"生成报告期间输入已改变，请重新分析。结果已归档至 {history}")
        return revision

    log("正在核对校对记录、原片帧号和标定…")
    session = Session(folder, folder, mode="raw" if layer == RAW else "best", runner=runner)
    if not session.can_analyze or session.calibration_note:
        raise ValueError((session.calibration_note or "三维分析至少需要两个机位") + "。请先核对标定。")
    session._check_revision()
    if "video_sha256" in info and _video_hashes(videos(folder)) != info["video_sha256"]:
        raise ValueError("录像与校对记录不一致，请重新校对。")
    session._verify()
    _check_cancel(runner)
    _archive_downstream(revision, layer, log)
    return _rebuild(revision, runner, log, skip_sync)


def rebuild(revision, runner, log=print, skip_sync=False):
    """Resume after the edited layer with a clean downstream workspace."""
    with _revision_lock(revision.project_dir):
        return _rebuild(revision, runner, log, skip_sync)


def _rebuild(revision, runner, log, skip_sync):
    folder = revision.project_dir
    info = json.loads((folder / LOG).read_text(encoding="utf-8"))
    if info["input_layer"] not in (ALIGNED, RAW) or any(
        (folder / p).exists() for p in ("pose-3d", "kinematics")
    ):
        raise ValueError("请从校对窗口创建新副本后重算。")
    steps = ["triangulation", "filtering", "markerAugmentation", "kinematics", "reports"]
    if info["input_layer"] == RAW:
        steps = ["synchronization", "personAssociation", *steps]
    else:
        # A previous run either synchronized these cameras or the user had
        # hardware synchronization. Do not apply a second time shift.
        skip_sync = not (folder / SYNC).is_dir()
    before = signature(folder)
    result = runner.run_steps(folder, steps, skip_sync, log)
    _check_cancel(runner)
    if not result.ok:
        raise ValueError(result.error_summary or "下游分析失败，校对副本已保留。")
    if signature(folder) != before:
        history = _archive_downstream(revision, info["input_layer"], log)
        raise ValueError(f"分析期间输入已改变，请重新分析。结果已归档至 {history}")
    remember_inputs(revision, skip_sync, verified=before)
    return revision
