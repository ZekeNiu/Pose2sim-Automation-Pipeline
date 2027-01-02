"""Local project calibration. Files are read-only until the host adopts a candidate."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config_builder import parse_scene_points
from .lab_projects import included_trials, videos
from .realtime_calibration_core import candidate, match_parameters, read_parameters
from .realtime_calibration_fit import (
    Detection,
    Target,
    _camera,
    _project,
    detect,
    fit_board,
    fit_intrinsics,
    fit_scene,
)
from .workspace import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _video(path):
    if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError("请选择项目内的本地录像")
    cap = cv2.VideoCapture(str(path.resolve()))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"无法打开录像 {path.name}")
    return cap


def _spec(path):
    cap = _video(path)
    try:
        size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if min(size) <= 0 or count <= 0 or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"无法核对 {path.name} 的画幅、帧率或总帧数")
        return size, fps, count
    finally:
        cap.release()


@dataclass
class Frame:
    kind: str
    name: str
    path: Path
    index: int = 0
    count: int = 1
    stamp: tuple = field(init=False)
    points: dict = field(default_factory=dict)
    approved: bool = False
    omitted: bool = False

    def __post_init__(self):
        self.stamp = _stamp(self.path)

    @property
    def title(self):
        return self.path.name if self.count == 1 else f"第 {self.index + 1} 帧"

    def check(self):
        if _stamp(self.path) != self.stamp:
            raise ValueError("标定资料已变更，请返回后重新核对")

    def image(self):
        self.check()
        if self.path.suffix.lower() in IMAGE_EXTENSIONS:
            bgr = cv2.imdecode(np.fromfile(self.path, np.uint8), cv2.IMREAD_COLOR)
        else:
            cap = _video(self.path)
            try:
                if self.index and not cap.set(cv2.CAP_PROP_POS_FRAMES, self.index):
                    raise ValueError("无法定位标定帧")
                ok, bgr = cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - self.index - 1) > 0.5:
                    raise ValueError("读取的画面与指定帧号不一致，请先转为图片")
            finally:
                cap.release()
        if bgr is None or not bgr.size:
            raise ValueError(f"无法读取 {self.path.name}")
        return bgr

    def observe(self, xyz, size):
        if not set(self.points) <= set(range(len(xyz))):
            raise ValueError("点号与当前标定板或场景不一致")
        ids = sorted(k for k, p in self.points.items() if p is not None)
        uv = np.asarray([self.points[k] for k in ids], dtype=float)
        if len(ids) < 6 or np.linalg.matrix_rank(xyz[ids] - xyz[ids].mean(axis=0)) < 2:
            raise ValueError(f"{self.name} 至少需要六个分散且不共线的可见点")
        if (
            uv.shape != (len(ids), 2)
            or not np.isfinite(uv).all()
            or np.any(uv < -0.5)
            or np.any(uv >= np.asarray(size) - 0.5)
            or len(np.unique(uv, axis=0)) != len(ids)
        ):
            raise ValueError(f"{self.name} 存在越界或重复的点，请重新核对")
        if cv2.contourArea(cv2.convexHull(uv.astype("f"))) < 0.002 * np.prod(size):
            raise ValueError(f"{self.name} 有效选点范围太小，请换一幅画面")
        return Detection(xyz[ids], uv)

    def label(self, sample):
        return {
            "cam_name": self.name,
            "img_name": self.path.name,
            "frame_index": self.index,
            "visible_ids": sorted(k + 1 for k, p in self.points.items() if p is not None),
            "hidden_ids": sorted(k + 1 for k, p in self.points.items() if p is None),
            "image_points_2d": sample.uv.ravel().tolist(),
            "object_points_3d": sample.xyz.ravel().tolist(),
        }


def read_project(project, expected_sizes=None):
    """Resolve media slots by their recorded names, never by nearest image size."""
    folder = project / "calibration"
    sizes = {k: tuple(v) for k, v in (expected_sizes or {}).items()}
    frames, stamps = [], {}

    def add_size(name, size):
        if name in sizes and sizes[name] != size:
            raise ValueError(f"{name} 的录像与标定画幅不一致，请核对方向和分辨率")
        sizes[name] = size

    expected = set(sizes)
    for rel in included_trials(project):
        clips = videos(project / rel)
        if not clips:
            continue
        if any(p.stem in {q.stem for q in clips if q != p} for p in clips):
            raise ValueError("试次含同名机位，请先核对录像分配")
        names = {p.stem for p in clips}
        if expected and names != expected:
            raise ValueError("试次机位不一致，请先核对录像分配")
        expected = names
        for path in clips:
            stamps[path] = _stamp(path)
            add_size(path.stem, _spec(path)[0])
    for kind in ("intrinsics", "extrinsics"):
        base = folder / kind
        files = {}
        for path in sorted([*base.glob("*"), *base.glob("*/*")]):
            suffix = path.suffix.lower()
            if not path.is_file() or suffix not in VIDEO_EXTENSIONS | IMAGE_EXTENSIONS:
                continue
            name = path.stem if path.parent == base else path.parent.name
            files.setdefault(name, []).append(path)
        for name, paths in files.items():
            if expected and name not in expected:
                raise ValueError(f"标定资料 {name} 不在本次机位中，请核对机位名")
            images = [p for p in paths if p.suffix.lower() in IMAGE_EXTENSIONS]
            # A video and its extracted PNGs represent the same material.
            for path in images or paths:
                stamps[path] = _stamp(path)
                if images:
                    item = Frame(kind, name, path)
                    add_size(name, item.image().shape[1::-1])
                    frames.append(item)
                else:
                    size, fps, count = _spec(path)
                    add_size(name, size)
                    step = max(1, min(round(fps), count // 14)) if kind == "intrinsics" else count
                    frames.extend(Frame(kind, name, path, i, count) for i in range(0, count, step))
    return frames, dict(sorted(sizes.items())), stamps


def target(settings, kind):
    rows, cols = getattr(settings, kind + "_inner_corners")
    return Target(
        getattr(settings, kind + "_board_type"),
        cols,
        rows,
        getattr(settings, kind + "_square_size_mm"),
        settings.intrinsic_resolution if kind == "intrinsics" else settings.extrinsic_resolution,
    )


def objects(settings, kind):
    if kind == "extrinsics" and settings.calibration_mode == "scene":
        if not settings.scene_points_text.strip():
            raise ValueError("请先在校准页填写实测场景点，单位为米")
        xyz = np.asarray(parse_scene_points(settings.scene_points_text), float)
        if not 6 <= len(xyz) <= 100 or not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != len(xyz):
            raise ValueError("请提供 6 至 100 个不重复的实测点")
        return xyz
    board = target(settings, kind)
    xy = np.mgrid[: board.cols, : board.rows].T.reshape(-1, 2) + 1
    return np.column_stack((xy[:, 0], -xy[:, 1], np.zeros(len(xy)))) * (board.mm / 1000)


def auto_points(image, settings, kind):
    if kind == "extrinsics" and settings.calibration_mode == "scene":
        raise ValueError("请在各机位依次标明实测点")
    board = target(settings, kind)
    if kind == "extrinsics" and board.kind == "chess" and (board.cols + board.rows) % 2 == 0:
        raise ValueError("这块棋盘旋转后方向不唯一，请按同一实体角点手工编号")
    found = detect(image, board)
    grid = objects(settings, kind)
    points = dict.fromkeys(range(len(grid)))
    for xyz, uv in zip(found.xyz, found.uv):
        i = int(np.argmin(np.linalg.norm(grid - xyz, axis=1)))
        if np.linalg.norm(grid[i] - xyz) > 1e-6 or points[i] is not None:
            raise ValueError("角点编号与板面不符，请核对行列或改用手工选点")
        points[i] = tuple(map(float, uv))
    return points


def check_cameras(cameras, sizes, *, intrinsics_only=False):
    if len(sizes) < 2 or set(cameras) != set(sizes):
        raise ValueError("至少需要两个机位。参数中的机位名称须与项目资料逐一相同")
    for name, c in cameras.items():
        if c.size != tuple(sizes[name]):
            raise ValueError(f"{name} 的参数和项目画幅不符，请核对方向与裁切")
        w, h = c.size
        k, r = c.matrix, c.extrinsic[:, :3]
        if (
            not np.isfinite(np.r_[k.ravel(), c.distortion.ravel(), c.extrinsic.ravel()]).all()
            or not 0 < k[0, 2] < w
            or not 0 < k[1, 2] < h
            or not np.allclose(k[[0, 1], [1, 0]], 0)
            or not 0.1 * max(w, h) < min(k[0, 0], k[1, 1]) <= max(k[0, 0], k[1, 1]) < 10 * max(w, h)
            or not np.allclose(r.T @ r, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(r), 1)
        ):
            raise ValueError(f"{name} 的镜头或旋转参数异常，请核对标定")
        if not intrinsics_only and any(
            np.linalg.norm(c.center - other.center) < 1e-6 for key, other in cameras.items() if key != name
        ):
            raise ValueError("两台相机中心重合，请核对外参")


def profiles(sizes):
    return {k: {"size": list(v), "mode": "project"} for k, v in sizes.items()}


def import_parameters(path, sizes, *, intrinsics_only=False, resize=False, geometry=None):
    if path.suffix.lower() not in {".toml", ".json"}:
        raise ValueError("请选择 Pose2Sim 相机参数或实时标定文件")
    raw, old, digest = read_parameters(path)
    from .capture_geometry import check_import
    check_import(old, geometry, only_lens=intrinsics_only, resize=resize)
    original = {k: c.size for k, c in raw.items()}
    if set(raw) != set(sizes):
        raise ValueError("机位名与项目不一致，请先核实相机与录像的对应关系")
    if old:
        if not intrinsics_only and not (old["scale"] and old["vertical"]):
            raise ValueError("这份实时标定缺少实测尺度或竖直依据，只能复用镜头内参")
        for k, size in original.items():
            profile = old["profiles"].get(k)
            if not isinstance(profile, dict) or profile.get("size") != list(size):
                raise ValueError(f"{k} 机位与原始画幅记录不一致")
    check_cameras(raw, original, intrinsics_only=intrinsics_only)
    cameras = match_parameters(raw, {}, profiles(sizes), resize=resize)
    provenance = {"file": path.name, "sha256": digest, "source_sizes": original, "resized": original != sizes}
    if old:
        provenance.update(source_version=old["version"], source_method=old["source"],
                          source_profiles=old["profiles"])
    if intrinsics_only:
        return cameras, provenance
    return candidate(
        cameras,
        profiles(sizes),
        "project-import",
        dict(provenance, axes="measured_xyz"),
        scale=True,
        vertical=True,
        floor=old.get("floor", False),
    )


def solve(settings, frames, sizes, lenses=None, lens_info=None):
    if len(sizes) < 2:
        raise ValueError("请先准备至少两路标定资料")
    cameras, placements, pixels = {}, {}, {}
    evidence = {"intrinsics": [], "extrinsics": []}
    quality = {"labels": evidence, "intrinsics": {}}
    projections = {}
    scene = settings.calibration_mode == "scene"
    vertical = settings.extrinsics_board_position == "vertical"
    world = objects(settings, "extrinsics")
    for name, size in sizes.items():
        accepted = [f for f in frames if f.name == name and f.approved and not f.omitted]
        if lenses:
            cameras[name] = lenses[name]
            quality["intrinsics"][name] = lens_info
        else:
            rows = [f for f in accepted if f.kind == "intrinsics"]
            if len(rows) < 10:
                raise ValueError(f"{name} 已采纳 {len(rows)} 幅内参画面，需要至少 10 幅，或导入已有内参")
            observations = []
            for f in rows:
                obs = f.observe(objects(settings, f.kind), size)
                observations.append(obs)
                evidence[f.kind].append(f.label(obs))
            try:
                cameras[name], quality["intrinsics"][name] = fit_intrinsics(size, observations)
            except ValueError as exc:
                raise ValueError(f"{name}　{exc}") from exc
        rows = [f for f in accepted if f.kind == "extrinsics"]
        if len(rows) != 1:
            raise ValueError(f"{name} 请只采纳一幅外参画面，各路必须拍到同一组固定参照点")
        f = rows[0]
        if len(f.points) != len(world):
            raise ValueError(f"{name} 请标明所有点，遮挡时选「不可见」")
        obs = f.observe(world, size)
        evidence[f.kind].append(f.label(obs))
        placements[name] = obs
        pixels[name] = [f.points[j] for j in range(len(world))]
    if scene:
        fitted, report = fit_scene(cameras, pixels, world * 1000, allow_hidden=True,
                                   lens_quality=quality["intrinsics"])
        quality["scene_coverage"] = report["scene_coverage"]
        quality["axes"] = "measured_xyz"
    else:
        fitted, report = fit_board(cameras, [placements])
        quality["axes"] = "board_X_right_Y_up_Z_out"
        if vertical:
            # Horizontal board coordinates (right, up, out) to (right, back, up).
            rot = np.asarray([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
            fitted = {k: _camera(c, c.extrinsic[:, :3] @ rot.T, c.extrinsic[:, 3]) for k, c in fitted.items()}
            world = world @ rot.T
            quality["axes"] = "board_X_right_Z_up"
            for row in evidence["extrinsics"]:
                row["object_points_3d"] = (
                    (np.reshape(row["object_points_3d"], (-1, 3)) @ rot.T).ravel().tolist()
                )
    check_cameras(fitted, sizes)
    for name, c in fitted.items():
        projections[name] = _project(c, world)
    quality["fit"] = report["fit"]
    proposal = candidate(
        fitted,
        profiles(sizes),
        "project-scene" if scene else "project-board",
        quality,
        scale=True,
        vertical=True,
        floor=False,
    )
    return proposal, projections
