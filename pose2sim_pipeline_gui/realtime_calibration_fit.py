"""Offline-capable local solvers for the live calibration dialog."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

if __name__ != "__main__":
    from .live_geometry import Camera


_CHESS_TIMEOUT_S = 3.0


@dataclass(frozen=True)
class Target:
    kind: str = "charuco"
    cols: int = 7
    rows: int = 4
    mm: float = 35.0
    bits: int = 4

    def __post_init__(self):
        if not (
            3 <= self.cols <= 40
            and 3 <= self.rows <= 40
            and 0 < self.mm <= 5000
            and 4 <= self.bits <= 7
            and self.kind in ("charuco", "chess", "aruco", "april")
        ):
            raise ValueError("请核对板型、内角点数、编码和实测边长")
        if self.kind == "charuco" and (self.cols + 1) * (self.rows + 1) > 500:
            raise ValueError("这套编码最多支持 250 个标记，请减少行列数")


@dataclass(frozen=True)
class Detection:
    xyz: np.ndarray
    uv: np.ndarray
    tag: int | None = None


def detect(image, target: Target):
    """Isolate SB's native search without changing OpenCV for the preview or recorder."""
    if target.kind != "chess":
        return _detect_board(image, target)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("棋盘格画面格式不完整，请等待下一帧")
    h, w = image.shape[:2]
    command = [
        sys.executable, "-IB", str(Path(__file__).resolve()), "--chess",
        str(h), str(w), str(target.rows), str(target.cols), str(target.mm),
    ]
    try:
        result = subprocess.run(
            command,
            input=image.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=_CHESS_TIMEOUT_S,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
            env=dict(os.environ, OPENCV_OPENCL_RUNTIME="disabled", OPENBLAS_NUM_THREADS="1"),
        )
        data = json.loads(result.stdout)
        if not isinstance(data, dict):
            raise ValueError
        if "error" not in data:
            xyz, uv = np.asarray(data["xyz"], float), np.asarray(data["uv"], float)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("棋盘格识别超时，已保留此前板位。请让板面完整、清晰后重试") from exc
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("棋盘格识别中断，已保留此前板位。请重试或改用其他标定方法") from exc
    if "error" in data:
        raise ValueError(data["error"])
    count = target.rows * target.cols
    if (xyz.shape != (count, 3) or uv.shape != (count, 2)
            or not np.isfinite(xyz).all() or not np.isfinite(uv).all()):
        raise ValueError("角点不完整，请让整块棋盘格入画后重试")
    return Detection(xyz, uv)


def _detect_board(image, target: Target):
    """Use the same board dimensions and dictionary as checkerboard.py."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    size = (target.cols, target.rows)
    if target.kind == "chess":
        found, corners = cv2.findChessboardCornersSB(gray, size)
        if not found:
            raise ValueError("未发现完整棋盘格，请检查内角点列数、行数与清晰度")
        if (target.rows + target.cols) % 2:
            # SB may start at either end of the grid. A board with opposite
            # row/column parity has only one black top-left square.
            uv = corners.reshape(-1, 2)
            x, y = 0.35 * (uv[1] - uv[0]), 0.35 * (uv[target.cols] - uv[0])

            def contrast(delta):
                return sum(
                    float(cv2.getRectSubPix(gray, (3, 3), tuple(p)).mean()) for p in (uv[0] - delta, uv[0] + delta)
                )

            diagonal = contrast(x + y) - contrast(x - y)
            if abs(diagonal) < 30:
                raise ValueError("棋盘明暗不清，请改善照明或用 ChArUco")
            if diagonal > 0:
                corners = np.ascontiguousarray(corners[::-1])
        xyz = np.zeros((len(corners), 3))
        xyz[:, :2] = np.mgrid[: target.cols, : target.rows].T.reshape(-1, 2)
        xyz[:, :2] += 1
        tag = None
    else:
        ar = cv2.aruco
        code = (
            ar.DICT_APRILTAG_36h11
            if target.kind == "april"
            else getattr(ar, f"DICT_{target.bits}X{target.bits}_250")
        )
        dictionary = ar.getPredefinedDictionary(code)
        if target.kind == "charuco":
            board = ar.CharucoBoard((target.cols + 1, target.rows + 1), 1.0, 0.75, dictionary)
            corners, ids, _, _ = ar.CharucoDetector(board).detectBoard(gray)
            if ids is None or len(ids) < 6 or board.checkCharucoCornersCollinear(ids):
                raise ValueError("可用角点不足，请核对编码、板型并让更多角点入画")
            xyz = board.getChessboardCorners()[ids.ravel()].astype(float)
            tag = None
        else:
            params = ar.DetectorParameters()
            params.cornerRefinementMethod = ar.CORNER_REFINE_SUBPIX
            found, ids, _ = ar.ArucoDetector(dictionary, params).detectMarkers(gray)
            if len(found) != 1:
                raise ValueError("请让每台相机只看到同一个完整标记")
            corners, tag = found[0], int(ids[0, 0])
            xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    uv = corners.reshape(-1, 2).astype(float)
    if cv2.contourArea(cv2.convexHull(uv.astype("f"))) < 0.002 * gray.size:
        raise ValueError("标记在画面中太小，请移近或使用更大的标定板")
    # Image rows run down the printed face. With board Y up, +Z points out.
    xyz *= [target.mm / 1000, -target.mm / 1000, target.mm / 1000]
    return Detection(xyz, uv, tag)


def _camera(base, rotation, translation):
    return Camera(
        base.size,
        base.matrix,
        base.distortion,
        np.column_stack((rotation, translation)),
        -rotation.T @ translation,
    )


def _project(camera, points):
    return cv2.projectPoints(
        points, camera.extrinsic[:, :3], camera.extrinsic[:, 3], camera.matrix, camera.distortion
    )[0].reshape(-1, 2)


def _errors(values):
    p50, p95 = np.percentile(values, (50, 95))
    return dict(count=len(values), median_px=float(p50), p95_px=float(p95))


def _lens_fit(size, samples):
    centers = np.array([s.uv.mean(axis=0) for s in samples])
    if min(np.ptp(centers, axis=0) / size) < 0.15:
        raise ValueError("板面覆盖不足，请移到画面四角并改变倾角")
    rms, k, d, rotations, translations = cv2.calibrateCamera(
        [s.xyz.astype("f") for s in samples],
        [s.uv.astype("f") for s in samples],
        tuple(size),
        None,
        None,
        flags=cv2.CALIB_FIX_K3,
    )
    normals = np.array([cv2.Rodrigues(r)[0][:, 2] for r in rotations])
    if np.linalg.norm(np.ptp(normals, axis=0)) < 0.25:
        raise ValueError("姿态变化不足，请沿两个方向倾斜标定板")
    if not (
        np.isfinite(rms) and rms >= 0
        and np.isfinite(k).all()
        and np.isfinite(d).all()
        and 0 < k[0, 2] < size[0]
        and 0 < k[1, 2] < size[1]
        and 0.1 * max(size) < min(k[0, 0], k[1, 1]) <= max(k[0, 0], k[1, 1]) < 10 * max(size)
    ):
        raise ValueError("镜头拟合不稳定，请检查清晰度、裁切和板面平整度后重拍")
    return rms, k, d, rotations, translations


def fit_intrinsics(size, samples, *, view_ids=None):
    from .realtime_calibration_checks import image_coverage, lens_crosscheck, lens_geometry, validate_samples

    if len(samples) < 10 or any(len(s.uv) < 6 for s in samples):
        raise ValueError("每台相机至少需要 10 幅不同位置和角度的棋盘格或 ChArUco 画面")
    view_ids = list(range(1, len(samples) + 1)) if view_ids is None else list(view_ids)
    validate_samples(samples, view_ids)
    try:
        rms, k, d, rotations, translations = _lens_fit(size, samples)
        quality = lens_geometry(k, d, samples, rotations, translations, view_ids)
    except (cv2.error, np.linalg.LinAlgError) as exc:
        raise ValueError("无法稳定拟合镜头，请检查板面、角点和画面覆盖") from exc
    worst = max(quality["per_view"], key=lambda row: row["rms_px"])
    if rms > 2.5:
        raise ValueError(f"内参均方根误差 {rms:.2f} 像素，请先核查板位 {worst['view']} 的角点和清晰度")
    quality.update(views=len(samples), rms_px=float(rms), image_coverage=image_coverage(size, samples),
                   crosscheck=lens_crosscheck(size, samples, view_ids, _lens_fit))
    camera = Camera(tuple(size), k, d.ravel(), np.eye(3, 4), np.zeros(3))
    return camera, quality


class _AmbiguousPose(ValueError):
    """Both planar branches are plausible. Never choose from the same view alone."""


def _planar_pose(camera, points):
    # Fit in the native top-left convention. In the face-up world convention
    # a front-facing board is at pi, where IPPE can lose the correct branch.
    flip = np.diag([1.0, -1.0, -1.0])
    objects = points.xyz @ flip
    n, rv, tv, _ = cv2.solvePnPGeneric(
        objects, points.uv, camera.matrix, camera.distortion, flags=cv2.SOLVEPNP_IPPE
    )
    choices = []
    for i in range(n):
        cam = _camera(camera, cv2.Rodrigues(rv[i])[0] @ flip, tv[i].ravel())
        z = points.xyz @ cam.extrinsic[2, :3] + cam.extrinsic[2, 3]
        if min(z) <= 0 or cam.center[2] <= 0:
            continue
        error = np.linalg.norm(_project(cam, points.xyz) - points.uv, axis=1)
        choices.append((float(np.mean(error)), i, cam))
    if not choices:
        raise ValueError("板面朝向不确定，请让印刷面朝向相机并稍微倾斜")
    choices.sort()
    err, i, best = choices[0]
    if len(choices) > 1 and choices[1][0] <= err + max(0.15, 0.15 * err):
        if np.linalg.norm(best.center - choices[1][2].center) > 0.05 * np.linalg.norm(best.center):
            raise _AmbiguousPose("平面存在两个接近的解，请加大倾角或使用实测场景点")
    r, t = cv2.solvePnPRefineLM(objects, points.uv, camera.matrix, camera.distortion, rv[i], tv[i])
    return _camera(camera, cv2.Rodrigues(r)[0] @ flip, t.ravel())


def _pose(camera):
    return np.r_[cv2.Rodrigues(camera.extrinsic[:, :3])[0].ravel(), camera.extrinsic[:, 3]]


def _unpack(pose):
    return cv2.Rodrigues(pose[:3])[0], pose[3:]


def fit_board(intrinsics, captures, *, origin=0):
    """Anchor the selected static placement. Others refine camera poses."""
    if len(intrinsics) < 2 or not captures:
        raise ValueError("请至少用两台已知内参的相机采集一次共同板位")
    names = list(intrinsics)
    initial, ambiguous = [], []
    for index, samples in enumerate(captures, 1):
        if samples.keys() != intrinsics.keys() or len({s.tag for s in samples.values()}) != 1:
            raise ValueError("各路须同时观察同一块静止标定板或编号相同的标记")
        placement = {}
        for name in names:
            try:
                placement[name] = _planar_pose(intrinsics[name], samples[name])
            except _AmbiguousPose:
                if index - 1 not in ambiguous:
                    ambiguous.append(index - 1)
            except ValueError as exc:
                raise ValueError(f"板位 {index} · {name}　{exc}") from exc
        initial.append(placement)
    if not 0 <= origin < len(captures):
        raise ValueError("请选择原点板位")
    if ambiguous:
        ids = [i for i in range(len(captures)) if i not in ambiguous]
        anchors = [captures[i] for i in ids]
        # The same distinct-view test used for sampling also applies to manually
        # triggered anchors. Repeating the same image adds no geometric evidence.
        if not any(
            np.percentile(np.linalg.norm(_project(initial[j][name], obs.xyz) - obs.uv, axis=1), 90)
            >= 0.015 * max(intrinsics[name].size)
            for i, j in combinations(ids, 2) for name, obs in captures[i].items()
        ):
            raise ValueError(f"板位 {ambiguous[0] + 1}　平面存在两个接近的解，请补采不同倾角的共同板位")
        # The provisional rig is estimated without any data from ambiguous views.
        reference, _ = fit_board(intrinsics, anchors)
        for i in ambiguous:
            initial[i] = _recover_placement(reference, captures[i], i + 1)
    initial.insert(0, initial.pop(origin))
    captures = list(captures)
    captures.insert(0, captures.pop(origin))
    numbers = list(range(1, len(captures) + 1))
    numbers.insert(0, numbers.pop(origin))
    anchor = initial[0][names[0]].extrinsic
    seed = [_pose(c) for c in initial[0].values()]
    for placement in initial[1:]:
        e = placement[names[0]].extrinsic
        r = anchor[:, :3].T @ e[:, :3]
        t = anchor[:, :3].T @ (e[:, 3] - anchor[:, 3])
        seed.append(np.r_[cv2.Rodrigues(r)[0].ravel(), t])

    def residual(params, final=False):
        poses = params.reshape(-1, 6)
        cameras = {name: _camera(intrinsics[name], *_unpack(p)) for name, p in zip(names, poses)}
        errors = {name: [] for name in names}
        per_view = {}
        for j, capture in enumerate(captures):
            r, t = _unpack(poses[len(names) + j - 1]) if j else (np.eye(3), np.zeros(3))
            for name, obs in capture.items():
                xyz = obs.xyz @ r.T + t
                cam = cameras[name]
                delta = _project(cam, xyz) - obs.uv
                if final:
                    if (np.any(xyz @ cam.extrinsic[2, :3] + cam.extrinsic[2, 3] <= 0)
                            or (cam.center - t) @ r[:, 2] <= 0):
                        raise ValueError(f"板位 {numbers[j]} · {name}　板面朝向或深度异常，请核对角点次序")
                    detail = _errors(np.linalg.norm(delta, axis=1))
                    per_view.setdefault(str(numbers[j]), {})[name] = detail
                    if not detail["p95_px"] <= 4:
                        raise ValueError(f"板位 {numbers[j]} · {name}　重投影误差过大，请核对或补采")
                errors[name].append(delta)
        joined = {k: np.concatenate(v) for k, v in errors.items()}
        if final:
            return cameras, {k: _errors(np.linalg.norm(v, axis=1)) for k, v in joined.items()}, per_view
        return np.concatenate(list(joined.values())).ravel()

    params = np.concatenate(seed)
    if len(captures) > 1:
        from scipy.optimize import least_squares

        result = least_squares(residual, params, loss="soft_l1", f_scale=1.0, max_nfev=50)
        if not result.success:
            raise ValueError("多板位联合求解未收敛，请核对板面和拍摄顺序")
        params = result.x
    cameras, errors, per_view = residual(params, True)
    for name, values in errors.items():
        if values["p95_px"] > 4 or not np.isfinite(values["p95_px"]):
            raise ValueError(f"{name}　拟合误差过大，请检查机位、板面、内参和镜头锁定")
    baseline_angles = []
    for a, b in combinations(cameras.values(), 2):
        x, y = a.center, b.center
        baseline_angles.append(np.linalg.norm(np.cross(x, y)) / (np.linalg.norm(x) * np.linalg.norm(y)))
    if not max(baseline_angles) >= np.sin(np.deg2rad(2)):
        raise ValueError("观察方向过于接近，请增大机位间距")
    return cameras, {"placements": len(captures), "fit": errors, "placement_fit": per_view,
                     "resolved_placements": [i + 1 for i in ambiguous]}


def fit_scene(intrinsics, pixels, xyz_mm, *, allow_hidden=False, lens_quality=None):
    """Fixed measured scene coordinates, including non-coplanar points."""
    xyz = np.asarray(xyz_mm, float) / 1000
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not 6 <= len(xyz) <= 100
        or not np.isfinite(xyz).all()
        or len(np.unique(xyz, axis=0)) != len(xyz)
        or np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2
    ):
        raise ValueError("请输入 6 至 100 个分散的实测点，避免共线")
    if len(intrinsics) < 2 or pixels.keys() != intrinsics.keys():
        raise ValueError("请至少核对两台相机的全部场景点")
    from .realtime_calibration_checks import scene_coverage, coverage_hint
    cameras, errors, coverage, issues = {}, {}, {}, []
    for name, c in intrinsics.items():
        try:
            camera, detail, depths = _fit_scene_view(name, c, pixels[name], xyz, allow_hidden)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
            message = str(exc) if isinstance(exc, ValueError) else "求解失败，请检查选点与场景坐标"
            issues.append(message if message.startswith(name + "　") else f"{name}　{message}")
            continue
        item = scene_coverage(c.size, (lens_quality or {}).get(name), pixels[name])
        if item:
            coverage[name] = item
        if np.any(depths <= 0):
            issues.append(f"{name}　场景点落在相机后方，请核对坐标轴和点号。")
        elif not detail["p95_px"] <= 8:
            issues.append(f"{name}　重投影误差 P95 为 {detail['p95_px']:.2f} 像素，"
                          f"第 {detail['worst_point']} 点偏差最大。{coverage_hint(item)}")
        cameras[name], errors[name] = camera, detail
    if issues:
        raise ValueError("外参未通过，请核对场景尺寸、点号和镜头设置。\n" + "\n".join(issues))
    return cameras, dict(scene_mm=np.asarray(xyz_mm).tolist(), image_points=pixels, fit=errors,
                         scene_coverage=coverage)


def _fit_scene_view(name, c, xy, all_points, allow_hidden):
    xyz = all_points
    if allow_hidden:
        if len(xy) != len(all_points):
            raise ValueError(f"{name}　请逐个选点，遮挡时标为不可见")
        ids = [i for i, point in enumerate(xy) if point is not None]
        xy, xyz = [xy[i] for i in ids], all_points[ids]
        if len(ids) < 6 or np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2:
            raise ValueError(f"{name}　至少需要 6 个不共线的可见点")
    uv = np.asarray(xy, float)
    if uv.shape != (len(xyz), 2) or not np.isfinite(uv).all():
        raise ValueError(f"{name}　请按顺序选取全部 {len(xyz)} 个位置")
    if (np.any(uv < -0.5) or np.any(uv >= np.asarray(c.size) - 0.5)
            or len(np.unique(uv, axis=0)) != len(uv)):
        raise ValueError(f"{name}　选点超出画面或重复，请核对点号")
    if cv2.contourArea(cv2.convexHull(uv.astype("f"))) < 0.002 * np.prod(c.size):
        raise ValueError(f"{name}　选点范围太小，请使用更分散的参照点")
    # IPPE for planar scenes permits detection of near-tied mirror poses.
    if np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) == 2:
        _, _, basis = np.linalg.svd(xyz - xyz.mean(axis=0), full_matrices=False)
        if np.linalg.det(basis) < 0:
            basis[2] *= -1
        local = (xyz - xyz.mean(axis=0)) @ basis.T
        if cv2.contourArea(cv2.convexHull(local[:, :2].astype("f"))) <= 1e-8:
            raise ValueError("实测场景点无法确定平面")
        # Choose the side of the plane facing the camera from the sign
        # of the image-to-plane homography at its centroid.
        h, _ = cv2.findHomography(local[:, :2], uv)
        if h is None:
            raise ValueError(f"{name}　无法确定平面，请重新检查选点顺序")
        if np.linalg.det(h) > 0:
            basis[1:] *= -1
            local[:, 1:] *= -1
        pose = _planar_pose(c, Detection(local, uv))
        r = pose.extrinsic[:, :3] @ basis
        t = pose.extrinsic[:, 3] - r @ xyz.mean(axis=0)
    else:
        ok, rv, tv = cv2.solvePnP(xyz, uv, c.matrix, c.distortion, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            raise ValueError(f"{name}　求解失败，请核对三维坐标")
        rv, tv = cv2.solvePnPRefineLM(xyz, uv, c.matrix, c.distortion, rv, tv)
        r, t = cv2.Rodrigues(rv)[0], tv.ravel()
    camera = _camera(c, r, t)
    distances = np.linalg.norm(_project(camera, xyz) - uv, axis=1)
    detail = _errors(distances)
    worst = int(np.argmax(distances))
    detail["worst_point"] = (ids[worst] if allow_hidden else worst) + 1
    return camera, detail, xyz @ r[2] + t[2]


def reference_layout(lengths, *, frame):
    """L arms have three X and two Y equal intervals. A frame uses eight corners."""
    values = np.asarray(lengths, float)
    if values.shape != ((3,) if frame else (2,)) or not (np.isfinite(values) & (values > 0)).all():
        raise ValueError("请填写各轴实测长度，单位为米")
    x, y = values[:2]
    if frame:
        return [(u, v, z) for z in (0, values[2]) for u, v in ((0, 0), (x, 0), (x, y), (0, y))]
    return [(0, 0, 0), (x / 3, 0, 0), (2 * x / 3, 0, 0), (x, 0, 0), (0, y / 2, 0), (0, y, 0)]


def _board_from_scene(cameras, group):
    """Resolve a planar ambiguity using same-ID corners and the independent scene seed."""
    from .live_geometry import triangulate

    views = {k: {tuple(xyz): uv for xyz, uv in zip(row.xyz, row.uv)} for k, row in group.items()}
    points, _ = triangulate(cameras, views, 8.)
    if len(points) < 4:
        return None
    local = np.asarray(list(points))
    # Live reconstruction returns YZX. Work in the same XYZ as fit_scene.
    world = np.asarray(list(points.values()))[:, [2, 0, 1]]
    a, b = local.mean(axis=0), world.mean(axis=0)
    u, s, vt = np.linalg.svd((local - a).T @ (world - b))
    if s[1] <= max(1e-12, s[0] * 1e-6):
        return None
    # Rigid alignment with no rescaling. The entered length must still fit.
    rotation = vt.T @ np.diag([1., 1., np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rotation, b - rotation @ a


def _recover_placement(reference, group, number):
    """Pose of one rigid board against a rig from other unambiguous placements."""
    from scipy.optimize import least_squares

    seed = _board_from_scene(reference, group)
    if seed is None:
        raise ValueError(f"板位 {number}　共同角点不足或无法交会，请增大板面倾角后补采")

    def residual(pose):
        r, t = _unpack(pose)
        return np.concatenate([_project(reference[k], v.xyz @ r.T + t) - v.uv for k, v in group.items()]).ravel()

    result = least_squares(residual, np.r_[cv2.Rodrigues(seed[0])[0].ravel(), seed[1]],
                           loss="soft_l1", f_scale=1., max_nfev=50)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f"板位 {number}　各路无法确定一致朝向，请补采")
    r, t = _unpack(result.x)
    placement = {}
    for k, cam in reference.items():
        rotation = cam.extrinsic[:, :3]
        fitted = _camera(cam, rotation @ r, rotation @ t + cam.extrinsic[:, 3])
        obs = group[k]
        delta = _project(fitted, obs.xyz) - obs.uv
        if (fitted.center[2] <= 0 or np.any(obs.xyz @ fitted.extrinsic[2, :3] + fitted.extrinsic[2, 3] <= 0)
                or not np.percentile(np.linalg.norm(delta, axis=1), 95) <= 4):
            raise ValueError(f"板位 {number} · {k}　与其他共同板位不一致，请检查相机是否移动或重新采集")
        placement[k] = fitted
    return placement


def fit_board_scene(scene, captures):
    """Refine a checked scene solution against measured rigid boards, with K fixed.

    The measured points fix the world axes and scale. Each board's transform is
    free, including the first. Compare errors on the two groups separately.
    """
    from scipy.optimize import least_squares
    from scipy.sparse import lil_matrix

    cameras, report = scene
    if len(cameras) < 2 or not captures:
        raise ValueError("请先采集各机位共同看见的静止板位")
    world = np.asarray(report["scene_mm"], float) / 1000
    points = {}
    for name, xy in report["image_points"].items():
        ids = [i for i, point in enumerate(xy) if point is not None]
        points[name] = world[ids], np.asarray([xy[i] for i in ids], float)

    seed = [_pose(c) for c in cameras.values()]
    for i, group in enumerate(captures, 1):
        if group.keys() != cameras.keys() or len({d.tag for d in group.values()}) != 1:
            raise ValueError(f"板位 {i}　请核对各路是否为同一块板")
        # A planar ambiguity in one camera need not invalidate the other cameras.
        # Rank valid initializations by all views before nonlinear refinement.
        seeds = []
        for k, cam in cameras.items():
            try:
                e = _planar_pose(cam, group[k]).extrinsic
            except ValueError:
                continue
            r = cam.extrinsic[:, :3].T @ e[:, :3]
            t = cam.extrinsic[:, :3].T @ (e[:, 3] - cam.extrinsic[:, 3])
            seeds.append((r, t))
        rigid = _board_from_scene(cameras, group)
        if rigid is not None:
            seeds.append(rigid)
        guesses = []
        for r, t in seeds:
            if any((camera.center - t) @ r[:, 2] <= 0 for camera in cameras.values()):
                continue
            errors = [
                np.linalg.norm(_project(cameras[key], obs.xyz @ r.T + t) - obs.uv, axis=1)
                for key, obs in group.items()
            ]
            guesses.append((np.median(np.concatenate(errors)), np.r_[cv2.Rodrigues(r)[0].ravel(), t]))
        if not guesses:
            raise ValueError(f"板位 {i} 姿态不明确，请换倾角补采或剔除")
        seed.append(min(guesses, key=lambda item: item[0])[1])

    def robust(delta, count):
        # Isotropic soft L1 with a 2-pixel transition. Normalising after robust
        # weighting keeps the transition in pixels even for many board corners.
        squared = np.sum(delta * delta, axis=1, keepdims=True)
        return delta * np.sqrt(2 / ((1 + np.sqrt(1 + squared / 4)) * count))

    n = len(cameras)
    counts = {k: sum(len(group[k].uv) for group in captures) for k in cameras}
    rows = 2 * sum(len(points[k][1]) + counts[k] for k in cameras)
    pattern = lil_matrix((rows, len(seed) * 6), dtype=int)
    start = 0
    for i, key in enumerate(cameras):
        for j, uv in enumerate([points[key][1], *(group[key].uv for group in captures)]):
            end = start + 2 * len(uv)
            pattern[start:end, i * 6 : i * 6 + 6] = 1
            if j:
                col = 6 * (j + n - 1)
                pattern[start:end, col : col + 6] = 1
            start = end

    def residual(params, final=False):
        poses = params.reshape(-1, 6)
        boards = [_unpack(p) for p in poses[n:]]
        fitted, scene_fit, board_fit = {}, {}, {}
        values = []
        for i, (k, camera) in enumerate(cameras.items()):
            cam = fitted[k] = _camera(camera, *_unpack(poses[i]))
            xyz, uv = points[k]
            delta = _project(cam, xyz) - uv
            values.append(robust(delta, len(xyz)))
            if final:
                score = scene_fit[k] = _errors(np.linalg.norm(delta, axis=1))
                if (not score["p95_px"] <= 8 or np.any(xyz @ cam.extrinsic[2, :3] + cam.extrinsic[2, 3] <= 0)):
                    raise ValueError(f"{k}　联合结果与实测场景不符，请检查坐标和尺寸")
            distances = []
            for j, (r, t) in enumerate(boards):
                view = captures[j][k]
                world_points = view.xyz @ r.T + t
                diff = _project(cam, world_points) - view.uv
                values.append(robust(diff, counts[k]))
                if final:
                    distances.append(np.linalg.norm(diff, axis=1))
                    if (not np.percentile(distances[-1], 95) <= 4
                            or np.any(world_points @ cam.extrinsic[2, :3] + cam.extrinsic[2, 3] <= 0)
                            or (cam.center - t) @ r[:, 2] <= 0):
                        raise ValueError(f"板位 {j + 1} · {k}　请检查板面尺寸、朝向或剔除后补采")
            if final:
                board_fit[k] = _errors(np.concatenate(distances))
        if final:
            return fitted, dict(report, fit=scene_fit, board_fit=board_fit,
                                scene_only_fit=report["fit"], placements=len(boards),
                                board_poses=poses[n:].tolist(), loss="group_mean_radial_soft_l1_2px")
        return np.concatenate(values).ravel()

    result = least_squares(residual, np.concatenate(seed), jac_sparsity=pattern.tocsr(),
                           x_scale="jac", max_nfev=80)
    if not result.success or not np.all(np.isfinite(result.x)):
        raise ValueError("场景与板面联合计算未收敛，请复核尺寸和点位")
    fitted, quality = residual(result.x, True)
    directions = [c.center - world.mean(axis=0) for c in fitted.values()]
    if not any(np.linalg.norm(np.cross(a, b)) > np.sin(np.deg2rad(2)) * np.linalg.norm(a) * np.linalg.norm(b)
               for a, b in combinations(directions, 2)):
        raise ValueError("观察方向过于接近，请增大机位间距")
    return fitted, quality


def _normalize(camera, uv):
    return cv2.undistortPoints(np.asarray(uv, float).reshape(-1, 1, 2), camera.matrix, camera.distortion).reshape(
        -1, 2
    )


def motion_sample(snapshot, observed, previous=None, max_skew_s=0.020):
    """Take one synchronized, new, single-person observation per view."""
    from .realtime_calibration_core import profiles

    if profiles(snapshot) != observed:
        raise ValueError("设备、连接或画面设置改变，请重采")
    values, margins = {}, {}
    for key in observed:
        v = snapshot[key]
        if not v.get("trusted_time") or not np.isfinite(v.get("time_s", np.nan)):
            raise ValueError(f"{key}　请先完成校时")
        t = float(v["time_s"])
        margin = float(v.get("uncertainty_s", 0.0))
        if not (0.0 <= margin <= max_skew_s):
            raise ValueError(f"{key}　校时不确定度过大，请重新校时")
        margins[key] = margin
        if previous and t <= previous[key][0]:
            return None
        points = v.get("points2d") or {}
        if len(points) < 6:
            raise ValueError(f"{key}　请开启二维骨架并让同一人全身入画")
        values[key] = (t, dict(points))
    if any(
        abs(values[a][0] - values[b][0]) + margins[a] + margins[b] > max_skew_s for a, b in combinations(values, 2)
    ):
        return None
    return values


def _pairs(samples, a, b):
    return [(i, k) for i, sample in enumerate(samples) for k in sorted(sample[a][1].keys() & sample[b][1].keys())]


def _pixels(samples, keys, name):
    return np.array([samples[i][name][1][k] for i, k in keys], float)


def _triangulated(ca, cb, x, y):
    p = cv2.triangulatePoints(ca.extrinsic, cb.extrinsic, x.T, y.T).T
    xyz = p[:, :3] / np.where(np.abs(p[:, 3:]) > 1e-9, p[:, 3:], np.nan)
    u, v = xyz - ca.center, xyz - cb.center
    good = (u @ ca.extrinsic[2, :3] > 0) & (v @ cb.extrinsic[2, :3] > 0)
    good &= np.linalg.norm(np.cross(u, v), axis=1) > (
        np.sin(np.deg2rad(2)) * np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    )
    return xyz, good


def held_out(cameras, samples):
    """Use triangulation only to assess multiview agreement, never absolute error."""
    scores = {}
    for a, b in combinations(cameras, 2):
        pair = _pairs(samples, a, b)
        if not pair:
            continue
        ca, cb = cameras[a], cameras[b]
        p, q = _pixels(samples, pair, a), _pixels(samples, pair, b)
        xyz, valid = _triangulated(ca, cb, _normalize(ca, p), _normalize(cb, q))
        if not valid.any():
            continue
        errors = np.vstack((_project(ca, xyz[valid]) - p[valid], _project(cb, xyz[valid]) - q[valid]))
        scores[f"{a} / {b}"] = dict(
            **_errors(np.linalg.norm(errors, axis=1)), positive_fraction=float(np.mean(valid))
        )
    return scores


def fit_motion(intrinsics, samples, baseline_m=None):
    """Recover camera geometry from a moving subject. No floor or gravity prior."""
    if len(intrinsics) < 2 or len(samples) < 24:
        raise ValueError("请采集至少 24 组同一人的同步骨架")
    if baseline_m is not None and not 0 < baseline_m < 1000:
        raise ValueError("请核对前两台镜头中心间实测距离（米）")
    names = list(intrinsics)
    a, b = names[:2]
    ca, cb = intrinsics[a], intrinsics[b]
    split = len(samples) * 3 // 4
    training = samples[:split]
    keys = _pairs(training, a, b)
    if len(keys) < 100:
        raise ValueError("前两路共同关键点太少，请调整取景")
    x = _normalize(ca, _pixels(training, keys, a))
    y = _normalize(cb, _pixels(training, keys, b))
    focal = np.mean([c.matrix[0, 0] for c in (ca, cb)])
    tolerance = max(2 / focal, 0.003)
    _, planar = cv2.findHomography(x, y, cv2.RANSAC, 2 * tolerance)
    if planar is None or planar.mean() > 0.90:
        raise ValueError("动作深度变化不足，请向前、向侧面走动并伸展四肢")
    essential, mask = cv2.findEssentialMat(x, y, np.eye(3), method=cv2.RANSAC, prob=0.999, threshold=tolerance)
    if essential is None:
        raise ValueError("人体匹配不稳定，请核对校时和镜头内参")
    count, rotation, direction, mask = cv2.recoverPose(essential, x, y, np.eye(3), mask=mask)
    if count < max(60, 0.5 * len(keys)):
        raise ValueError("有效交会点太少，请增加视角差并检查骨架跟踪")
    # RANSAC supplies the initial pose, not the final selection. Reusing only
    # the consensus would bias refinement toward its initial epipolar lines.
    from scipy.optimize import least_squares

    good = mask.ravel() > 0
    u = np.column_stack((x, np.ones(len(x))))
    v = np.column_stack((y, np.ones(len(y))))

    def cost(p):
        r, t = _unpack(p)
        t = t / max(1e-12, np.linalg.norm(t))
        e = np.cross(t, r.T).T
        f, g = u @ e.T, v @ e
        denominator = np.sqrt(np.sum(f[:, :2] ** 2 + g[:, :2] ** 2, axis=1))
        return focal * np.sum(f * v, axis=1) / np.maximum(1e-12, denominator)

    start = np.r_[cv2.Rodrigues(rotation)[0].ravel(), direction.ravel()]
    fit = least_squares(cost, start, loss="soft_l1", f_scale=3.0, max_nfev=80)
    if not fit.success:
        raise ValueError("求解未收敛，请换一段动作重新采集")
    rotation, t = _unpack(fit.x)
    t = t * (baseline_m or 1.0) / np.linalg.norm(t)
    cams = {a: _camera(ca, np.eye(3), np.zeros(3)), b: _camera(cb, rotation, t)}
    xyz, valid = _triangulated(cams[a], cams[b], x, y)
    if np.mean(valid & good) < 0.45:
        raise ValueError("交会角或深度不足，请扩大机位间距并重采")
    for name in names[2:]:
        c = intrinsics[name]
        use = [j for j, (i, key) in enumerate(keys) if good[j] and valid[j] and key in training[i][name][1]]
        if len(use) < 50:
            raise ValueError(f"{name}　共同点太少，请回到共同视野")
        uv = _pixels(training, [keys[j] for j in use], name)
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            xyz[use], uv, c.matrix, c.distortion, reprojectionError=max(5.0, 0.01 * max(c.size))
        )
        if not ok or len(inliers) < 0.5 * len(use):
            raise ValueError(f"{name}　位姿不稳定，请核对镜头和时间")
        cams[name] = _camera(c, cv2.Rodrigues(rvec)[0], tvec.ravel())
    checks = held_out(cams, samples[split:])
    for first, name in combinations(cams, 2):
        score = checks.get(f"{first} / {name}")
        if (
            not score
            or score["count"] < 40
            or score["positive_fraction"] < 0.8
            or not score["median_px"] <= max(4, 0.005 * max(cams[name].size))
        ):
            raise ValueError(f"{first} / {name}　留出动作未通过，请核对同步、人物和镜头内参")
    # Align displayed right/up with camera one, without implying gravity.
    # Pose2Sim XYZ -> OpenCV [Y,-Z,-X] -> viewer YZX.
    world_to_first = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]])
    cams = {k: _camera(c, c.extrinsic[:, :3] @ world_to_first, c.extrinsic[:, 3]) for k, c in cams.items()}
    return cams, dict(
        fitted_groups=split,
        held_out_groups=len(samples) - split,
        inliers=count,
        pairs=len(keys),
        held_out=checks,
        baseline_m=baseline_m,
        baseline_cameras=[a, b],
        origin=a,
        axes="first_camera_back_right_up",
    )


if __name__ == "__main__":
    # Read just one original BGR frame from the private pipe. No image files,
    # video sources, Qt application or device handles are opened here.
    if len(sys.argv) != 7 or sys.argv[1] != "--chess":
        raise SystemExit(2)
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(1)
    h, w, rows, cols = map(int, sys.argv[2:6])
    pixels = np.frombuffer(sys.stdin.buffer.read(), np.uint8).reshape(h, w, 3)
    try:
        detection = _detect_board(pixels, Target("chess", cols, rows, float(sys.argv[6])))
    except ValueError as exc:
        print(json.dumps({"error": str(exc)}))
    else:
        print(json.dumps({"xyz": detection.xyz.tolist(), "uv": detection.uv.tolist()}, allow_nan=False))
