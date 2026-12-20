"""Validate Kineo camera exports and check them on frames withheld from fitting."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


def _array(value, shape: tuple[int, ...], field: str) -> np.ndarray:
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{field} 的尺寸或数值不正确。")
    return a


def camera_intrinsics(matrix, distortions, size: list[int]) -> tuple[list, list]:
    k = _array(matrix, (3, 3), "内参矩阵")
    d = np.asarray(distortions, dtype=float)
    if d.shape == (4,):
        d = np.append(d, 0.0)
    _array(d, (5,), "畸变系数")
    w, h = size
    if (
        min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or abs(k[0, 1]) > 1e-6
        or abs(k[1, 0]) > 1e-6
        or not 0 <= k[0, 2] < w
        or not 0 <= k[1, 2] < h
    ):
        raise ValueError("焦距、像素轴或主点位置异常。")
    return k.tolist(), d.tolist()


def _export(path: Path, expected: set[str]) -> dict:
    rows = json.loads(path.read_text(encoding="utf-8"))["annotations"]
    by_name = {row["view_id"]: row for row in rows}
    if len(by_name) != len(rows) or set(by_name) != expected or any(r["frame_idx"] != 0 for r in rows):
        raise ValueError("相机标识重复、缺失，或输出并非固定机位。")
    return by_name


def convert_exports(folder: Path, cameras: list[dict], baseline_m: float) -> dict:
    names = {c["name"] for c in cameras}
    if len(names) != len(cameras) or len(names) < 2:
        raise ValueError("需要至少两个不同的机位。")
    intr = _export(folder / "cameras_intrinsics.json", names)
    extr = _export(folder / "cameras_extrinsics.json", names)
    result = {}
    centers = []
    for cam in cameras:
        name = cam["name"]
        i, e = intr[name], extr[name]
        if i["distortion_model"] != "brown_conrady" or list(reversed(i["resolution_hw"])) != cam["size"]:
            raise ValueError(f"{name} 镜头模型或分辨率与测试视频不符。")
        k, d = camera_intrinsics(i["K"], i["distortion_coefficients"], cam["size"])
        r = _array(e["R"], (3, 3), "旋转矩阵")
        t = _array(e["t"], (3,), "平移向量")
        if not np.allclose(r.T @ r, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(r), 1, atol=1e-4):
            raise ValueError(f"{name} 旋转矩阵无效。")
        # Both sides use world -> camera. Camera center C = -R^T t.
        center = -r.T @ t
        if any(np.linalg.norm(c - center) < 1e-5 for c in centers):
            raise ValueError("机位重合，无法用于三维定位。")
        centers.append(center)
        result[name] = dict(
            name=name,
            size=cam["size"],
            matrix=k,
            distortions=d,
            rotation=cv2.Rodrigues(r)[0].ravel().tolist(),
            translation=t.tolist(),
            fisheye=False,
        )
    distance = np.linalg.norm(centers[0] - centers[1])
    if baseline_m <= 0 or not np.isclose(distance, baseline_m, rtol=1e-4, atol=1e-6):
        raise ValueError("导出结果与指定相机间距不一致。")
    return result


def _reprojection(cameras: dict, held_out: np.ndarray):
    """Triangulate identical ordered 2D tracks and preserve observation identities."""
    if held_out.ndim != 4 or held_out.shape[1:] != (len(cameras), 17, 3):
        raise ValueError("验证数据与机位数量不符。")
    measurements = held_out.transpose(1, 0, 2, 3).reshape(len(cameras), -1, 3).astype(float)
    valid = measurements[:, :, 2] > 0.5
    valid[:, valid.sum(axis=0) < 2] = False
    matrices = []
    rays = []
    for row, cam in zip(measurements, cameras.values()):
        k, d = np.array(cam["matrix"]), np.array(cam["distortions"])
        r = cv2.Rodrigues(np.array(cam["rotation"]))[0]
        rt = np.column_stack((r, cam["translation"]))
        matrices.append(rt)
        xy = cv2.undistortPoints(row[:, :2].copy(), k, d).reshape(-1, 2)
        rays.append(xy[:, :, None] * rt[2] - rt[:2])
    system = np.where(valid[:, :, None, None], np.array(rays), 0.0)
    system = system.transpose(1, 0, 2, 3).reshape(-1, 2 * len(cameras), 4)
    homogeneous = np.linalg.svd(system, full_matrices=False)[2][:, -1]
    finite = np.abs(homogeneous[:, 3]) > 1e-9
    xyz = np.zeros_like(homogeneous[:, :3])
    xyz[finite] = homogeneous[finite, :3] / homogeneous[finite, 3:4]
    report = {}
    for (name, cam), rt, row, mask in zip(cameras.items(), matrices, measurements, valid):
        front = mask & finite & (xyz @ rt[2, :3] + rt[2, 3] > 0)
        if front.sum() < 20 or front.sum() < 0.8 * mask.sum():
            raise ValueError(f"{name} 留出样本不足或过多重建点位于镜头后方。请核对同步、遮挡和焦距。")
        projected = cv2.projectPoints(
            xyz[front],
            np.array(cam["rotation"]),
            np.array(cam["translation"]),
            np.array(cam["matrix"]),
            np.array(cam["distortions"]),
        )[0].reshape(-1, 2)
        errors = np.linalg.norm(projected - row[front, :2], axis=1)
        if not np.isfinite(errors).all():
            raise ValueError(f"{name} 投影出现无效值。")
        center = -rt[:, :3].T @ rt[:, 3]
        residuals = np.full(len(front), np.nan)
        residuals[front] = errors
        report[name] = (residuals, int(mask.sum()), float(center[2]))
    return report


def _stats(errors):
    median, p95 = np.percentile(errors, [50, 95])
    return dict(median_px=float(median), p95_px=float(p95))


def evaluate(cameras: dict, held_out: np.ndarray) -> dict:
    """Check the complete candidate independently of any selected reference."""
    report = {}
    for name, (errors, total, height) in _reprojection(cameras, held_out).items():
        valid = errors[np.isfinite(errors)]
        stats = _stats(valid)
        if stats["median_px"] > 0.01 * np.linalg.norm(cameras[name]["size"]):
            raise ValueError(
                f"{name} 留出样本重投影中位误差 {stats['median_px']:.1f} px 过大。请核对同步或重新拍摄。"
            )
        report[name] = dict(count=len(valid), front_ratio=len(valid) / total, lens_z_m=height, **stats)
    return report


def compare(cameras: dict, reference: dict, held_out: np.ndarray) -> dict:
    """Compare on exactly the same positive-depth observations in image space."""
    if set(reference) != set(cameras):
        raise ValueError("对照机位与测试机位不同。")
    ordered = {}
    centers = []
    for name, candidate in cameras.items():
        ref = reference[name]
        if ref["size"] != candidate["size"] or ref.get("fisheye"):
            raise ValueError(f"{name} 对照标定的分辨率或镜头类型不同。")
        k, d = camera_intrinsics(ref["matrix"], ref["distortions"], candidate["size"])
        r = _array(ref["rotation"], (3,), "对照旋转向量")
        t = _array(ref["translation"], (3,), "对照平移向量")
        center = -cv2.Rodrigues(r)[0].T @ t
        if any(np.linalg.norm(c - center) < 1e-5 for c in centers):
            raise ValueError("对照文件缺少独立机位的有效外参。")
        centers.append(center)
        ordered[name] = dict(matrix=k, distortions=d, rotation=r, translation=t)
    first = _reprojection(cameras, held_out)
    second = _reprojection(ordered, held_out)
    report = {}
    for name, (candidate, total, _) in first.items():
        old = second[name][0]
        shared = np.isfinite(candidate) & np.isfinite(old)
        count = int(shared.sum())
        if count < 20 or count < 0.8 * total:
            raise ValueError(f"{name} 共同有效观测不足，无法比较。")
        report[name] = dict(
            count=count, available=total, candidate=_stats(candidate[shared]), reference=_stats(old[shared])
        )
    return report
