"""Geometry in the Pose2Sim world and Y-up TRC coordinate systems."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path

import numpy as np
import toml


Points2D = dict[str, tuple[float, float]]
Points3D = dict[str, tuple[float, float, float]]
HALPE_26 = (
    "Nose",
    "LEye",
    "REye",
    "LEar",
    "REar",
    "LShoulder",
    "RShoulder",
    "LElbow",
    "RElbow",
    "LWrist",
    "RWrist",
    "LHip",
    "RHip",
    "LKnee",
    "RKnee",
    "LAnkle",
    "RAnkle",
    "Head",
    "Neck",
    "Hip",
    "LBigToe",
    "RBigToe",
    "LSmallToe",
    "RSmallToe",
    "LHeel",
    "RHeel",
)


@dataclass(frozen=True)
class Camera:
    size: tuple[int, int]
    matrix: np.ndarray
    distortion: np.ndarray
    extrinsic: np.ndarray
    center: np.ndarray

    @classmethod
    def from_table(cls, table: dict) -> Camera:
        import cv2

        size = np.asarray(table["size"], dtype=float).reshape(2)
        matrix = np.asarray(table["matrix"], dtype=float).reshape(3, 3)
        distortion = np.asarray(table["distortions"], dtype=float).ravel()
        rotation = np.asarray(table["rotation"], dtype=float).reshape(3)
        translation = np.asarray(table["translation"], dtype=float).reshape(3)
        if table.get("fisheye") or len(distortion) not in (4, 5, 8, 12, 14):
            raise ValueError("仅支持普通透视相机及 OpenCV 畸变参数")
        if (
            not all(np.isfinite(a).all() for a in (size, matrix, distortion, rotation, translation))
            or min(size) <= 0
            or np.any(size != size.round())
            or min(matrix[0, 0], matrix[1, 1]) <= 0
            or not np.allclose(matrix[2], [0, 0, 1])
        ):
            raise ValueError("相机尺寸或标定参数无效")
        r = cv2.Rodrigues(rotation)[0]
        return cls(
            tuple(map(int, size)), matrix, distortion, np.column_stack((r, translation)), -r.T @ translation
        )


def load_cameras(path: Path) -> dict[str, Camera]:
    cameras = {}
    for section, table in toml.loads(Path(path).read_text(encoding="utf-8-sig")).items():
        if not isinstance(table, dict) or "matrix" not in table:
            continue
        name = str(table.get("name", section))
        if not name or name in cameras:
            raise ValueError("相机名称重复或缺失")
        cameras[name] = Camera.from_table(table)
    if not cameras:
        raise ValueError("未找到可用的相机参数")
    return cameras


def _solve_position(rows, centers, views, depths):
    # Avoid ill-conditioned depth estimates when sight lines are nearly parallel.
    a = np.concatenate([rows[i] for i in views])
    homogeneous = np.linalg.svd(a, full_matrices=False)[2][-1]
    if abs(homogeneous[3]) < 1e-10:
        return None
    point = homogeneous[:3] / homogeneous[3]
    rays = point - centers[list(views)]
    lengths = np.linalg.norm(rays, axis=1)
    if lengths.min() < 1e-8:
        return None
    rays /= lengths[:, None]
    if np.min(np.abs(rays @ rays.T)) > math.cos(math.radians(2)):
        return None
    # Rows are x*P3-P1, y*P3-P2 in pixel units. Reproject after undistortion.
    z = depths[:, :3] @ point + depths[:, 3]
    residual = np.linalg.norm(rows[:, :, :3] @ point + rows[:, :, 3], axis=1)
    return point, np.divide(residual, z, out=np.full(len(z), math.inf), where=z > 1e-8)


def triangulate(
    cameras: dict[str, Camera], points: dict[str, Points2D], reprojection_limit: float,
    *, diagnostics: dict | None = None,
) -> tuple[Points3D, float | None]:
    """Undistort and solve each keypoint by DLT, rejecting negative depth and outliers."""
    import cv2

    observations = {}
    for name, camera in cameras.items():
        keypoints = points.get(name, {})
        if not keypoints:
            continue
        pixels = np.asarray(list(keypoints.values()), dtype=float)
        normalized = cv2.undistortPoints(pixels[:, None], camera.matrix, camera.distortion).reshape(-1, 2)
        for key, xy in zip(keypoints, normalized):
            if np.isfinite(xy).all():
                block = xy[:, None] * camera.extrinsic[2] - camera.extrinsic[:2]
                block *= camera.matrix[[0, 1], [0, 1]][:, None]
                observations.setdefault(key, []).append((block, camera.center, camera.extrinsic[2], name))

    result, errors = {}, []
    for key, observations_for_key in observations.items():
        n = len(observations_for_key)
        if diagnostics is not None:
            diagnostics[key] = {"views": [v[3] for v in observations_for_key], "reason": "缺少第二视角"}
        if n < 2:
            continue
        rows, centers, depths, names = zip(*observations_for_key)
        rows, centers, depths = map(np.asarray, (rows, centers, depths))
        all_views = tuple(range(n))
        inliers = all_views
        fit = _solve_position(rows, centers, all_views, depths)
        if n > 2 and (fit is None or max(fit[1]) > reprojection_limit):
            # Each pair proposes a hypothesis. Only accept a strict majority of cameras.
            best_rank, fit = None, None
            hypotheses = {}
            for pair in combinations(all_views, 2):
                candidate = _solve_position(rows, centers, pair, depths)
                if candidate is None:
                    continue
                keep = tuple(np.flatnonzero(candidate[1] <= reprojection_limit))
                if len(keep) <= n // 2 or keep in hypotheses:
                    continue
                candidate = _solve_position(rows, centers, keep, depths)
                if candidate is None:
                    continue
                residuals = candidate[1][list(keep)]
                if max(residuals) > reprojection_limit:
                    continue
                hypotheses[keep] = candidate[1]
                rank = (-len(keep), np.mean(residuals**2))
                if best_rank is None or rank < best_rank:
                    fit, best_rank = (candidate[0], residuals), rank
                    inliers = keep
            # With three views, two different pairs can each intersect almost
            # exactly (e.g. a swapped wrist on an epipolar line). A smaller
            # floating-point residual cannot break this tie. Require the winning
            # consensus to be compatible with the other equally supported views.
            if fit is not None and any(
                len(other) == len(inliers) and other != inliers
                and max(hypotheses[inliers][list(other)]) > reprojection_limit
                and max(distances[list(inliers)]) > reprojection_limit
                for other, distances in hypotheses.items()
            ):
                if diagnostics is not None:
                    diagnostics[key]["reason"] = "多组机位得到相互矛盾的位置"
                continue
        if fit is not None and max(fit[1]) <= reprojection_limit:
            x, y, z = fit[0]
            result[key] = (float(y), float(z), float(x))
            errors.extend(fit[1])
            if diagnostics is not None:
                rays = fit[0] - centers[list(inliers)]
                rays /= np.linalg.norm(rays, axis=1)[:, None]
                cosine = np.min(np.abs(rays @ rays.T))
                diagnostics[key] = {
                    "views": [names[j] for j in inliers],
                    "reprojection_px": [float(v) for v in fit[1]],
                    "intersection_deg": math.degrees(math.acos(min(1., float(cosine)))),
                }
        elif diagnostics is not None:
            diagnostics[key]["reason"] = "交会角不足" if fit is None else "深度或重投影误差不合格"
    return result, float(np.sqrt(np.mean(np.square(errors)))) if errors else None


# Each row compares the two *directed* segments AB and CD. Segments may have
# different origins. Their separation is observable even without joint axes.
ANGLE_SEGMENTS = {
    f"{prefix}_{key}": tuple(side + marker for marker in markers)
    for side, prefix in (("L", "left"), ("R", "right"))
    for key, markers in (
        ("knee", ("Hip", "Knee", "Knee", "Ankle")),
        ("elbow", ("Shoulder", "Elbow", "Elbow", "Wrist")),
        ("hip", ("Shoulder", "Hip", "Hip", "Knee")),
        ("shoulder", ("Shoulder", "Hip", "Shoulder", "Elbow")),
        ("ankle", ("Ankle", "Knee", "Heel", "BigToe")),
        ("wrist", ("Elbow", "Wrist", "Wrist", "PalmMid")),
    )
}
ANGLE_SEGMENTS["neck"] = ("Hip", "Neck", "Neck", "Head")


def required_markers(joint: str) -> set[str]:
    markers = set(ANGLE_SEGMENTS[joint])
    if joint.endswith("_wrist"):
        side = ANGLE_SEGMENTS[joint][0][0]
        markers.remove(side + "PalmMid")
        markers.update((side + "Index", side + "Pinky"))
    return markers


def _angles(points):
    vectors = {name: np.asarray(p, float) for name, p in points.items()}
    for side in "RL":
        if side + "Index" in vectors and side + "Pinky" in vectors:
            vectors[side + "PalmMid"] = (vectors[side + "Index"] + vectors[side + "Pinky"]) * 0.5
    for joint, (a, b, c, d) in ANGLE_SEGMENTS.items():
        if a not in vectors or b not in vectors or c not in vectors or d not in vectors:
            continue
        u, v = vectors[b] - vectors[a], vectors[d] - vectors[c]
        divisor = np.linalg.norm(u) * np.linalg.norm(v)
        if not math.isfinite(divisor) or divisor < 1e-10:
            continue
        yield joint + "_deg", math.degrees(math.acos(np.clip((u @ v) / divisor, -1.0, 1.0)))


class MotionMetrics:
    """Causal segment angles and time-based derivatives. Never bridge missing data."""

    POSITIONS = {
        "pelvis": None,
        "hip_marker": "Hip",
        "head": "Head",
        "neck": "Neck",
        **{
            f"{prefix}_{part.lower()}": side + part
            for side, prefix in (("L", "left"), ("R", "right"))
            for part in ("Wrist", "Elbow", "Knee", "Ankle", "Hip", "Shoulder", "Heel", "BigToe")
        },
    }

    def __init__(self):
        self.history: dict[str, deque] = {}
        self.reference = None
        self.previous_time = None
        self.space = None

    def _slope(self, key, time_s, value):
        samples = self.history.setdefault(key, deque(maxlen=32))
        samples.append((time_s, value))
        while len(samples) > 2 and time_s - samples[0][0] > 0.1:
            samples.popleft()
        if len(samples) < 2:
            return None
        times, values = zip(*samples)
        t = np.asarray(times) - np.mean(times)
        return (t @ np.asarray(values)) / (t @ t)

    def update(self, time_s: float, points: Points3D | Points2D, space: str) -> dict[str, float]:
        """space='3d' for metres, or a camera id for projected image-plane angles."""
        if self.space != space or self.previous_time is None or not 1e-6 < time_s - self.previous_time <= 0.25:
            self.history.clear()
            self.reference = None
        self.space, self.previous_time = space, time_s
        out, active = {}, set()
        for key, angle in _angles(points):
            active.add(key)
            out[key] = angle
            slope = self._slope(key, time_s, angle)
            if slope is not None:
                out[key + "_s"] = float(slope)

        if space == "3d":
            positions = {}
            if "LHip" in points and "RHip" in points:
                pelvis = (np.array(points["LHip"]) + points["RHip"]) * 0.5
                positions["pelvis"] = pelvis
                if self.reference is None:
                    self.reference = pelvis
                out["pelvis_displacement_m"] = float(np.linalg.norm(pelvis - self.reference))
            else:
                self.reference = None
            for key, marker in self.POSITIONS.items():
                if marker and marker in points:
                    positions[key] = points[marker]
            for key, xyz in positions.items():
                active.add(key)
                velocity = self._slope(key, time_s, xyz)
                if velocity is not None:
                    out[key + "_speed_m_s"] = float(np.linalg.norm(velocity))
                    for axis, v in zip("xyz", velocity):
                        out[f"{key}_v{axis}_m_s"] = float(v)
        for key in self.history.keys() - active:
            del self.history[key]
        return out
