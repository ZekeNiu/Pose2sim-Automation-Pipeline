"""Diagnostics for fixed-lens pinhole calibration. Never alter observations."""

from __future__ import annotations

import cv2
import numpy as np


def image_coverage(size, samples):
    """Image support of real calibration corners, without interpolating a mask."""
    pixels = np.concatenate([s.uv for s in samples]).astype(np.float32)
    return dict(size=list(map(int, size)), hull=cv2.convexHull(pixels).reshape(-1, 2).tolist())


def scene_coverage(size, lens, pixels):
    support = lens.get("image_coverage") if isinstance(lens, dict) else None
    if not isinstance(support, dict) or support.get("size") != list(size):
        return None
    try:
        hull = np.asarray(support.get("hull"), dtype=np.float32)
    except (TypeError, ValueError, OverflowError):
        return None
    if hull.ndim != 2 or hull.shape[1] != 2 or len(hull) < 3 or not np.isfinite(hull).all():
        return None
    outside = []
    count = 0
    for number, p in enumerate(pixels, 1):
        if p is None:
            continue
        count += 1
        distance = cv2.pointPolygonTest(hull, tuple(map(float, p)), True)
        if distance < -.5:
            outside.append((distance, number))
    if not outside:
        return dict(count=count, outside=[])
    farthest = min(outside)[1]
    x, y = np.clip(np.floor(np.asarray(pixels[farthest-1]) / size * 3).astype(int), 0, 2)
    area = (("左上", "上方", "右上"), ("左侧", "中央", "右侧"), ("左下", "下方", "右下"))[y][x]
    return dict(count=count, outside=[i for _, i in outside], farthest=farthest, area=area)


def coverage_hint(info):
    if not info or not info.get("outside"):
        return ""
    return (f"{len(info['outside'])}/{info['count']} 个点超出内参采样区，"
            f"可在画面{info['area']}第 {info['farthest']} 点附近补拍标定板。")


def validate_samples(samples, view_ids):
    if len(view_ids) != len(samples) or len(set(view_ids)) != len(samples):
        raise ValueError("板位编号缺失或重复，请重新核对")
    seen = {}
    for number, sample in zip(view_ids, samples):
        if any(
            points.shape != (len(sample.uv), dimension)
            or not np.isfinite(points).all()
            or len(np.unique(points, axis=0)) != len(points)
            or np.linalg.matrix_rank(points - points.mean(axis=0)) < 2
            for points, dimension in ((sample.xyz, 3), (sample.uv, 2))
        ):
            raise ValueError(f"板位 {number}　角点缺失、重复或共线，请核对角点位置")
        # Manual captures and copied project images can repeat the same pixels
        # under different view IDs. Compare in the solver's float32 precision,
        # independent of the corner enumeration or board orientation.
        uv = sample.uv.astype("f")
        signature = uv[np.lexsort(uv.T)].tobytes()
        if signature in seen:
            raise ValueError(f"板位 {number} 与 {seen[signature]} 角点重复，请剔除重复画面并扩大覆盖")
        seen[signature] = number


def _radial_check(d, max_r2):
    # The model estimated here fixes k3=0. Minimum of d(r_distorted)/d(r)
    # over the fitted radius interval, not extrapolation to unobserved corners.
    k1, k2 = d.ravel()[:2]
    tests = [0., max_r2]
    if k2 > 0:
        tests.append(np.clip(-3 * k1 / (10 * k2), 0., max_r2))
    slope = min(1 + 3 * k1 * x + 5 * k2 * x * x for x in tests)
    if not np.isfinite(slope) or slope <= 0:
        raise ValueError("已采范围内的镜头畸变出现折返，请检查裁切、对焦并补采边缘板位")
    return float(slope)


def lens_geometry(k, d, samples, rotations, translations, view_ids):
    """Remove per-pose nuisance columns before checking the shared camera Jacobian."""
    blocks, rows, max_r2 = [], [], 0.
    for number, obs, r, t in zip(view_ids, samples, rotations, translations):
        xyz = obs.xyz @ cv2.Rodrigues(r)[0].T + t.ravel()
        if not np.isfinite(xyz).all() or (xyz[:, 2] <= 0).any():
            raise ValueError(f"板位 {number}　角点深度异常，请核对角点次序和板型")
        max_r2 = max(max_r2, np.max(np.sum((xyz[:, :2] / xyz[:, 2:]) ** 2, axis=1)))
        uv, jac = cv2.projectPoints(obs.xyz, r, t, k, d)
        distance = np.linalg.norm(uv.reshape(-1, 2) - obs.uv, axis=1)
        rows.append(dict(view=number, rms_px=float(np.sqrt(np.mean(distance**2))),
                         p95_px=float(np.percentile(distance, 95))))
        if not np.isfinite(jac).all() or np.linalg.matrix_rank(jac[:, :6]) < 6:
            raise ValueError(f"板位 {number}　板面姿态不稳定，请变换角度后补采")
        q = np.linalg.qr(jac[:, :6], mode="reduced")[0]
        shared = jac[:, 6:14]  # fx, fy, cx, cy, k1, k2, p1, p2
        blocks.append(shared - q @ (q.T @ shared))
    jac = np.vstack(blocks)
    scale = np.linalg.norm(jac, axis=0)
    singular = np.linalg.svd(jac / np.where(scale > 0, scale, 1.), compute_uv=False)
    if not singular[-1] > np.sqrt(np.finfo(float).eps) * singular[0]:
        raise ValueError("镜头参数无法分别确定，请覆盖画面四角并向不同方向倾斜板面")
    return dict(per_view=rows, jacobian_ratio=float(singular[-1] / singular[0]),
                min_radial_slope=_radial_check(d, max_r2))


def _holdout_error(obs, k, d):
    # Select the pose-defining corners from their known board coordinates only.
    # No held-out pixel is used to establish the pose of this view.
    x, y = [np.unique(c, return_inverse=True)[1].ravel() for c in obs.xyz[:, :2].T]
    n = len(x)
    fit = (x + y) % 2 == 0
    if not (4 <= fit.sum() <= n - 2) or np.linalg.matrix_rank(np.c_[x[fit], y[fit], np.ones(fit.sum())]) < 3:
        fit = np.zeros(n, bool)
        # Geometrically spread an initial subset on partially visible boards.
        chosen = [int(np.argmin(x + y))]
        dist = np.full(n, np.inf)
        for _ in range(max(4, n // 2) - 1):
            dist = np.minimum(dist, np.linalg.norm(obs.xyz - obs.xyz[chosen[-1]], axis=1))
            chosen.append(int(np.argmax(dist)))
        fit[chosen] = True
    if np.linalg.matrix_rank(obs.xyz[fit] - obs.xyz[fit].mean(axis=0)) < 2:
        return None
    ok, r, t = cv2.solvePnP(obs.xyz[fit], obs.uv[fit], k, d, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or np.any(obs.xyz @ cv2.Rodrigues(r)[0][2] + t.ravel()[2] <= 0):
        return None
    projected = cv2.projectPoints(obs.xyz[~fit], r, t, k, d)[0].reshape(-1, 2)
    distances = np.linalg.norm(projected - obs.uv[~fit], axis=1)
    return distances if np.isfinite(distances).all() else None


def lens_crosscheck(size, samples, view_ids, solve):
    """Three contiguous view folds. Secondary fits are for diagnostics only."""
    rows, errors, missed = [], [], []
    ids = np.arange(len(samples))
    for group in np.array_split(ids, 3):
        train = [samples[i] for i in np.setdiff1d(ids, group)]
        try:
            rms, k, d, rotations, translations = solve(size, train)
            if rms > 2.5:
                raise ValueError("留出折的内参拟合不稳定")
            lens_geometry(k, d, train, rotations, translations, range(1, len(train) + 1))
        except (cv2.error, ValueError, np.linalg.LinAlgError):
            missed.extend(view_ids[i] for i in group)
            continue
        for i in group:
            try:
                distances = _holdout_error(samples[i], k, d)
            except (cv2.error, np.linalg.LinAlgError):
                distances = None
            if distances is None:
                missed.append(view_ids[i])
                continue
            errors.extend(distances)
            rows.append(dict(view=view_ids[i], count=len(distances),
                             p95_px=float(np.percentile(distances, 95))))
    report = dict(folds=3, per_view=rows, unavailable=missed, count=len(errors))
    if errors:
        scores = np.array([r["p95_px"] for r in rows])
        mid = np.median(scores)
        # A robust ranking for review only. No silent trimming or refitting.
        threshold = max(2.5, mid + 3 * 1.4826 * np.median(np.abs(scores - mid)))
        report.update(median_px=float(np.median(errors)), p95_px=float(np.percentile(errors, 95)),
                      worst_view=max(rows, key=lambda r: r["p95_px"])["view"],
                      review_views=[r["view"] for r in rows if r["p95_px"] > threshold])
    return report


def lens_summary(quality):
    """Compact review text. Old and imported lenses may have no diagnostics."""
    check = quality.get("crosscheck")
    if not isinstance(check, dict):
        return ""
    total = len(check.get("per_view", [])) + len(check.get("unavailable", []))
    if not check.get("count"):
        return "留出检查未完成，请增加不同角度的板位"
    text = f"留出 {len(check['per_view'])}/{total} 幅，误差 P95 {check['p95_px']:.2f} 像素"
    if check.get("review_views"):
        text += "　建议核对板位 " + "、".join(map(str, check["review_views"]))
    if check.get("unavailable"):
        text += "　部分板位无法核对"
    return text
