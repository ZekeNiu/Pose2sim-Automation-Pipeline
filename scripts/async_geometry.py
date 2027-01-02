"""Offline comparisons for two calibrated views. No recording or project writes.

Coordinates are in camera calibration space, before filtering or interpolation
of missing samples. The first camera supplies the requested observation times.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from scipy.interpolate import PchipInterpolator

from pose2sim_pipeline_gui.live_geometry import Camera


@dataclass(frozen=True)
class Observations:
    camera: Camera
    t: np.ndarray
    uv: np.ndarray
    period: float

    def __post_init__(self):
        if (self.t.ndim != 1 or len(self.t) < 2 or not np.isfinite(self.t).all()
                or not (np.diff(self.t) > 0).all() or not np.isfinite(self.period) or self.period <= 0):
            raise ValueError("Camera timestamps must increase within one continuous recording")
        if self.uv.ndim != 3 or len(self.uv) != len(self.t) or self.uv.shape[-1] != 2:
            raise ValueError("Expected pixels [time, joint, xy]")

    def rectify(self):
        pixels = np.asarray(self.uv, dtype=float)
        ok = ((pixels >= 0) & (pixels < self.camera.size)).all(axis=-1)
        out = np.full_like(pixels, np.nan)
        f = np.diag(self.camera.matrix)[:2]
        if ok.any():
            points = cv2.undistortPoints(pixels[ok, None, :], self.camera.matrix, self.camera.distortion)
            out[ok] = points[:, 0] * f
        return out

    @property
    def projection(self):
        return np.diag([*np.diag(self.camera.matrix)[:2], 1.]) @ self.camera.extrinsic


def window(track, coords, targets, indices):
    """Use nominal cadence only to detect holes. Never bridge a missing landmark."""
    inside = (indices[:, 0] >= 0) & (indices[:, -1] < len(track.t))
    indices = indices.clip(0, len(track.t) - 1)
    dt = track.t[indices] - targets[:, None]
    valid = inside & np.all(np.diff(dt) <= 1.5 * track.period, axis=1)
    values = coords[indices].transpose(0, 2, 1, 3)
    return dt, values, valid[:, None] & np.isfinite(values).all(axis=(2, 3))


def _geometry(xyz, cams):
    rays = xyz[..., None, :] - np.array([c.center for c in cams])
    length = np.linalg.norm(rays, axis=-1)
    product = np.prod(length, axis=-1)
    dot = (rays[..., 0, :] * rays[..., 1, :]).sum(axis=-1)
    return (length.min(axis=-1) > 1e-8) & (np.abs(dot) <= np.cos(np.deg2rad(2)) * product)


def static(a, b, pa, pb):
    """Same two-view DLT and geometry gates as the live estimator, in XYZ."""
    uv = np.stack((pa, pb), axis=-2)
    valid = np.isfinite(uv).all(axis=(-1, -2))
    out = np.full((*valid.shape, 3), np.nan)
    if not valid.any():
        return out
    p = np.stack((a.projection, b.projection))
    rows = uv[valid, :, :, None] * p[:, 2:3] - p[:, :2]
    h = np.linalg.svd(rows.reshape(-1, 4, 4), full_matrices=False)[2][:, -1]
    ok = abs(h[:, 3]) >= 1e-10
    h /= np.where(ok, h[:, 3], 1.)[:, None]
    projected = np.einsum("cij,bj->bci", p, h)
    z = projected[:, :, 2:]
    errors = np.linalg.norm(projected[:, :, :2] / np.maximum(z, 1e-8) - uv[valid], axis=2)
    ok &= (z > 1e-8).all(axis=(1, 2)) & (errors <= 15.).all(axis=1)
    ok &= _geometry(h[:, :3], (a.camera, b.camera))
    out[valid] = np.where(ok[:, None], h[:, :3], np.nan)
    return out


def _interpolate(t, pixels):
    alpha = (-t[:, :3] / (t[:, 3:][:, ::-1] - t[:, :3]))[:, None, :, None]
    candidates = pixels[:, :, :3] * (1 - alpha) + pixels[:, :, 3:][:, :, ::-1] * alpha
    costs = np.linalg.norm(candidates[..., None, :, :] - candidates[..., :, None, :], axis=-1).sum(axis=-1)
    return np.take_along_axis(candidates, costs.argmin(axis=2)[..., None, None], axis=2)[:, :, 0]


def _curve(dt, pixels, valid):
    """Group axes only when the actual offsets agree. Four samples define a local PCHIP."""
    result = np.full_like(pixels[:, :, 0], np.nan)
    for i in range(len(dt)):
        keep = valid[i]
        if keep.any():
            result[i, keep] = PchipInterpolator(dt[i], pixels[i, keep], axis=1, extrapolate=False)(0.)
    return result


def _solve(rows, times, basis_count, projections, observations):
    # Camera equations are homogeneous only in position. Velocity and
    # acceleration have zero translation. Times are scaled within the window.
    scale = np.max(abs(times), axis=1, keepdims=True)
    basis = (times[:, :, None] / scale[:, :, None]) ** np.arange(basis_count)
    design = (basis[:, :, None, :, None] * rows[..., None, :3]).reshape(len(rows), len(projections), 2, -1)
    weights = np.ones_like(times)
    for step in range(4):
        mat = (design * weights[:, :, None, None]).reshape(len(rows), -1, 3 * basis_count)
        rhs = (-rows[..., 3] * weights[..., None]).reshape(len(rows), -1)
        u, s, vh = np.linalg.svd(mat, full_matrices=False)
        coeffs = np.einsum("bij,bi->bj", vh, np.einsum("bji,bj->bi", u, rhs) / np.maximum(s, 1e-12))
        path = basis @ coeffs.reshape(len(rows), basis_count, 3)
        projected = np.einsum("nij,bnj->bni", projections[:, :, :3], path) + projections[:, :, 3]
        z = projected[:, :, 2]
        errors = np.linalg.norm(projected[:, :, :2] / np.maximum(z[:, :, None], 1e-8) - observations, axis=2)
        if step == 3:
            break
        # Estimate radial noise from a Rayleigh median, then use a Cauchy
        # weight at the 95th percentile radius. Never upweight tiny residuals.
        sigma = np.maximum(.5, np.median(errors, axis=1, keepdims=True) / np.sqrt(2 * np.log(2)))
        weights = 1 / np.sqrt(1 + (errors / (sigma * np.sqrt(-2 * np.log(.05))))**2) / np.maximum(z, 1e-8)
    valid = ((s[:, -1] > 1e-8 * s[:, 0]) & (z > 1e-8).all(axis=1)
             & ((errors[:, :5] <= 15).sum(axis=1) >= 3) & ((errors[:, 5:] <= 15).sum(axis=1) >= 4))
    return coeffs[:, :3], valid


def dynamic(a, b, first, second, degree):
    """Fit one local 3D polynomial to both sets of timestamped camera rays."""
    dt1, xy1, ok1 = first
    dt2, xy2, ok2 = second
    valid = ok1 & ok2
    if xy1.shape[2] != 5 or xy2.shape[2] != 6:
        raise ValueError("Dynamic fit requires five reference and six secondary samples")
    indices = np.nonzero(valid)
    p = np.stack([a.projection] * 5 + [b.projection] * 6)
    out = np.full((*valid.shape, 3), np.nan)
    for start in range(0, len(indices[0]), 512):
        batch = tuple(axis[start:start+512] for axis in indices)
        uv = np.concatenate((xy1[batch], xy2[batch]), axis=1)
        dt = np.concatenate((dt1[batch[0]], dt2[batch[0]]), axis=1)
        rows = uv[..., None] * p[:, 2:3] - p[:, :2]
        xyz, ok = _solve(rows, dt, degree + 1, p, uv)
        ok &= _geometry(xyz, (a.camera, b.camera))
        out[batch] = np.where(ok[:, None], xyz, np.nan)
    return out


def reconstruct(a, b, targets):
    """All methods see identical input samples. No backfill, ranking or truth selection."""
    if a.uv.shape[1] != b.uv.shape[1]:
        raise ValueError("Camera marker lists differ")
    pa, pb = a.rectify(), b.rectify()
    t = a.t[targets]
    start = perf_counter()
    right = np.searchsorted(b.t, t)
    lo, hi = (right - 1).clip(0, len(pb)-1), right.clip(0, len(pb)-1)
    pick = np.where(t - b.t[lo] <= b.t[hi] - t + 1e-12, lo, hi)
    inside = (t >= b.t[0]) & (t <= b.t[-1])
    close = abs(b.t[pick] - t) <= b.period * .5 + 1e-12
    coords = dict(nearest=np.where((inside & close)[:, None, None], pb[pick], np.nan))
    prep = dict(nearest=perf_counter() - start)
    for n, name in ((1, "linear"), (2, "pchip"), (3, "medoid")):
        start = perf_counter()
        dt, samples, ok = window(b, pb, t, right[:, None] + np.arange(-n, n))
        if n == 1:
            alpha = (-dt[:, 0] / np.where(ok.any(axis=1), dt[:, 1]-dt[:, 0], 1.))[:, None, None]
            values = (1.-alpha) * samples[:, :, 0] + alpha * samples[:, :, 1]
        elif n == 2:
            values = _curve(dt, samples, ok)
        else:
            safe_dt = np.where(ok.any(axis=1)[:, None], dt, np.arange(-3, 3))
            values = _interpolate(safe_dt, samples)
        exact = (t == b.t[pick])[:, None, None]
        coords[name] = np.where(exact, pb[pick], np.where(ok[..., None], values, np.nan))
        prep[name] = perf_counter() - start
    result, timings = {}, {}
    for name, values in coords.items():
        start = perf_counter()
        result[name] = static(a, b, pa[targets], values)
        timings[name] = prep[name] + perf_counter() - start
    start = perf_counter()
    first = window(a, pa, t, targets[:, None] + np.arange(-2, 3))
    secondary = window(b, pb, t, right[:, None] + np.arange(-3, 3))
    prepare = perf_counter() - start
    for degree in (1, 2):
        start = perf_counter()
        name = "velocity" if degree == 1 else "quadratic"
        result[name] = dynamic(a, b, first, secondary, degree)
        timings[name] = prepare + perf_counter() - start
    return result, timings
