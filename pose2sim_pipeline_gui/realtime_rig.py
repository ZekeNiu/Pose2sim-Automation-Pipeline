"""Causal display rig. Inputs and measurements stay untouched; transforms are for rendering only."""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median

import numpy as np


def norm(v):
    return math.sqrt(float(v @ v))


def unit(v):
    length = norm(v)
    return v / length if length > 1e-8 else None


def cross(a, b):
    return np.array((a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]))


def basis(up, right):
    """Columns are anatomical anterior, superior and right, as in the bundled template."""
    y = unit(up)
    if y is None:
        return None
    x = unit(cross(y, right))
    if x is None:
        return None
    return np.column_stack((x, y, cross(x, y)))


def turn_towards(v, target, limit):
    cos = float(np.clip(v @ target, -1., 1.))
    angle = math.acos(cos)
    if angle <= limit:
        return target
    axis = unit(target - v*cos)
    if axis is None:
        return v
    return v*math.cos(limit) + axis*math.sin(limit)


def pair(p, name):
    a, b = p.get("L"+name), p.get("R"+name)
    return (a, b) if a is not None and b is not None else None


def midpoint(p, name, default):
    ends = pair(p, name)
    return (ends[0]+ends[1])*.5 if ends else p.get(default)


@dataclass(frozen=True)
class DisplayPose:
    matrices: dict
    joints: dict
    center: np.ndarray
    size: float
    view: np.ndarray
    missing: tuple[str, ...]
    space: str
    floor: bool


def two_link(start, middle, end, first, second, max_bend):
    """Fit joint and distal endpoint together, with two rigid lengths and bounded flexion."""
    upper = unit(middle-start)
    if upper is None:
        return None
    # Coordinate descent on ||B-b||² + ||C-c||². Forcing C to the observation
    # alone can produce a large fictitious bend when an almost straight limb is foreshortened.
    for _ in range(5):
        lower = unit(end-start-first*upper)
        if lower is None:
            return None
        upper = unit(middle + end - 2*start - second*lower)
        if upper is None:
            return None
    hinge = start + first*upper
    lower = unit(end-hinge)
    if lower is None or upper @ lower < -.995:
        return None
    lower = turn_towards(upper, lower, max_bend)
    return hinge, hinge + second*lower


class DisplayRig:
    """Segment lengths are learned once per track. No extrapolation over tracking gaps."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.size = None
        self.lengths = {}
        self.previous = {}
        self.observed = {}
        self.identity = None
        self.last = None
        self.view = None
        self.center = None

    def _length(self, key, observed, standard, tolerance=.14):
        if key not in self.lengths:
            typical = standard*self.size
            self.lengths[key] = max(typical*(1-tolerance), min(typical*(1+tolerance), observed))
        return self.lengths[key]

    def _limb(self, name, up, preferred, side_axis, dt):
        axis = unit(up)
        if axis is None:
            return None
        previous = self.previous.get(name)
        z = None
        if previous is not None:
            z = unit(previous - axis*(previous @ axis))
        proposal = basis(axis, preferred)
        if proposal is None:
            proposal = basis(axis, side_axis)
        if proposal is None:
            return None
        proposed = proposal[:, 2]
        if z is not None:
            proposed = turn_towards(z, proposed, min(.9, max(.15, dt*9.)))
        self.previous[name] = proposed
        return basis(axis, proposed)

    def solve(self, result):
        q = result.get("quality", {})
        space = result.get("space", "3d")
        # The same cameras can be listed in a different order on the next frame
        # because the synchronizer orders them by timestamp.
        key = (space, q.get("reference"), bool(q.get("vertical")), tuple(sorted(q.get("group") or ())))
        t = result.get("time_s")
        delta = t-self.last if self.last is not None and t is not None else 1/30
        if key != self.identity or q.get("segment_changed") or not 0 <= delta <= .25:
            self.reset()
            delta = 1/30
        self.identity, self.last = key, t
        pts = self.observed = {}
        for name, v in result.get("points3d", {}).items():
            try:
                point = np.asarray(v, float)
            except (ValueError, TypeError):
                continue
            if point.shape == (3,) and np.isfinite(point).all():
                pts[name] = point
        hips, shoulders = pair(pts, "Hip"), pair(pts, "Shoulder")
        pelvis = midpoint(pts, "Hip", "Hip")
        top = midpoint(pts, "Shoulder", "Neck")
        if space not in ("mono", "3d") or pelvis is None or top is None or not (hips or shoulders):
            self.previous.clear()
            return None
        span = norm(top-pelvis)
        anchor = shoulders or hips
        if span < 1.e-5 or not .1*span < norm(anchor[1]-anchor[0]) < 1.7*span:
            return None
        trunk = basis(top-pelvis, anchor[1]-anchor[0])
        if trunk is None:
            return None
        if self.size is None:
            factors = [span/.519, span/.519]
            for side in ("R","L"):
                for a, b, length in (("Hip","Knee",.408), ("Knee","Ankle",.42), ("Shoulder","Elbow",.287)):
                    if side+a in pts and side+b in pts:
                        factors.append(norm(pts[side+a]-pts[side+b])/length)
            self.size = max(.72, min(1.34, median(factors)/ (span/.519))) * span/.519
        size = self.size
        if not .30*size < span < .78*size:
            return None
        if self.view is None:
            # Unverified field vertical: use first pose for viewing, never for metric axes or gravity.
            up = np.array([0., 1., 0.])
            if not q.get("vertical") and space != "mono":
                ankles = pair(pts, "Ankle")
                up = unit(top-(ankles[0]+ankles[1])*.5) if ankles else trunk[:,1]
                if up is None:
                    up = trunk[:,1]
            frame = basis(up, anchor[1]-anchor[0])
            if frame is None:
                return None
            self.view = np.stack((-frame[:,2], frame[:,1], frame[:,0]))
            self.center = pelvis.copy()
        vertical = self.view[1]
        pelvis_basis = basis(.54*vertical+.46*trunk[:,1], hips[1]-hips[0]) if hips else trunk
        if pelvis_basis is None:
            pelvis_basis = trunk
        widths = {}
        for name, ends, default in (("Hip", hips, .167), ("Shoulder", shoulders, .34)):
            widths[name] = self._length(name, norm(ends[1]-ends[0]), default, .18) if ends else default*size
        matrices = {}
        joints = {}
        missing = []

        def put(name, rot, pt, scale):
            if rot is not None:
                matrices[name] = np.column_stack((rot*np.asarray(scale), pt)).astype(np.float32)

        put("pelvis", pelvis_basis, pelvis, (size, size, widths["Hip"]/.167))
        lumbar = pelvis + pelvis_basis @ (np.array([-.03,.125,0.])*size)
        chest = basis(top-lumbar, trunk[:,2])
        if chest is None:
            return None
        back = self._length("back", norm(top-lumbar), .3941, .14)
        shoulder_mid = lumbar + chest[:,1]*back
        put("chest", chest, lumbar, (size, back/.3941, widths["Shoulder"]/.34))

        # Ears and face can guide head direction, but they do not measure individual neck vertebrae.
        ears = pair(pts, "Ear")
        nose = pts.get("Nose")
        if ears or nose is not None or "Head" in pts:
            head = chest
            if ears and nose is not None:
                forward = nose - (ears[0]+ears[1])*.5
                side = unit(ears[1]-ears[0])
                if side is not None and norm(forward) > .018*size:
                    face = unit(forward+.035*size*chest[:,1])
                    if face is not None:
                        face = turn_towards(chest[:,0], face, 1.3)
                        side = turn_towards(chest[:,2], side, 1.35)
                        candidate = basis(cross(side,face), side)
                        if candidate is not None and candidate[:,1] @ chest[:,1] > .3:
                            head = candidate
            # The skull rotates about the template's head_torso joint, not a
            # point extrapolated from the shoulder observations in world space.
            put("head", head, lumbar+chest[:,1]*(.5640581*back/.3941), size)
        else:
            missing.append("头部")
        for sign, side in ((1, "R"), (-1, "L")):
            for leg in (True, False):
                names = ("Hip","Knee","Ankle") if leg else ("Shoulder","Elbow","Wrist")
                a, b, c = [pts.get(side+n) for n in names]
                first, second = ("thigh","shin") if leg else ("arm","forearm")
                start = pelvis if leg else shoulder_mid
                root = pelvis_basis if leg else chest
                start = start + root[:,2]*(sign*widths[names[0]]/2)
                if a is None or b is None or norm(a-start) > .22*size:
                    missing.append(side+first)
                    continue
                l1, l2 = (.408, .420) if leg else (.287, .252)
                d1 = norm(b-a)
                if not .5*l1*size < d1 < 1.65*l1*size:
                    missing.append(side+first)
                    continue
                len1 = self._length(side+first, d1, l1)
                mid = start + unit(b-a)*len1
                tip = None
                preferred = root[:,2]
                if c is not None and .48*l2*size < norm(c-b) < 1.65*l2*size:
                    len2 = self._length(side+second, norm(c-b), l2)
                    chain = two_link(start, b, c, len1, len2, math.radians(162 if leg else 155))
                    if chain:
                        mid, tip = chain
                        bend = cross(mid-start, tip-mid)
                        strength = norm(bend)/(len1*len2)
                        if strength > .16:
                            twist = unit(-bend if leg else bend)
                            preferred = turn_towards(root[:,2], twist, 1.08 if leg else 2.5)
                r1 = self._limb(side+first, start-mid, preferred, root[:,0], delta)
                if r1 is None:
                    missing.append(side+first)
                    continue
                put(side+first, r1, start, (size, len1/l1, size))
                joints[side+names[0]] = start
                joints[side+names[1]] = mid
                if tip is None:
                    missing.append(side+second)
                    continue
                joints[side+names[2]] = tip
                r2 = self._limb(side+second, mid-tip, preferred, root[:,0], delta)
                put(side+second, r2, mid, (size, len2/l2, size))
                if leg:
                    toe = pts.get(side+"BigToe", pts.get(side+"FootIndex", pts.get(side+"SmallToe")))
                    heel = pts.get(side+"Heel")
                    if r2 is None:
                        missing.append(side+"foot")
                        continue
                    if toe is not None:
                        direction = unit(toe-heel if heel is not None else toe-c+.055*size*r2[:,1])
                    elif heel is not None and .03*size < norm(c-heel) < .15*size:
                        # Without a forefoot landmark the ankle and heel still constrain
                        # yaw. Display a neutral pitch and flag the missing observation.
                        sole = c - heel - vertical*((c-heel) @ vertical)
                        direction = unit(sole) if norm(sole) > .025*size else None
                        missing.append("足尖")
                    else:
                        direction = None
                    if direction is None:
                        missing.append(side+"foot")
                        continue
                    forward = turn_towards(r2[:,0], direction, 1.2)
                    lateral = unit(cross(forward, r2[:,1]))
                    if lateral is not None:
                        put(side+"foot", basis(cross(lateral, forward), lateral), tip, size)
                    else:
                        missing.append(side+"foot")
                elif r2 is not None:
                    hand = r2
                    if side+"Index" in pts:
                        direction = unit(c-pts[side+"Index"])
                        if direction is not None:
                            hand = basis(turn_towards(r2[:,1], direction,.8), r2[:,2])
                    put(side+"hand", hand, tip, size)
        # A reacquired limb starts from the new observation without a stale twist.
        self.previous = {name:z for name,z in self.previous.items() if name in matrices}
        center = pelvis + vertical*((self.center-pelvis) @ vertical)
        return DisplayPose(matrices, joints, center, size, self.view, tuple(missing), space,
                           bool(q.get("vertical") and q.get("metric_scale")))
