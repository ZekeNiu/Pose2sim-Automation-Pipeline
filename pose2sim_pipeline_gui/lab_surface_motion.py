"""Extra surface pigments. These paths never enter the motion or report arrays.

Each endpoint is from the offline atlas. The reference sample is the subject's
registered neutral pose, independent of the first recorded frame.
"""
from __future__ import annotations

import numpy as np

# mesh, attachment label, origin tag/parent, end tag/parent, humeral obstacle
# The atlas tags "o" and "e" identify markers, not physiological directions.
_ROUTES = (
    ("Anconeus muscle", None, "o", "Humerus", "e", "Ulna", False),
    ("Pectoralis minor muscle", None, "e1", "Fourth rib", "o", "Scapula", False),
    ("Levator scapulae", None, "o", "Atlas (C1)", "e", "Scapula", False),
    ("Clavicular head of pectoralis major muscle", "Pectoralis major muscle",
     "o", "Clavicle", "e", "Humerus", False),
    ("Subscapularis muscle", None, "o", "Scapula", "e", "Humerus", True),
    ("Infraspinatus muscle", None, "o", "Scapula", "e", "Humerus", True),
    ("Teres minor muscle", None, "o", "Scapula", "e", "Humerus", True),
)


def wrapped(a, b, c):
    # A taut segment between two points tangent to a spherical obstacle.
    u = a - c
    v = b - c
    p, q = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    if min(p.min(), q.min()) < .010:
        raise ValueError("接近关节中心")
    radius = min(p[0], q[0])
    angle = np.arccos(np.clip((u * v).sum(axis=1) / (p * q), -1., 1.))
    alpha = np.arccos(np.clip(radius / p, 0, 1))
    beta = np.arccos(np.clip(radius / q, 0, 1))
    arc = angle - alpha - beta
    detour = p * np.sin(alpha) + q * np.sin(beta) + radius * arc
    return np.where(arc > 0, detour, np.linalg.norm(a - b, axis=1))


def _samples(xyz, moves):
    return np.vstack((xyz, moves @ np.append(xyz, 1.)))


def display_lengths(tracks, atlas):
    """Return {mesh: (requires_shoulder, [neutral_mm, *per_frame_mm])}."""
    from .lab_atlas import make_fitter
    from .lab_shoulder import shoulder_motion

    fields = ("bone_joint_names", "bone_joint_centers", "rig_neutral", "rig_names", "rig_moves", "rig_bounds")
    if not all(field in tracks for field in fields) or "attachment_bones" not in atlas:
        return {}
    result = {}
    markers = dict(zip(atlas["attachment_keys"], zip(atlas["attachment_bones"], atlas["attachment_centers"])))
    meshes = set(atlas["keys"])
    names = list(tracks["rig_names"])
    frames = {key: tracks["rig_moves"][:, j] for j, key in enumerate(names)}
    try:
        fit = make_fitter(tracks, atlas)
        extra, quality = shoulder_motion(tracks)
    except (KeyError, ValueError, OSError, np.linalg.LinAlgError):
        return {}
    frames.update(extra)

    for side in ("r", "l"):
        def endpoint(label, tag, parent):
            parent_key = parent if parent == "Atlas (C1)" else parent + "." + side
            actual, xyz = markers[label + "." + tag + side]
            if actual != parent_key or (1 if side == "r" else -1) * xyz[2] <= 0:
                raise ValueError("附着点与骨段不符")
            body = "torso" if parent in ("Fourth rib", "Atlas (C1)") else parent.lower() + "_" + side
            return _samples(fit(parent_key, xyz), frames[body])

        for name, label, start, origin, end, insertion, wrap in _ROUTES:
            key = name + "." + side
            girdle = origin in ("Scapula", "Clavicle") or insertion == "Scapula"
            if key not in meshes or (girdle and not quality[side]["usable"]):
                continue
            try:
                a = endpoint(label or name, start, origin)
                b = endpoint(label or name, end, insertion)
                if wrap:
                    arm = "humerus_" + side
                    center = tracks["rig_neutral"][names.index(arm), :, 3]
                    length = wrapped(a, b, _samples(center, frames[arm]))
                else:
                    length = np.linalg.norm(a - b, axis=1)
            except (KeyError, ValueError, np.linalg.LinAlgError):
                continue
            if not np.isfinite(length).all() or not .02 < length[0] < .40:
                continue
            # Reject the whole link on a registration failure. Never clamp
            # individual samples into a plausible looking trajectory.
            if length.min() < .6 * length[0] or length.max() > 1.6 * length[0]:
                continue
            result[key] = (girdle, length * 1000)
    return result
