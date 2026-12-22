"""Register one anatomical atlas to one solved OpenSim motion.

The skin uses this motion's segment transforms. The optional shoulder display
shares the same neutral registration and poses as the shoulder bone layer.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from .lab_anatomy import TRACK_GROUPS, available

ATLAS = Path(__file__).with_name("atlas") / "anatomy_atlas.npz"


def tracks_for(data, key):
    name, _, side = key.rpartition(".")
    return tuple(unit for unit in available(data) if unit.group == TRACK_GROUPS.get(name) and unit.side == side)


def _frame(name, side):
    """Match bone identities before doing any nearest-surface queries."""
    pairs = {"Humerus": "humerus", "Ulna": "ulna", "Radius": "radius", "Femur": "femur",
             "Tibia": "tibia", "Fibula": "tibia", "Patella": "patella", "Talus": "talus"}
    if name in pairs:
        return pairs[name] + "_" + side
    if name == "Sacrum":
        return "sacrum"
    if name in ("Hip bone", "Coccyx"):
        return "pelvis"
    if name.startswith("Vertebra L"):
        return "lumbar" + name[-1]
    if (name.startswith("Vertebra") or name.endswith(("rib", "sternum"))
            or name in ("Scapula", "Clavicle", "Xiphoid process", "Atlas (C1)", "Axis (C2)")):
        return "torso"
    # The model's toe joint is at the metatarsal heads. The metatarsals
    # themselves remain part of the foot when the phalanges dorsiflex.
    if "metatarsal" in name:
        return "calcn_" + side
    if "of foot" in name:
        return "toes_" + side
    if name in ("Calcaneus", "Cuboid bone", "Navicular bone") or "cuneiform" in name:
        return "calcn_" + side
    if ("of hand" in name or "metacarpal" in name or
            name in ("Capitate bone", "Hamate bone", "Lunate bone", "Pisiform bone", "Scaphoid bone",
                     "Trapezium bone", "Trapezoid bone", "Triquetrum bone")):
        return "hand_" + side
    return "head"


def _candidates(name, region, side):
    """Restrict skinning to the anatomical chain, especially at the flank, groin and wrists."""
    n = name.lower()
    if region == "头颈":
        # No independent face, eye or jaw coordinates in this rig.
        if re.search("capitis|colli|scalenus|sternocleidomastoid|platysma|hyoid|"
                     "pharyn|digastric|thyroid|arytenoid|laryn", n):
            return {"head", "torso"}
        return {"head"}
    spine = {"torso", "pelvis", *(f"lumbar{i}" for i in range(1, 6))}
    if region == "躯干":
        if "capitis" in n or "trapezius" in n or "colli" in n:
            spine.add("head")
        if "pectoralis major" in n or "latissimus" in n:
            spine.add("humerus_" + side)
        return spine
    if region == "上肢":
        group = {"humerus", "ulna", "radius", "hand"}
        if re.search("of hand|interossei|lumbrical|opponens|(?:abductor|flexor) pollicis brevis|"
                     "abductor digiti minimi|flexor digiti minimi|palmaris brevis|adductor pollicis", n):
            return {"hand_" + side}
        if re.search("deltoid|scapular|spinatus|teres (major|minor)|coracobrachialis", n):
            return {"torso", "humerus_" + side}
        if "brachii" in n:
            group.discard("hand")
            if "biceps" in n:
                group.discard("ulna")
            else:
                group.discard("radius")
        if "brachialis" in n:
            group = {"humerus", "ulna"}
        frames = {k + "_" + side for k in group}
        if "biceps brachii" in n or "long head of triceps" in n:
            frames.add("torso")
        return frames
    if region == "下肢":
        if re.search("tibialis|fibularis|soleus|of foot|hallucis|digitorum|calcaneal tendon", n):
            return {k + "_" + side for k in ("tibia", "calcn", "talus", "toes")}
        if re.search("gluteus|piriformis|gemellus|obturator|quadratus femoris", n):
            return {"pelvis", "femur_" + side}
        frames = {k + "_" + side for k in ("femur", "tibia", "calcn", "talus", "toes")}
        if re.search("vastus|rectus femoris", n):
            frames.add("patella_" + side)
        if re.search("psoas|iliacus", n):
            return spine | {"femur_" + side}
        if not re.search("vastus|short head of biceps", n):
            frames.add("pelvis")
        return frames
    return set()


def _source_bones(atlas):
    grouped = {}
    for i in np.flatnonzero(atlas["kinds"] == "bone"):
        key = _frame(atlas["names_en"][i], atlas["sides"][i])
        grouped.setdefault(key, []).append(atlas["vertices"][slice(*atlas["vertex_bounds"][i])])
    return {name: np.concatenate(parts) for name, parts in grouped.items()}


def _binding_markers(atlas):
    """Use the physical parent when a marker suffix disagrees with its side."""
    positions = {}
    parents = atlas.get("attachment_bones", [""] * len(atlas["attachment_keys"]))
    for k, p, bone in zip(atlas["attachment_keys"], atlas["attachment_centers"], parents):
        if bone.endswith((".r", ".l")):
            side = bone[-1]
            if (1 if side == "r" else -1) * p[2] < 0:
                continue
            k = k[:-1] + side
        positions[k] = bone, p
    # In the source atlas the left rectus origin references the right
    # cartilage. Only resolve this if both coordinates also agree by
    # reflection. Leave the raw annotations untouched.
    left = "Rectus abdominis muscle.ol"
    right = positions.get("Rectus abdominis muscle.or")
    if right is not None and left not in positions and right[0] == "Costal cartilage of fifth rib.r":
        for i in np.flatnonzero(np.asarray(atlas["attachment_keys"]) == left):
            point = atlas["attachment_centers"][i]
            if parents[i] == right[0] and np.linalg.norm(point - right[1] * [1., 1., -1.]) < .0001:
                positions[left] = "Costal cartilage of fifth rib.l", point
    # In this symmetric display atlas a few paired origins/insertions
    # have a marker on just one side. Reflect only for the display skin.
    for key, (bone, point) in tuple(positions.items()):
        if key[:-1] not in ("Short head of biceps brachii.o", "Pectineus muscle.e",
                            "Piriformis muscle.e", "Popliteus muscle.o"):
            continue
        if not bone.endswith((".r", ".l")):
            continue
        other = "l" if bone[-1] == "r" else "r"
        peer = bone[:-1] + other
        if peer in atlas["keys"] and key[:-1] + other not in positions:
            positions[key[:-1] + other] = peer, point * np.array([1., 1., -1.])
    return positions


def _markers(atlas):
    return {key: p for key, (_, p) in _binding_markers(atlas).items()}


def _shoulder_weights(atlas, names, starts, weights, xyz, bones, allowed):
    """Locate each cross-shoulder attachment once in the unposed atlas.

    Bone proximity alone is ambiguous here. The upper arm lies against the
    flank, while the back and chest muscles converge on the proximal humerus.
    Express all falloff distances as fractions of the atlas humeral length.
    """
    from scipy.spatial import cKDTree

    if "torso" not in bones:
        return []
    thorax = bones.index("torso")
    markers = _markers(atlas)
    contacts = {(marker.rpartition(".")[0], parent[-1]): point
                for marker, (parent, point) in _binding_markers(atlas).items()
                if parent.startswith(("Clavicle.", "Scapula."))}
    bindings = []
    for side in ("r", "l"):
        linked = np.flatnonzero(atlas["keys"] == "Humerus." + side)
        if len(linked) != 1 or "humerus_" + side not in bones:
            continue
        arm = bones.index("humerus_" + side)
        shaft = atlas["vertices"][slice(*atlas["vertex_bounds"][linked[0]])]
        if len(shaft) < 3:
            continue
        axis = np.linalg.eigh(np.cov(shaft.T))[1][:, -1]
        axis *= np.sign(axis[1])
        length = np.ptp(shaft @ axis)
        if length <= 1e-8:
            continue
        tree = cKDTree(shaft)
        for key, i in names.items():
            name, _, suffix = key.rpartition(".")
            if suffix != side:
                continue
            lo, hi = np.searchsorted(starts, [i, i + 1])
            if lo == hi or not (allowed[lo, arm] and allowed[lo, thorax]):
                continue
            part = slice(lo, hi)
            p = xyz[part]
            if re.search("biceps brachii|long head of triceps|coracobrachialis|deltoid", name.lower()):
                # Carry the arm belly with the humerus. Its proximal attachment
                # follows the torso plus the optional shoulder girdle motion.
                carrier, target = arm, thorax
                origin = markers.get(name + ".o" + side)
                if origin is None:
                    anchor = np.argmax(p @ axis)
                else:
                    anchor = np.argmin(np.linalg.norm(p - origin, axis=1))
                if "deltoid" in name:
                    # Each of the three heads has its own line to the common
                    # insertion. A single vertical axis folds the posterior head.
                    end = markers.get("Deltoid muscle.e" + side)
                    if origin is None or end is None:
                        continue
                    # The deltoid originates along a ridge. Keep the full
                    # patch against its parent, not just the marker centre.
                    parent = "Clavicle." if "Clavicular" in name else "Scapula."
                    match = np.flatnonzero(atlas["keys"] == parent + side)
                    if not len(match):
                        continue
                    surface = atlas["vertices"][slice(*atlas["vertex_bounds"][match[0]])]
                    near = cKDTree(surface).query(p)[0] <= .005
                    direction = end - p[anchor]
                    if "Scapular spinal" in name:
                        # Across the broad posterior head, grade the weights
                        # halfway between the fibre line and the arm shaft.
                        direction = direction - np.linalg.norm(direction) * axis
                    depth = (p - p[anchor]) @ direction
                    ridge = max(0., depth[near].max(initial=0.))
                    span = .92 * depth.max() - ridge
                    depth -= ridge
                else:
                    depth = (p[anchor] - p) @ axis
                    span = .30 * length if origin is not None else depth.max()
                if span <= 1e-8:
                    continue
                t = np.clip(depth / span, 0., 1.)
                influence = (1 - t)**2 * (1 + 2*t)
                if "Clavicular part of deltoid" in name:
                    # The clavicular fibres descend across the anterior
                    # humerus. Keep the belly on the arm past the head.
                    influence = influence**3
                elif "Scapular spinal part of deltoid" in name:
                    # The posterior insertion extends along the lateral
                    # shaft. Avoid drawing this band through the humerus.
                    influence = influence**1.4
            else:
                # Chest, latissimus and cuff. Some atlas markers describe the
                # scapular slip, not the humeral insertion. Use the centre of
                # the actual contact patch on the same humerus, across all
                # mesh components. This leaves the broad spinal origin free
                # of stray arm weights and keeps adjacent sheets together.
                carrier, target = thorax, arm
                distance = tree.query(p)[0]
                centre = p[distance < distance.min() + .014 * length].mean(axis=0)
                anchor = np.argmin(np.linalg.norm(p - centre, axis=1))
                distance = np.linalg.norm(p - p[anchor], axis=1)
                span = .48 if "Latissimus" in name else .42 if "pectoralis major" in name else .30
                t = np.clip((distance - .035 * length) / (span * length), 0., 1.)
                influence = (1 - t)**2 * (1 + 2*t)
                # Scapular slips and the cuff have two independent contacts.
                # The humeral support must fall to zero at the other end.
                marker = contacts.get((name, side))
                if marker is not None:
                    other = np.argmin(np.linalg.norm(p - marker, axis=1))
                    width = min(.3 * length, distance[other])
                    if width > 1.e-6:
                        influence *= _ramp(np.linalg.norm(p - p[other], axis=1) / width)
            # Keep the lumbar/pelvic and forearm contributions unchanged.
            combined = weights[part, carrier] + weights[part, target]
            weights[part, target] = combined * influence
            weights[part, carrier] = combined * (1 - influence)
            bindings.append((part, carrier, target, lo + anchor))
    return bindings


def _ramp(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3 - 2*t)


def _thigh_weights(atlas, ids, weights, xyz, bones, src):
    """Separate proximal and distal attachment zones of the thigh.

    In deep flexion a nearest-bone field may alternate between pelvis, knee
    and thigh across neighbouring triangles. A continuous progression from
    the insertion along the same femur avoids these isolated rotations.
    """
    rows = []
    marks = _markers(atlas)
    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    pelvis = bones.index("pelvis")
    for i, lo, hi in zip(ids, np.cumsum(counts) - counts, np.cumsum(counts)):
        name, side = atlas["names_en"][i], atlas["sides"][i]
        if atlas["regions"][i] != "下肢" or side not in ("r", "l"):
            continue
        n = name.lower()
        if re.search("tibialis|fibularis|soleus|digitorum longus|hallucis longus", n):
            tibia = "tibia_" + side
            if tibia in bones:
                shaft = src[tibia][:, 1]
                blend = _ramp((xyz[lo:hi, 1] - shaft.min()) / (.22 * np.ptp(shaft)))
                weights[lo:hi] *= 1 - blend[:, None]
                weights[lo:hi, bones.index(tibia)] += blend
            continue
        extensor = "vastus" in n or "rectus femoris" in n
        crosses = re.search("sartorius|gracilis|biceps femoris|semitendinosus|semimembranosus|iliotibial", n)
        short = re.search("gluteus|piriformis|gemellus|obturator|quadratus femoris|pectineus|adductor (?!hallucis)", n)
        calf = re.search("gastrocnemius|popliteus|plantaris", n)
        if not (extensor or crosses or short or calf or "tensor fasciae" in n or "iliacus" in n):
            continue
        femur = "femur_" + side
        knee = ("patella_" if extensor else "tibia_") + side
        if femur not in bones or knee not in bones or "tibia_" + side not in bones:
            continue
        f, k = bones.index(femur), bones.index(knee)
        shaft = src[femur][:, 1]
        length = np.ptp(shaft)
        if length < 1e-6:
            continue
        part = slice(lo, hi)
        p = xyz[part]
        w = weights[part]
        if "iliacus" in n:
            insertion = marks.get("Iliopsoas muscle.e" + side, p[np.argmin(p[:, 1])])
            anchor = np.argmin(np.linalg.norm(p - insertion, axis=1))
            w[:] = 0.
            w[:, pelvis] = _ramp((p[:, 1] - p[anchor, 1]) / (.42 * length))
            w[:, f] = 1 - w[:, pelvis]
            continue
        w[:] = 0
        if calf:
            origin = marks.get(name + ".o" + side, p[np.argmax(p[:, 1])])
            anchor = np.argmin(np.linalg.norm(p - origin, axis=1))
            span = .16 if "popliteus" in n else .32
            w[:, k] = _ramp((p[anchor, 1] - p[:, 1]) / (span * length))
            w[:, f] = 1 - w[:, k]
            if "plantaris" in n and "calcn_" + side in bones:
                heel = bones.index("calcn_" + side)
                w[:, heel] = 1 - _ramp((p[:, 1] - src["calcn_" + side][:, 1].mean()) / (.2 * length))
                w[:, k] -= w[:, heel]
            rows.append((part, k, f, lo + anchor))
            continue
        if extensor:
            contact = marks.get("Quadriceps femoris muscle.e" + side, src[knee].mean(0))
            anchor = np.argmin(np.linalg.norm(p - contact, axis=1))
            w[:, k] = 1 - _ramp((p[:, 1] - contact[1]) / (.36 * length))
            rows.append((part, f, k, lo + anchor))
        elif crosses:
            contact = shaft.min() - .025 * length
            w[:, k] = 1 - _ramp((p[:, 1] - contact) / (.29 * length))
            if "iliotibial" in n:
                # Use only the height of the knee landmark. The attachment
                # stays on the lateral sheet, away from the patella.
                landmark = marks.get("Patellar ligament.o" + side)
                height = contact if landmark is None else landmark[1]
                rows.append((part, f, k, lo + np.argmin(np.abs(p[:, 1] - height))))
        if "vastus" not in n and "short head" not in n:
            origin = marks.get(name + ".o" + side)
            anchor = (np.argmax(p[:, 1]) if origin is None else
                      np.argmin(np.linalg.norm(p - origin, axis=1)))
            if short:
                insertion = marks.get(name + ".e" + side)
                if insertion is None and "adductor" in n:
                    insertion = p[np.argmin(p[:, 1])]
                if insertion is None:
                    # Trochanteric attachments need a lateral component,
                    # including the short, nearly horizontal rotators.
                    insertion = marks.get("Trochanteric insertion.e" + side, p[np.argmin(p[:, 1])])
                axis = insertion - p[anchor]
                width = max(np.linalg.norm(axis), .12 * length)
                t = (p - p[anchor]) @ axis / width**2
                if "gluteus maximus" in n:
                    # The medial sacral margin continues below the iliac
                    # landmark. A single oblique line turns these fibres
                    # with the thigh in deep hip flexion.
                    medial = np.abs(p[:, 2]) / max(.001, abs(insertion[2]))
                    t -= .28 * (1 - _ramp(medial))
                if re.search("adductor|quadratus femoris|pectineus", n):
                    rows.append((part, f, pelvis, lo + anchor))
            else:
                # Anterior and lateral sheets wrap over the flexing hip.
                # Let them rotate across it. Translating their upper ends
                # alone folds the sheet at the greater trochanter.
                span = .63 if "sartorius" in n else .52 if "tensor fasciae" in n else .43
                t = (p[anchor, 1] - p[:, 1]) / (span * length)
                if not re.search("iliotibial|sartorius|tensor fasciae", n):
                    rows.append((part, f, pelvis, lo + anchor))
            w[:, pelvis] = (1 - _ramp(t)) * (1 - w[:, k])
        w[:, f] = np.maximum(1 - w[:, pelvis] - w[:, k], 0)
        if extensor:
            # Some quadriceps meshes include the continuation of the
            # patellar ligament well below the patella.
            tibia = bones.index("tibia_" + side)
            end = marks.get("Patellar ligament.e" + side, p[np.argmin(p[:, 1])])
            distal = np.argmin(np.linalg.norm(p - end, axis=1))
            w[:, tibia] = w[:, k] * (1 - _ramp((p[:, 1] - end[1]) / (.14 * length)))
            w[:, k] -= w[:, tibia]
            rows.append((part, f, tibia, lo + distal))
    return rows


def _thigh_motion(atlas, ids, bones, weights):
    """Split rotation and attachment translation after the neutral fit.

    All profiles preserve the two rigid endpoints. Only a partial weight
    changes. A rotating midsection follows the arc of a flexing joint,
    while the remaining translation keeps the belly close to its carrier.
    """
    offsets = {}
    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    pelvis = bones.index("pelvis")
    for i, lo, count in zip(ids, np.cumsum(counts) - counts, counts):
        side = atlas["sides"][i]
        if side not in ("r", "l") or atlas["regions"][i] != "下肢" or "tibia_" + side not in bones:
            continue
        name = atlas["names_en"][i].lower()
        femur, tibia = bones.index("femur_" + side), bones.index("tibia_" + side)
        w = weights[lo:lo + count]
        if "iliotibial" in name:
            # The outer sheet needs rotation at both ends of the transition.
            offsets[lo, tibia] = w[:, tibia] ** 1.5
        elif re.search("biceps femoris|semimembranosus|semitendinosus", name):
            p = w[:, pelvis]
            offsets[lo, pelvis] = p - .6 * p * (1 - p)
            # Delay biceps femoris rotation toward the shin. Applying the
            # same profile medially would push semimembranosus into the tibia.
            if "biceps femoris" in name:
                distal = w[:, tibia] ** 2
                w[:, femur] += w[:, tibia] - distal
                w[:, tibia] = distal
        elif "tensor fasciae" in name:
            p = w[:, pelvis]
            shift = .8 * p * (1 - p)
            w[:, femur] += shift
            w[:, pelvis] -= shift
        elif "gluteus maximus" in name:
            # Bring intermediate weights closer together without moving
            # either the sacral or trochanteric attachment zones.
            p = w[:, pelvis]
            middle = np.maximum(p - .1, 0) * np.maximum(.85 - p, 0)
            shift = .85 * middle * (.5 - p)
            w[:, pelvis] += shift
            w[:, femur] -= shift
    return offsets


def _calf_anchors(rows, bones, fitted, weights, supports):
    """Fit the posterior calf origins before measuring rest lengths.

    A single traction point carries translation but leaves the rest of an
    origin rotating with the shin. Use each fitted point as its own anchor
    at the femoral end. The free part can still wrap around the condyles.
    """
    anchors = {}
    rest = np.broadcast_to(np.eye(3, 4, dtype="f4"), (len(bones), 3, 4))
    for support in supports:
        # The support lists only tissues routed over this femur. Short
        # local structures outside that list retain their individual paths.
        target = support.bone
        blend = np.zeros_like(support.movable)
        for part, carrier, bone, anchor in rows:
            if bone != target or not bones[carrier].startswith("tibia_"):
                continue
            lo, hi = np.searchsorted(support.indices, [part.start, part.stop])
            if hi - lo != part.stop - part.start:
                continue
            blend[lo:hi, 0] = weights[part, target]
            anchors[part.start, target] = (part, anchor, blend[lo:hi])
        if not blend.any():
            continue
        # Apply the static part once. Re-applying the field every frame
        # would displace the newly registered footprint relative to bone.
        replace(support, movable=blend).apply(rest, fitted)
        support.movable *= 1 - blend
    return {key: fitted[anchor] + (fitted[part] - fitted[anchor]) * _ramp((w - .25) / .75)
            for key, (part, anchor, w) in anchors.items()}


def _knee_anchors(rows, bones, fitted):
    """Keep the distal footprint oriented with the shin in deep flexion.

    Translating the insertion as one point leaves its edges rotating with
    the femur. Use each fitted point at the tibial end and blend back to a
    single traction point above the patella to avoid swinging the belly.
    """
    tibial = {}
    patellar = {}
    for part, carrier, target, anchor in rows:
        if bones[carrier].startswith("femur_"):
            if bones[target].startswith("tibia_"):
                tibial[part.start] = part, target, fitted[anchor]
            elif bones[target].startswith("patella_"):
                patellar[part.start] = target, fitted[anchor]
    anchors = {}
    for start, (part, tibia, end) in tibial.items():
        points = fitted[part]
        if start in patellar:
            patella, origin = patellar[start]
            span = max(.7 * (origin[1] - end[1]), 1e-6)
            delta = points - origin
            anchors[start, patella] = origin + delta * _ramp(-delta[:, 1:2] / span)
            anchors[start, tibia] = points
        else:
            # The iliotibial tract crosses the knee without a patellar row.
            delta = points - end
            span = max(.1 * np.ptp(points[:, 1]), 1e-6)
            anchors[start, tibia] = end + delta * (1 - _ramp(delta[:, 1:2] / span))
    return anchors


def _broad_anchors(rows, bones, fitted, patches, atlas, ids, faces, owners):
    """Transport a broad insertion by local displacement across the fan.

    A single traction point leaves every fibre parallel to the carrier even
    when the opposite end rotates. Require one connected insertion spanning
    most of the tissue's principal axis. Distant isolated contacts do not
    imply a sheet. The original material weights still control sliding.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    anchors = {}
    if not patches:
        return anchors
    markers = _binding_markers(atlas)
    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    pieces = dict(zip(np.cumsum(counts)-counts, ids))
    for part, carrier, target, anchor in rows:
        i = pieces[part.start]
        if i not in patches or carrier == target:
            continue
        side = atlas["sides"][i]
        name = atlas["names_en"][i]
        origin = markers.get(name+".o"+side)
        if not origin or _frame(origin[0].removesuffix("."+side), side) != bones[target]:
            continue
        for role, bone, pins in patches[i]:
            if role != "e" or len(pins) < 3 or _frame(bone.removesuffix("."+side), side) != bones[carrier]:
                continue
            points = fitted[part]
            axis = np.linalg.eigh(np.cov(points.T))[1][:, -1]
            projection = points @ axis
            core = pins-part.start
            half = .5*np.ptp(projection)
            if half <= 0 or np.ptp(projection[core]) <= half:
                continue
            lo, hi = np.searchsorted(owners, [i, i+1])
            triangles = faces[lo:hi]-part.start
            u, v = triangles.ravel(), np.roll(triangles, 1, axis=1).ravel()
            graph = csr_matrix((np.ones(len(u), bool), (u, v)), shape=(len(points),)*2)
            _, components = connected_components(graph, directed=False)
            count, groups = connected_components(graph[core][:, core], directed=False)
            connected = components == components[anchor-part.start]
            for group in range(count):
                patch = core[groups == group]
                if connected[patch[0]] and np.ptp(projection[patch]) > half:
                    anchors[part.start, target] = np.where(connected[:, None], points, fitted[anchor])
                    break
    return anchors


def _forearm_motion(rows, weights):
    # Translate only the transition. At full humeral weight the entire
    # footprint must rotate with the arm, not about a single tendon point
    # in the pronating radius frame. Retain the distal carrier unchanged.
    offsets = {}
    for part, _, target, _ in rows:
        weight = weights[part, target]
        offsets[part.start, target] = weight * (1-weight)
    return offsets


def _forearm_weights(atlas, ids, weights, xyz, bones, src):
    """Transfer proximal flexor/extensor tendons to the epicondyles."""
    rows = []
    marks = _markers(atlas)
    counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
    for i, lo, hi in zip(ids, np.cumsum(counts) - counts, np.cumsum(counts)):
        name, side = atlas["names_en"][i], atlas["sides"][i]
        if "triceps brachii" in name or name == "Anconeus muscle":
            arm, forearm = "humerus_" + side, "ulna_" + side
            if arm not in bones or forearm not in bones:
                continue
            part = slice(lo, hi)
            p = xyz[part]
            h, u = bones.index(arm), bones.index(forearm)
            width = np.ptp(src[arm][:, 1])
            if name == "Anconeus muscle":
                origin = marks.get(name + ".o" + side)
                if origin is None:
                    continue
                anchor = np.argmin(np.linalg.norm(p - origin, axis=1))
                weights[part] = 0.
                weights[part, u] = _ramp((p[anchor, 1] - p[:, 1]) / (.19 * width))
                weights[part, h] = 1 - weights[part, u]
                rows.append((part, u, h, lo + anchor))
            else:
                tip = marks.get("Triceps brachii muscle.e" + side)
                if tip is None:
                    continue
                # Keep the long head's independent scapular attachment.
                total = weights[part, h] + weights[part, u]
                w = _ramp((p[:, 1] - tip[1]) / (.28 * width))
                weights[part, h] = total * w
                weights[part, u] = total * (1 - w)
            continue
        if name not in ("Extensor carpi radialis longus", "Extensor carpi radialis brevis",
                        "Extensor digitorum", "Extensor digiti minimi", "Flexor carpi radialis",
                        "Brachioradialis muscle"):
            continue
        humerus, radius, hand = (body + "_" + side for body in ("humerus", "radius", "hand"))
        if not {humerus, radius, hand} <= set(bones):
            continue
        common = ("Common flexor tendon" if "Flexor" in name else "Common extensor tendon")
        origin = marks.get(name + ".o" + side, marks.get(common + ".o" + side))
        if origin is None:
            continue
        part = slice(lo, hi)
        p = xyz[part]
        h, r, d = (bones.index(b) for b in (humerus, radius, hand))
        shaft = src[radius][:, 1]
        length = np.ptp(shaft)
        if length < 1e-6:
            continue
        anchor = np.argmin(np.linalg.norm(p - origin, axis=1))
        w = weights[part]
        w[:] = 0
        w[:, h] = 1 - _ramp((p[anchor, 1] - p[:, 1]) / (.48 * length))
        if "Brachioradialis" not in name:
            w[:, d] = 1 - _ramp((p[:, 1] - shaft.min() + .08 * length) / (.25 * length))
        w[:, r] = np.maximum(1 - w[:, h] - w[:, d], 0.)
        rows.append((part, r, h, lo + anchor))
    return rows


@dataclass
class _Girdle:
    """Additional thorax-relative display motion, independent of DQ skinning."""
    deltas: dict
    bindings: tuple
    anchors: dict
    turns: tuple = ()

    @staticmethod
    def _spinal_sheet(atlas, local, key, bounds, trees):
        """Balance a scapular attachment against the thoracic midline.

        A radial falloff from a single marker can drag the medial ends
        apart when the two scapulae rotate. Use both ends of the sheet
        in the source atlas, before fitting it to the subject's torso.
        """
        from scipy.spatial import cKDTree

        if bounds is None or not key.startswith("scapula_"):
            return None
        side = key[-1]
        # The atlas sagittal plane is z=0. Opposing sheets overlap by a
        # few millimetres there. They retain their original spine motion.
        medial = np.maximum(0., local[:, 2] * (1 if side == "r" else -1) - .005)
        if not np.any(medial == 0.):
            return None
        region = np.all((local >= bounds[0] - .004) & (local <= bounds[1] + .004), axis=1)
        if not region.any() or np.any(medial[region] == 0.):
            return None
        if side not in trees:
            match = np.flatnonzero(atlas["keys"] == "Scapula." + side)
            if len(match) != 1:
                return None
            i = match[0]
            vertices = atlas["vertices"]
            blade = vertices[slice(*atlas["vertex_bounds"][i])]
            faces = atlas["faces"][slice(*atlas["face_bounds"][i])]
            trees[side] = cKDTree(np.vstack((blade, vertices[faces].mean(axis=1))))
        # Verify a patch on the labelled bone. Nearby sliding tissue
        # outside the marked footprint must not become a rigid attachment.
        core = local[region][trees[side].query(local[region])[0] <= .0035]
        if len(core) < 3:
            return None
        lateral = cKDTree(core).query(local)[0]
        return _ramp(medial / (medial + lateral))

    @staticmethod
    def _turn(arm, parent):
        """Continuous relative angles and their two Rodrigues operators."""
        from scipy.spatial.transform import Rotation

        rotation = arm[:, :, :3]
        q = Rotation.from_matrix(rotation.transpose(0, 2, 1) @ parent[:, :, :3]).as_quat()
        if q[0, 3] < 0:
            q[0] *= -1
        q[1:] *= np.cumprod(np.where((q[1:] * q[:-1]).sum(1) < 0, -1, 1))[:, None]
        norm = np.linalg.norm(q[:, :3], axis=1)
        angle = 2 * np.arctan2(norm, q[:, 3])
        x, y, z = (q[:, :3] / np.maximum(norm[:, None], 1.e-9)).T
        zero = np.zeros_like(x)
        skew = np.stack((zero, -z, y, z, zero, -x, -y, x, zero), 1).reshape(-1, 3, 3)
        # A near-complete turn has no unique axis. Fade to the chord there.
        fade = 1 - _ramp((angle / np.pi - 1.1) / .5)
        first = (rotation @ skew) * fade[:, None, None]
        return angle.astype("f4"), first.astype("f4"), (first @ skew).astype("f4")

    @staticmethod
    def _back_relief(ribs, fitted, sheets):
        """Ease the posterior sheet around the subject's rib envelope at rest."""
        from scipy.spatial import ConvexHull, QhullError

        if not sheets or ribs is None or len(ribs) < 4:
            return
        try:
            planes = ConvexHull(ribs).equations
        except (QhullError, ValueError):
            return
        centre = (ribs.min(0) + ribs.max(0))[[0, 2]] * .5
        for part, support in sheets:
            points = fitted[part]
            radial = points[:, [0, 2]] - centre
            radius = np.linalg.norm(radial, axis=1)
            gap = (points @ planes[:, :3].T + planes[:, 3]).max(axis=1)
            # A convex envelope bridges gaps between ribs. Use a bounded,
            # smooth offset, never a hard projection onto that envelope.
            lift = .007 * _ramp((.016 - gap) / .024) * support
            points[:, [0, 2]] += radial * (lift / np.maximum(radius, .01))[:, None]

    @classmethod
    def prepare(cls, tracks, atlas, ids, xyz, fitted, weights, rows, *, fitter=None):
        from .lab_shoulder import shoulder_moves, shoulder_neutral

        if "rig_neutral" not in tracks:
            return None
        bones = list(tracks["rig_names"])
        torso = bones.index("torso")
        rest = shoulder_neutral(tracks)
        deltas = {key: (move - tracks["rig_moves"][:, torso]).astype("f4")
                  for key, move in shoulder_moves(tracks).items()}
        if not deltas:
            return None
        parts = {part.start: (carrier, target) for part, carrier, target, _ in rows}
        contacts = {}
        bounds = dict(zip(atlas["attachment_keys"], atlas.get("attachment_bounds", ())))
        blades = {}
        for marker, (parent, point) in _binding_markers(atlas).items():
            if not parent.startswith(("Scapula.", "Clavicle.")):
                continue
            key = parent.lower().replace(".", "_")
            if key not in rest or point[2] * (1 if key.endswith("r") else -1) < 0:
                continue
            name = marker.rpartition(".")[0]
            if name == "Pectoralis major muscle":
                name = "Clavicular head of pectoralis major muscle"
            contacts[name + "." + parent[-1]] = (key, point, bounds.get(marker))
        counts = np.diff(atlas["vertex_bounds"][ids]).ravel()
        bindings, anchors, turns, sheets = [], {}, [], []
        rotations = {}
        for i, lo, hi in zip(ids, np.cumsum(counts) - counts, np.cumsum(counts)):
            contact = contacts.get(atlas["keys"][i])
            if contact is None:
                continue
            key, point, region = contact
            part = slice(lo, hi)
            local = xyz[part]
            distance = np.linalg.norm(local - point, axis=1)
            if distance.min() > .025:
                continue
            deltoid = False
            if lo in parts and parts[lo][1] == torso:
                influence = weights[part, torso]
                if "deltoid" in atlas["names_en"][i]:
                    deltoid = True
                    anchors[lo, torso] = fitted[part]
                    arm = parts[lo][0]
                    if fitter is not None:
                        # Start at the fitted humerus, so this head receives
                        # the clavicle/scapula transform exactly once.
                        fitted[part] = fitter.segment(bones[arm], local, np.zeros_like(local))[0]
            elif lo in parts and re.search("spinatus|scapularis|Teres", atlas["names_en"][i]):
                influence = 1 - weights[part, parts[lo][1]]
            else:
                # The latissimus and clavicular pectoral slip also converge
                # on the humerus. Never displace their humeral insertions.
                width = np.clip(np.ptp(distance), .05, .15)
                influence = 1 - _ramp((distance - distance.min()) / width)
                if lo not in parts and atlas["regions"][i] == "躯干":
                    sheet = cls._spinal_sheet(atlas, local, key, region, blades)
                    if sheet is not None:
                        influence = sheet
                if lo in parts and "Latissimus" in atlas["names_en"][i]:
                    # The scapular slip does not carry the broad sheet over
                    # the spine. Keep medial fibres with the rib cage.
                    medial = abs(point[2]) - np.abs(local[:, 2])
                    influence *= 1 - _ramp((medial - .005) / .043)
                    influence *= 1 - _ramp((point[1] - local[:, 1] - .01) / .075)
                    # Follow the humeral insertion across its width, then
                    # fade its rotation to a shared translation on the back.
                    arm = parts[lo][1]
                    sheets.append((part, weights[part, torso] * (1 - influence)))
                    centre = fitted[part][np.argmax(weights[part, arm])]
                    diff = fitted[part] - centre
                    gain = .016 / np.sqrt(.016**2 + np.sum(diff**2, axis=1))
                    anchors[lo, arm] = centre + diff * gain[:, None]
                if lo in parts:
                    influence *= 1 - weights[part, parts[lo][1]]
            influence = influence[:, None].astype("f4")
            matrix = rest[key]
            fit = local @ matrix[:, :3].T + matrix[:, 3]
            fitted[part] += (fit - fitted[part]) * influence
            bindings.append((part, key, influence))
            if deltoid:
                if key not in rotations:
                    parent = tracks["rig_moves"][:, torso] + deltas[key]
                    rotations[key] = cls._turn(tracks["rig_moves"][:, arm], parent)
                radius = (fitted[part] - tracks["rig_neutral"][arm, :, 3]).astype("f4")
                if "Scapular spinal" in atlas["names_en"][i]:
                    # Wrap the distal posterior fibres around the humeral
                    # shaft. Retain only a fifth of the axial distance so
                    # they transition gently without a long swing.
                    radius[:, 1] -= .8 * np.minimum(radius[:, 1], 0.)
                turns.append((part, radius, influence, rotations[key]))
        cls._back_relief(tracks.get("rig_ribs"), fitted, sheets)
        return cls(deltas, tuple(bindings), anchors, tuple(turns))

    def apply(self, index, neutral, points):
        for part, key, influence in self.bindings:
            delta = self.deltas[key][index]
            points[part] += influence * (neutral[part] @ delta[:, :3].T + delta[:, 3])
        # Linear skinning traverses a chord through the humeral head.
        # Add only arc minus chord. Both attached ends remain unchanged.
        for part, radius, w, (angles, first, second) in self.turns:
            angle = angles[index]
            phase = angle * w
            a = np.sin(phase) - w * np.sin(angle)
            b = (1 - np.cos(phase)) - w * (1 - np.cos(angle))
            points[part] += a * (radius @ first[index].T) + b * (radius @ second[index].T)


@dataclass
class _ShoulderMotion:
    bindings: tuple
    vertices: np.ndarray
    triangles: np.ndarray
    incidence: object
    supports: tuple = ()

    @classmethod
    def prepare(cls, rows, weights, fitted, faces, girdle=None, anchors=None, offsets=None, supports=()):
        """Separate rigid carrier motion from local attachment displacement."""
        from scipy.sparse import csr_matrix

        if not rows:
            return None
        active = np.zeros(len(fitted), bool)
        for support in supports:
            active[support.indices] = True
        if girdle is not None:
            for part, _, _ in girdle.bindings:
                active[part] = True
        bindings = []
        for part, carrier, target, anchor in rows:
            influence = (offsets or {}).get((part.start, target))
            if influence is None:
                influence = weights[part, target].copy()
            # The neutral fit used both bones. During movement a second
            # rotation of the entire belly would sweep it off the limb.
            weights[part, carrier] += influence
            weights[part, target] -= influence
            active[part] = True
            patch = (anchors or {}).get((part.start, target))
            if patch is None and girdle is not None:
                patch = girdle.anchors.get((part.start, target))
            origin = (np.append(fitted[anchor], np.float32(1)) if patch is None else
                      np.column_stack((patch, np.ones(len(patch), np.float32))).astype("f4", copy=False))
            bindings.append((part, carrier, target, origin, influence[:, None]))

        # Rebuild the normals on the deformed triangles, even for a separately
        # hidden muscle. Neighbouring but distinct structures do not share them.
        vertices = np.flatnonzero(active)
        triangles = faces[active[faces[:, 0]]]
        local = np.searchsorted(vertices, triangles.ravel())
        incidence = csr_matrix((np.ones(len(local), np.float32), (local, np.repeat(np.arange(len(triangles)), 3))),
                               shape=(len(vertices), len(triangles)))
        return cls(tuple(bindings), vertices, np.ascontiguousarray(triangles.T, dtype=np.intp), incidence, supports)

    def apply(self, moves, points, normals, *, rebuild=True):
        for part, carrier, target, anchor, influence in self.bindings:
            delta = moves[target] - moves[carrier]
            shift = delta @ anchor if anchor.ndim == 1 else anchor @ delta.T
            points[part] += influence * shift
        for support in self.supports:
            support.apply(moves, points)
        if not rebuild:
            return
        # Gather one scalar component at a time to avoid a large strided
        # (faces, 3, 3) temporary for the triangle cross products.
        def edges(column):
            a, b, c = np.take(column, self.triangles)
            return b - a, c - a
        x, u = edges(points[:, 0])
        y, v = edges(points[:, 1])
        z, w = edges(points[:, 2])
        area = self.incidence @ np.column_stack((y*w - z*v, z*u - x*w, x*v - y*u))
        norm = np.sqrt(np.einsum("ij,ij->i", area, area))
        flat = norm <= 1.e-12
        if flat.any():
            area[flat] = normals[self.vertices[flat]]
            norm[flat] = 1.
        normals[self.vertices] = area / norm[:, None]


def _attachment_weights(atlas, ids, weights, xyz, bones, allowed, *, shared_insertions=False):
    # The atlas names the distal attachment of each common tendon once, but
    # its mesh is part of one or more individual heads. Apply this constraint
    # after smoothing so the small insertion patch stays with its own bone.
    heads = {
        "Triceps brachii muscle": ("Medial head of triceps brachii", "Lateral head of triceps brachii",
                                  "Long head of triceps brachii"),
        "Biceps brachii muscle": ("Long head of biceps brachii", "Short head of biceps brachii"),
    }
    names = {atlas["keys"][i]: i for i in ids}
    starts = np.repeat(ids, np.diff(atlas["vertex_bounds"][ids]).ravel())
    for key, parent, point in zip(atlas["attachment_keys"], atlas["attachment_bones"], atlas["attachment_centers"]):
        match = re.fullmatch(r"(.+)\.([oe])\d*([rl])", key)
        if not match:
            continue
        name, role, side = match.groups()
        shared = name in heads and role == "e"
        if shared != shared_insertions or (parent.endswith((".l", ".r")) and parent[-1] != side):
            continue
        if parent not in atlas["keys"]:
            continue
        bone = _frame(parent[:-2] if parent.endswith((".l", ".r")) else parent, side)
        if bone not in bones:
            continue
        j = bones.index(bone)
        for target in heads[name] if shared else (name,):
            i = names.get(target + "." + side)
            if i is None:
                continue
            lo, hi = np.searchsorted(starts, [i, i+1])
            if lo == hi or not allowed[lo, j]:
                continue
            distance = np.linalg.norm(xyz[lo:hi] - point, axis=1)
            # A head can end well proximal to the common tendon.
            if distance.min() > .018:
                continue
            patch = np.exp(-np.square(distance / .023))
            weights[lo:hi] *= 1 - patch[:, None]
            weights[lo:hi, j] += patch
    if shared_insertions:
        return _shoulder_weights(atlas, names, starts, weights, xyz, bones, allowed)


def _weights(xyz, allowed, trees, bones, stop):
    from .lab_tissue import query_workers

    # Distances in the original, unposed atlas avoid proximity to a passing limb.
    dist = np.full((len(xyz), len(bones)), np.inf, np.float32)

    def query(j):
        if stop.is_set():
            return
        indices = np.flatnonzero(allowed[:, j])
        if indices.size:
            # Each worker writes a separate column, with one serial tree query.
            dist[indices, j] = trees[bones[j]].query(xyz[indices], eps=.02)[0]

    workers = min(query_workers(len(xyz)), len(bones))
    if workers <= 1:
        for j in range(len(bones)):
            query(j)
    else:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="atlas") as pool:
            list(pool.map(query, range(len(bones))))
    if stop.is_set():
        return None
    if not np.isfinite(dist.min(axis=1)).all():
        raise ValueError("图谱中有未配对的骨段。")
    # Soft transitions over roughly the local soft tissue depth.
    weights = np.exp(-(dist - dist.min(axis=1, keepdims=True)) / .017)
    weights /= weights.sum(axis=1, keepdims=True)
    return weights


def _fit(points, target, body):
    """Atlas -> neutral ground, with separate axial and transverse scale."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    source = (lo + hi) * .5
    center = target.mean(axis=0)
    ext = target[1] - target[0]
    scale = ext / np.maximum(hi-lo, 1e-6)
    if not np.isfinite(scale).all() or np.any(ext <= 0):
        raise ValueError("骨段几何不完整。")
    matrix = np.diag(scale)
    if body.startswith(("humerus_", "radius_", "ulna_", "tibia_", "femur_")):
        # The atlas arms are abducted. Remove the atlas shaft slope before fitting
        # the neutral subject axis, preserving the cross-section of each muscle.
        y = (points[:, 1] - lo[1]) / (hi[1] - lo[1])
        shaft = points[(y > .18) & (y < .82)]
        slope = np.polyfit(shaft[:, 1], shaft[:, (0, 2)], 1)[0]
        radial = np.clip(scale[1], .7, 1.35)
        matrix[0, 0] = matrix[2, 2] = radial
        matrix[[0, 2], 1] = -slope * radial
        if body.startswith(("tibia_", "femur_")):
            matrix[2, 1] *= .45
    elif body.startswith("lumbar"):
        matrix = np.eye(3) * np.median(np.clip(scale, .8, 1.25))
    elif body == "torso":
        # Atlas and model have different rib cage proportions. Preserve a
        # continuous enclosing surface across the lower ribs.
        matrix = np.diag(np.clip(scale, .84, 1.2))
    else:
        matrix = np.diag(np.clip(scale, .7, 1.4))
    return matrix, center - matrix @ source


def _shared_frames(tracks):
    """Reuse the fitted articular centres when the detailed skeleton is available."""
    if "bone_joint_centers" not in tracks or "bone_joint_names" not in tracks:
        return {}
    from .lab_bone_atlas import _registrations
    try:
        return {body: (key, fit) for key, (body, fit) in _registrations(tracks).items()}
    except (KeyError, ValueError, TypeError, OSError, EOFError, BadZipFile, IndexError, np.linalg.LinAlgError):
        return {}


def _rib_cage(atlas):
    ids = [i for i in np.flatnonzero(atlas["kinds"] == "bone")
           if atlas["names_en"][i].endswith(("rib", "sternum", "Scapula", "Clavicle", "Xiphoid process"))]
    return np.concatenate([atlas["vertices"][slice(*atlas["vertex_bounds"][i])] for i in ids])


class _NeutralFit:
    """The same neutral-space mapping for an attachment and its parent mesh."""
    def __init__(self, tracks, atlas, src):
        from .lab_shoulder import shoulder_neutral
        self.tracks = tracks
        self.shared = _shared_frames(tracks)
        self.shoulder = shoulder_neutral(tracks) if "rig_neutral" in tracks else {}
        self.source = {**src, "torso": _rib_cage(atlas)}
        self.bounds = dict(zip(tracks["rig_names"], tracks["rig_bounds"]))
        self.chest = tracks.get("rig_chest", ())
        self.atlas = atlas
        self.parents = {atlas["keys"][i]: _frame(atlas["names_en"][i], atlas["sides"][i])
                        for i in np.flatnonzero(atlas["kinds"] == "bone")}
        for parent in atlas["attachment_bones"]:
            if parent.startswith("Costal cartilage of "):
                self.parents[parent] = "torso"
        self.fits = {}
        self.relief = None

    def segment(self, body, xyz, normal):
        if body in self.shared:
            from .lab_bone_atlas import _fit_surface
            key, fit = self.shared[body]
            points, _, axes = _fit_surface(key, (xyz, None, normal), fit, model=self.tracks)
            return points, axes
        if body not in self.fits:
            self.fits[body] = _fit(self.source[body], self.bounds[body], body)
        mat, offset = self.fits[body]
        points = xyz @ mat.T + offset
        if body == "torso":
            if self.relief is None:
                self.relief = _rib_support(self.source[body] @ mat.T + offset, self.chest)
            if self.relief:
                _thoracic_relief(points, *self.relief)
        return points, normal @ np.linalg.inv(mat)

    def __call__(self, bone, xyz):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.ndim not in (1, 2) or xyz.shape[-1] != 3:
            raise ValueError("附着点必须为三维坐标。")
        if not xyz.size:
            return xyz.copy()
        key = bone.lower().replace(".", "_")
        if key in self.shoulder:
            fit = self.shoulder[key]
            return xyz @ fit[:, :3].T + fit[:, 3]
        points = xyz.reshape(-1, 3)
        mapped, _ = self.segment(self.parents[bone], points, np.zeros_like(points))
        return mapped.reshape(xyz.shape)

    def abdominal_wall(self, names, counts, xyz, normal, fitted, directions):
        from .lab_abdominal import costal_fit

        # A broad sheet spans the iliac crest and the costal margin. Its
        # neutral outline cannot be set by the nearest individual vertebra.
        wall = np.isin(names, ("Rectus abdominis muscle", "External abdominal oblique muscle",
                               "Internal abdominal oblique muscle", "Transversus abdominis muscle", "Linea alba"))
        idx = np.flatnonzero(np.repeat(wall, counts))
        if not len(idx):
            return
        pelvis, ribs = self.source["pelvis"], self.source["torso"]
        lo = pelvis[:, 1].max() - .2 * np.ptp(pelvis[:, 1])
        hi = ribs[:, 1].min() + .2 * np.ptp(ribs[:, 1])
        t = _ramp((xyz[idx, 1:2] - lo) / (hi - lo))
        p, v = self.segment("pelvis", xyz[idx], normal[idx])
        q, u = self.segment("torso", xyz[idx], normal[idx])
        wall_fit = costal_fit(self.atlas, self.tracks.get("rig_ribs"), self.fits.get("torso"),
                              np.repeat(names, counts)[idx], xyz[idx], p, t, q)
        fitted[idx] = p + t * (q - p) if wall_fit is None else wall_fit
        directions[idx] = v + t * (u - v)


def make_fitter(tracks, atlas=None):
    """Return fit(atlas_bone_key, xyz) mapping metre coordinates to neutral ground."""
    if atlas is None:
        with np.load(ATLAS, allow_pickle=False) as package:
            atlas = dict(package)
    return _NeutralFit(tracks, atlas, _source_bones(atlas))


def _rib_support(reference, target):
    """Construct the costal margin once for all muscles and attachments."""
    from scipy.ndimage import gaussian_filter
    if not len(target):
        return ()
    low, high = target[:, 1].min(), target[:, 1].max()
    span = high - low
    if not span > 0.:
        return ()
    center = (target.min(0) + target.max(0))[[0, 2]] * .5
    angles = np.arange(64) * np.pi / 32
    axes = np.stack((np.cos(angles), np.sin(angles)))

    def support(points):
        values = []
        horizontal = (points[:, [0, 2]] - center) @ axes
        for y in np.linspace(low, high, 36):
            near = np.abs(points[:, 1] - y) < span * .05
            if not near.any():
                return None
            values.append(horizontal[near].max(0))
        return gaussian_filter(values, (1.7, 2), mode=("nearest", "wrap"))

    src, dst = support(reference), support(target)
    if src is None or dst is None:
        return ()
    return low, span, center, src, dst


def _thoracic_relief(xyz, low, span, center, src, dst):
    """Transfer local rib-cage support. A single bounding box misses the lower costal margin."""
    from scipy.ndimage import map_coordinates
    rel = xyz[:, [0, 2]] - center
    radius = np.linalg.norm(rel, axis=1)
    y = (xyz[:, 1] - low) / span
    theta = np.arctan2(rel[:, 1], rel[:, 0]) * (32 / np.pi)
    # Interpolate periodic angle, with a smooth taper through the abdominal wall.
    sample = (y.clip(0, 1) * 35, theta % 64 + 1)
    def interp(field):
        return map_coordinates(np.pad(field, ((0, 0), (1, 1)), mode="wrap"), sample, order=1)
    delta = np.clip(interp(dst - src), 0, .1 * span)
    depth = np.clip(radius / np.maximum(interp(src), .02), 0, 1)
    taper = np.clip(1 + 4*y, 0, 1) * np.clip(1 + 7*(1-y), 0, 1)
    xyz[:, [0, 2]] += rel * (delta * taper * depth ** 2 / np.maximum(radius, .01))[:, None]


def _quaternions(moves, bones):
    """Dual quaternions, with consistent signs through the skeletal tree and over time."""
    from scipy.spatial.transform import Rotation
    rot = moves[:, :, :, :3].reshape(-1, 3, 3)
    q = Rotation.from_matrix(rot).as_quat().reshape(*moves.shape[:2], 4)
    signs = np.where((q[1:] * q[:-1]).sum(axis=-1) < 0., -1., 1.)
    q[1:] *= signs.cumprod(axis=0)[:, :, None]
    links = {"ulna": "humerus", "radius": "ulna", "hand": "radius", "tibia": "femur",
             "patella": "femur", "talus": "tibia", "calcn": "talus", "toes": "calcn"}
    for name in ("torso", "head", "sacrum", *(f"lumbar{i}" for i in range(1,6)),
                 *(b + s for s in ("_r", "_l") for b in ("humerus", "femur", *links))):
        if name not in bones:
            continue
        base, _, side = name.partition("_")
        parent = (links[base]+"_"+side if base in links else
                  "torso" if base in ("head", "humerus") else "pelvis")
        if parent not in bones:
            continue
        j, k = bones.index(name), bones.index(parent)
        if (q[0, j] @ q[0, k]) < 0:
            q[:, j] *= -1
    t = moves[:, :, :, 3] * .5
    v, w = q[:, :, :3], q[:, :, 3:]
    return np.concatenate((q, w*t + np.cross(t, v), -(t*v).sum(axis=2, keepdims=True)), axis=2).astype("f4")


def _operators(weights):
    from scipy.sparse import csr_matrix
    weights[weights < .002] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    return csr_matrix(weights)


def _pose(q, xyz, normals):
    """Apply the normalized blended rigid transform without collapsing bent joints."""
    # Keep the temporary quaternion products local. Each vertex is independent,
    # so tiling preserves the original floating point operations and ordering.
    block = 8192
    if len(q) <= block:
        return _pose_block(q, xyz, normals)
    points = np.empty_like(xyz, order="C")
    directions = np.empty_like(normals, order="C")
    for start in range(0, len(q), block):
        section = slice(start, start + block)
        points[section], directions[section] = _pose_block(q[section], xyz[section], normals[section])
    return points, directions


def _pose_block(q, xyz, normals):
    x, y, z, w, a, b, c, d = np.ascontiguousarray(q.T)
    scale = 2 / np.maximum(x*x+y*y+z*z+w*w, 1e-8)
    xx, yy, zz, xy, xz, yz = x*x, y*y, z*z, x*y, x*z, y*z
    wx, wy, wz = w*x, w*y, w*z
    def rotate(array):
        u, v, r = array.T
        result = np.empty_like(array, order="C")
        result[:, 0] = u + scale * (-(yy+zz)*u + (xy-wz)*v + (xz+wy)*r)
        result[:, 1] = v + scale * ((xy+wz)*u - (xx+zz)*v + (yz-wx)*r)
        result[:, 2] = r + scale * ((xz-wy)*u + (yz+wx)*v - (xx+yy)*r)
        return result
    points = rotate(xyz)
    points[:, 0] += scale * (w*a - d*x + y*c - z*b)
    points[:, 1] += scale * (w*b - d*y + z*a - x*c)
    points[:, 2] += scale * (w*c - d*z + x*b - y*a)
    return points, rotate(normals)


@dataclass
class Skin:
    atlas: dict
    tracks: dict
    weights: object
    transforms: np.ndarray
    directions: np.ndarray
    neutral: np.ndarray
    owners: np.ndarray
    faces: np.ndarray
    tendon: np.ndarray
    shoulders: _ShoulderMotion | None = None
    girdle: _Girdle | None = None
    upper: object | None = None
    abdominal: object | None = None
    controls: object | None = None
    footprints: object | None = None
    limb_patches: dict | None = None

    def predict(self, index, shoulder=True):
        from .lab_kernel import blend, pose
        q = blend(self.weights, self.transforms[index])
        points, normals = pose(q, self.neutral, self.directions) or _pose(q, self.neutral, self.directions)
        if shoulder and self.girdle is not None:
            self.girdle.apply(index, self.neutral, points)
        if self.shoulders is not None:
            self.shoulders.apply(self.tracks["rig_moves"][index], points, normals,
                                 rebuild=self.controls is None)
        if shoulder and self.upper is not None:
            self.upper.apply(index, points, normals)
        if self.footprints is not None:
            self.footprints.apply(self.tracks["rig_moves"][index], points)
        return points, normals

    def pose(self, index, shoulder=True):
        points, normals = self.predict(index, shoulder)
        if self.controls is not None:
            self.controls.apply(self, index, points, normals, shoulder)
        if self.abdominal is not None:
            self.abdominal.apply(points, normals)
        return points, normals

    def indices(self, keys, bellies, tendons, focus=""):
        mask = np.isin(self.atlas["keys"], tuple(keys))[self.owners]
        if not mask.any():
            return ()
        highlighted = (self.atlas["keys"] == focus)[self.owners] & mask
        groups = []
        for active in ([False, True] if highlighted.any() else [False]):
            for tendon, visible in ((False, bellies), (True, tendons)):
                if visible:
                    sub = mask & (highlighted == active) & (self.tendon == tendon)
                    if sub.any():
                        groups.append((tendon, active, self.faces[sub], self.owners[sub]))
        return tuple(groups)


def register(tracks, stop, path=ATLAS, *, defer=False, rig=None):
    """Build a disposable skin for one trial. No file is written to the project."""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix, diags
    from .lab_femur import femur_relief
    if tracks is None or stop.is_set() or not available(tracks):
        return None
    with np.load(path, allow_pickle=False) as package:
        atlas = dict(package)
    bones = list(tracks["rig_names"])
    src = _source_bones(atlas)
    if not set(bones) <= set(src) or not {"pelvis", "torso", "head", "femur_r", "femur_l"} <= set(bones):
        return None
    ids = np.flatnonzero(atlas["kinds"] != "bone")
    starts = atlas["vertex_bounds"][ids]
    vert = np.concatenate([np.arange(a, b) for a, b in starts])
    face_ids = np.concatenate([np.arange(a, b) for a, b in atlas["face_bounds"][ids]])
    owners = np.repeat(ids, np.diff(atlas["face_bounds"][ids]).ravel())
    inv = np.full(len(atlas["vertices"]), -1, np.int32)
    inv[vert] = np.arange(len(vert))
    faces = inv[atlas["faces"][face_ids]]
    if faces.min() < 0:
        raise ValueError("解剖网格索引无效。")
    xyz, normal = atlas["vertices"][vert], atlas["normals"][vert]
    valid = [name in _candidates(atlas["names_en"][i], atlas["regions"][i], atlas["sides"][i])
             for i in ids for name in bones]
    allowed = np.repeat(np.reshape(valid, (len(ids), len(bones))), np.diff(starts).ravel(), axis=0)
    trees = {name: cKDTree(src[name]) for name in bones}
    weights = _weights(xyz, allowed, trees, bones, stop)
    if weights is None:
        return None
    _attachment_weights(atlas, ids, weights, xyz, bones, allowed)
    # Smooth on connected triangles only. Adjacent muscles may slide independently.
    i, j = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    adj = coo_matrix((np.ones(len(i), np.float32), (i, j)), shape=(len(xyz),)*2).tocsr()
    adj += adj.T
    adj = diags(1/np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1)) @ adj
    for _ in range(5):
        weights = .55 * weights + .45 * (adj @ weights)
    rows = _attachment_weights(atlas, ids, weights, xyz, bones, allowed, shared_insertions=True)
    rows.extend(_thigh_weights(atlas, ids, weights, xyz, bones, src))
    forearm = _forearm_weights(atlas, ids, weights, xyz, bones, src)
    rows.extend(forearm)
    fitted = np.zeros_like(xyz)
    directions = np.zeros_like(normal)
    fit = _NeutralFit(tracks, atlas, src)
    from .lab_tissue import limb_patches
    patches = limb_patches(atlas, ids, xyz, weights, bones) if fit.shared else {}
    for j, body in enumerate(bones):
        idx = np.flatnonzero(weights[:, j])
        if not len(idx):
            continue
        w = weights[idx, j, None]
        points, axes = fit.segment(body, xyz[idx], normal[idx])
        fitted[idx] += points * w
        directions[idx] += axes * w
    fit.abdominal_wall(atlas["names_en"][ids], np.diff(starts).ravel(), xyz, normal, fitted, directions)
    if rig is not None:
        from .lab_foot import register_feet
        from .lab_spine import register_spine
        register_feet(rig, tracks, atlas, ids, xyz, fitted, weights, bones, patches)
        register_spine(rig, tracks, atlas, ids, xyz, fitted, directions, faces, owners, weights=weights)
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    transforms = _quaternions(tracks["rig_moves"], bones)
    girdle = _Girdle.prepare(tracks, atlas, ids, xyz, fitted, weights, rows, fitter=fit)
    from .lab_neck import register as register_neck
    register_neck(fit, atlas, ids, xyz, fitted, weights, bones, girdle)
    anchors = _broad_anchors(rows, bones, fitted, patches, atlas, ids, faces, owners)
    anchors.update(_knee_anchors(rows, bones, fitted))
    offsets = _thigh_motion(atlas, ids, bones, weights)
    offsets.update(_forearm_motion(forearm, weights))
    supports = femur_relief(fit, atlas, ids, bones, weights)
    anchors.update(_calf_anchors(rows, bones, fitted, weights, supports))
    binding = weights.copy()
    shoulders = _ShoulderMotion.prepare(rows, weights, fitted, faces, girdle, anchors, offsets, supports)
    skin = Skin(atlas, tracks, _operators(weights), transforms, directions, fitted, owners, faces,
                atlas["face_tendon"][face_ids], shoulders, girdle, limb_patches=patches)
    from . import lab_abdominal, lab_upper_routes, lab_deform
    skin.abdominal = lab_abdominal.prepare(skin)
    skin.upper = lab_upper_routes.prepare(skin, stop)
    skin.controls = lab_deform.prepare(skin, ids, xyz, binding, bones, stop, defer)
    return None if stop.is_set() else skin
