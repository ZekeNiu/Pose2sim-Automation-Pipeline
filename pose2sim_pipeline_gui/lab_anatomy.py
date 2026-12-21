"""Read the model's dynamic paths and lengths independently of the atlas.

The OpenSim worker supplies paths in ground coordinates (metres) and
a distinct length in mm per muscle–tendon unit, never per atlas surface.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import dist, isfinite
from pathlib import Path

import numpy as np


_VERSION = "pose2sim-geometry-path/1"
# Numerical agreement between two representations of the *same* point
# in metres. This is an internal consistency check, not a clinical tolerance.
_STATION_ATOL = 1e-8

# One atlas surface can identify a family of model paths. This table
# describes identity only. It never divides the surface into territories.
_LOWER = {
    "股直肌": ("Rectus femoris muscle", "recfem"),
    "股外侧肌": ("Vastus lateralis muscle", "vaslat"),
    "股内侧肌": ("Vastus medialis muscle", "vasmed"),
    "股中间肌": ("Vastus intermedius muscle", "vasint"),
    "臀中肌": ("Gluteus medius muscle", "glmed1 glmed2 glmed3"),
    "臀大肌": ("Gluteus maximus muscle", "glmax1 glmax2 glmax3"),
    "臀小肌": ("Gluteus minimus muscle", "glmin1 glmin2 glmin3"),
    "短收肌": ("Adductor brevis", "addbrev"),
    "长收肌": ("Adductor longus", "addlong"),
    "大收肌": ("Adductor magnus", "addmagProx addmagMid addmagDist addmagIsch"),
    "股二头肌长头": ("Long head of biceps femoris", "bflh"),
    "股二头肌短头": ("Short head of biceps femoris", "bfsh"),
    "股薄肌": ("Gracilis muscle", "grac"),
    "髂肌": ("Iliacus muscle", "iliacus"),
    "腰大肌": ("Psoas major", "psoas"),
    "梨状肌": ("Piriformis muscle", "piri"),
    "缝匠肌": ("Sartorius muscle", "sart"),
    "半膜肌": ("Semimembranosus muscle", "semimem"),
    "半腱肌": ("Semitendinosus muscle", "semiten"),
    "阔筋膜张肌": ("Tensor fasciae latae", "tfl"),
    "腓肠肌外侧头": ("Lateral head of gastrocnemius", "gaslat"),
    "腓肠肌内侧头": ("Medial head of gastrocnemius", "gasmed"),
    "比目鱼肌": ("Soleus muscle", "soleus"),
    "胫骨前肌": ("Tibialis anterior muscle", "tibant"),
    "胫骨后肌": ("Tibialis posterior muscle", "tibpost"),
    "腓骨长肌": ("Fibularis longus muscle", "perlong"),
    "腓骨短肌": ("Fibularis brevis muscle", "perbrev"),
    "趾长伸肌": ("Extensor digitorum longus", "edl"),
    "拇趾长伸肌": ("Extensor hallucis longus", "ehl"),
    "趾长屈肌": ("Flexor digitorum longus", "fdl"),
    "拇趾长屈肌": ("Flexor hallucis longus", "fhl"),
}

_ELBOW = {
    "肱肌": ("Brachialis muscle", "BRA"),
    "肱三头肌外侧头": ("Lateral head of triceps brachii", "TRIlat"),
    "肱三头肌内侧头": ("Medial head of triceps brachii", "TRImed"),
}

TRACK_GROUPS = {
    **{name: group for group, (name, _) in _LOWER.items()},
    **{name: group for group, (name, _) in _ELBOW.items()},
    "Rectus abdominis muscle": "腹直肌",
    "External abdominal oblique muscle": "腹外斜肌",
    "Internal abdominal oblique muscle": "腹内斜肌",
    "Latissimus dorsi muscle": "背阔肌",
    "Quadratus lumborum muscle": "腰方肌",
    "Multifidus lumborum muscle": "腰多裂肌",
    "Iliocostalis lumborum muscle": "腰髂肋肌",
    "Longissimus thoracis muscle": "胸最长肌",
}


@dataclass(frozen=True)
class Unit:
    key: str
    label: str
    group: str
    region: str
    side: str
    attachments: tuple[str, str]


def _units():
    # Names and attachments in Pose2Sim's Model_Pose2Sim_muscles_flex.osim.
    for side, prefix in (("r", "右"), ("l", "左")):
        femur, tibia, arm, heel, toes = (f"{name}_{side}" for name in ("femur", "tibia", "humerus", "calcn", "toes"))

        def unit(name, group, suffix, parents):
            region = "下肢" if group in _LOWER and not name.startswith("Ps_") else "躯干"
            label = prefix + group + (f" · {suffix}" if suffix else "")
            return Unit(name + "_" + side, label, group, region, side, parents)

        for group, (_, names) in _LOWER.items():
            for i, name in enumerate(names.split(), 1):
                if name in ("vasint", "vasmed", "vaslat", "bfsh"):
                    parents = (femur, tibia)
                elif name in ("gasmed", "gaslat"):
                    parents = (femur, heel)
                elif name in ("soleus", "tibant", "tibpost", "perlong", "perbrev"):
                    parents = (tibia, heel)
                elif name in ("edl", "ehl", "fdl", "fhl"):
                    parents = (tibia, toes)
                elif name in ("recfem", "bflh", "grac", "sart", "semimem", "semiten", "tfl"):
                    parents = ("pelvis", tibia)
                else:
                    parents = ("pelvis", femur)
                suffix = f"束 {i}" if " " in names else ""
                # Rajagopal et al., 2016, PDF pp. 6 and 18. The three
                # gluteal muscles do not share one anatomical numbering axis.
                if name.startswith(("glmed", "glmin")):
                    suffix = ("前束", "中束", "后束")[i - 1]
                elif name.startswith("glmax"):
                    suffix = ("上束", "中束", "下束")[i - 1]
                elif name.startswith("addmag"):
                    suffix = ("近端", "中段", "远端", "坐骨部")[i - 1]
                if name == "psoas":
                    suffix = "髋段"
                yield unit(name, group, suffix, parents)

        # Distinct lumbar and hip model paths share a psoas surface. They
        # do not form one continuous model unit. Never sum these lengths.
        for i in range(1, 6):
            parents = (f"lumbar{i}", "pelvis")
            yield unit(f"Ps_L{i}_TP", "腰大肌", f"L{i} 横突", parents)
            if i in (1, 5):
                yield unit(f"Ps_L{i}_VB", "腰大肌", f"L{i} 椎体", parents)
            if i < 5:
                yield unit(f"Ps_L{i}_L{i+1}_IVD", "腰大肌", f"L{i}–L{i+1} 椎间盘", parents)

        for sector, levels in ((1, [3]), (2, [4, 3, 2]), (3, [1, 2, 3])):
            for level in levels:
                parents = ("pelvis", f"lumbar{level}")
                yield unit(f"QL_post_I_{sector}_L{level}", "腰方肌", f"后部 {sector} 至 L{level}",
                           parents[::-1] if sector == 3 else parents)
        for level, part in ((3, 3), (3, 2), (3, 1), (2, 1), (4, 3)):
            yield unit(f"QL_mid_L{level}_12_{part}", "腰方肌", f"中部 L{level} 第 {part} 束", ("torso", f"lumbar{level}"))
        for i, code in enumerate(("2_T12", "3_T12", "2_12_1", "3_12_1", "3_12_2", "3_12_3"), 1):
            yield unit("QL_ant_I_" + code, "腰方肌", f"前部第 {i} 束", ("pelvis", "torso"))
        for level, sources in enumerate((
            ("lumbar4", "lumbar5", "sacrum", "pelvis", "lumbar3"),
            ("lumbar5", "sacrum", "pelvis", "pelvis", "lumbar4"),
            ("sacrum", "pelvis", "pelvis", "pelvis", "lumbar5"),
            ("sacrum", "sacrum", "pelvis", "pelvis", "sacrum"),
            ("sacrum", "sacrum", "sacrum", "sacrum", "pelvis"),
        ), 1):
            for i, (suffix, source) in enumerate(zip(("s", "t_1", "t_2", "t_3", "_laminar"), sources), 1):
                part = "椎板束" if suffix == "_laminar" else f"第 {i} 束"
                yield unit(f"MF_m{level}{suffix}", "腰多裂肌", f"L{level} {part}", (source, f"lumbar{level}"))

        # IL and LT use both lumbar and thoracic fascicles (Christophy et al.).
        for i in range(1, 5):
            yield unit(f"IL_L{i}", "腰髂肋肌", f"L{i}", ("pelvis", f"lumbar{i}"))
        for i in range(5, 13):
            yield unit(f"IL_R{i}", "腰髂肋肌", f"第 {i} 肋", ("pelvis", "torso"))
        for i in range(1, 6):
            yield unit(f"LTpL_L{i}", "胸最长肌", f"L{i}", ("pelvis" if i < 5 else "sacrum", f"lumbar{i}"))
        for i in range(1, 13):
            source = f"lumbar{min(i, 4)}" if i <= 5 else ("lumbar5" if i == 6 else "sacrum")
            yield unit(f"LTpT_T{i}", "胸最长肌", f"T{i}", (source, "torso"))
            if i >= 4:
                yield unit(f"LTpT_R{i}", "胸最长肌", f"第 {i} 肋", (source, "torso"))

        yield unit("rect_abd", "腹直肌", "", ("pelvis", "torso"))
        for code, group in (("EO", "腹外斜肌"), ("IO", "腹内斜肌")):
            for i in range(1, 7):
                if code == "EO":
                    parents = ("Abdomen", "torso") if i == 1 else ("torso", "Abdomen" if i <= 4 else "pelvis")
                    part = "躯干–腹部" if i <= 4 else "躯干–骨盆"
                else:
                    parents = ("Abdomen" if i <= 3 else "torso", "pelvis")
                    part = "腹部–骨盆" if i <= 3 else "躯干–骨盆"
                yield unit(f"{code}{i}", group, f"{part} 第 {i} 束", parents)
        for i in range(7, 13):
            yield unit(f"LD_T{i}", "背阔肌", f"T{i}", (arm, "torso"))
        for i in range(1, 6):
            yield unit(f"LD_L{i}", "背阔肌", f"L{i}", (f"lumbar{i}", arm))
        for i in (11, 12):
            yield unit(f"LD_R{i}", "背阔肌", f"第 {i} 肋", (arm, "torso"))
        yield unit("LD_Il", "背阔肌", "髂部", ("pelvis", arm))


_UNITS = {item.key: item for item in _units()}
# Auxiliary paths are collected independently from the primary muscles.
_ALL_UNITS = dict(_UNITS)
for _side, _prefix in (("r", "右"), ("l", "左")):
    for _group, (_, _code) in _ELBOW.items():
        _key = f"ext_{_code}_{_side}"
        _ALL_UNITS[_key] = Unit(_key, _prefix + _group, _group, "上肢", _side,
                                (f"humerus_{_side}", f"ulna_{_side}"))


def group_units(group, side):
    """All expected model units, even when a recording lacks some of them."""
    return tuple(unit for unit in _ALL_UNITS.values() if unit.group == group and unit.side == side)


def _required(unit):
    # The worker assigns coordinates independently (enforceConstraints=False).
    # A missing column could otherwise silently inject the model's default pose.
    if unit.region == "下肢":
        required = set()
        start, end = unit.attachments
        if start == "pelvis":
            required.update(f"{name}_{unit.side}" for name in ("hip_flexion", "hip_adduction", "hip_rotation"))
        if start in ("pelvis", f"femur_{unit.side}") and not end.startswith("femur"):
            required.update((f"knee_angle_{unit.side}", f"knee_angle_{unit.side}_beta"))
        if end.startswith(("calcn", "toes")):
            required.update((f"ankle_angle_{unit.side}", f"subtalar_angle_{unit.side}"))
        if end.startswith("toes"):
            required.add(f"mtp_angle_{unit.side}")
        return required
    required = {
        f"{segment}_{rotation}"
        for segment in ("L5_S1", "L4_L5", "L3_L4", "L2_L3", "L1_L2", "L1_T12")
        for rotation in ("Flex_Ext", "Lat_Bending", "axial_rotation")
    }
    if "Abdomen" in unit.attachments:
        required.update(("Abs_r1", "Abs_r2", "Abs_r3", "Abs_t1", "Abs_t2"))
    if unit.group == "背阔肌":
        required.update(f"arm_{rotation}_{unit.side}" for rotation in ("flex", "add", "rot"))
    return required


def _xyz(vec):
    return vec.get(0), vec.get(1), vec.get(2)


def neutral_state(model, state, osim):
    """Explicit anatomical pose of the Pose2Sim flexible-spine model.

    For this model pro_sup=0 puts the palms forward. The arm defaults
    instead abduct the shoulders and turn the palms downward. Other joint
    conventions need their own checked reference before enabling the scale.
    """
    expected = {
        "pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz",
        "neck_flexion", "neck_bending", "neck_rotation", "Abs_r1", "Abs_r2", "Abs_r3", "Abs_t1", "Abs_t2",
        *(f"{segment}_{rotation}"
          for segment in ("L5_S1", "L4_L5", "L3_L4", "L2_L3", "L1_L2", "L1_T12")
          for rotation in ("Flex_Ext", "Lat_Bending", "axial_rotation")),
    }
    for side in ("r", "l"):
        expected.add(f"knee_angle_{side}_beta")
        expected.update(f"{name}_{side}" for name in (
            "hip_flexion", "hip_adduction", "hip_rotation", "knee_angle", "ankle_angle", "subtalar_angle",
            "mtp_angle", "arm_flex", "arm_add", "arm_rot", "elbow_flex", "pro_sup", "wrist_flex", "wrist_dev",
        ))
    try:
        coordinates = model.getCoordinateSet()
        if {c.getName() for c in coordinates} != expected:
            return None
        rest = osim.State(state)
        rest.setTime(0.0)
        for coord in coordinates:
            # Translation only places the reference in ground, in metres.
            target = 0.94 if coord.getName() == "pelvis_ty" else 0.0
            if not coord.getLocked(rest):
                coord.setValue(rest, target, False)
            if not abs(coord.getValue(rest) - target) < 1e-10:
                return None
        model.realizePosition(rest)
        errors = rest.getQErr()
        if any(not abs(errors.get(i)) < 1e-9 for i in range(errors.size())):
            return None
        # Confirm the reference axes, including hand +X anterior, before
        # transferring a ground-space path onto the neutral atlas.
        for name in ("pelvis", "torso", "hand_r", "hand_l", "femur_r", "femur_l", "calcn_r", "calcn_l"):
            rotation = model.getBodySet().get(name).getTransformInGround(rest).R()
            if any(not rotation.get(i, i) > .999 for i in range(3)):
                return None
        return rest
    except (RuntimeError, ValueError, AttributeError, IndexError):
        return None


def _ground_path(osim, state, geometry):
    """Preserve tangencies, including wrap arcs with only a single sample.

    OpenSim 4.5.2, GeometryPath.cpp, generateDecorations(): surface stations
    are in the PathWrapPoint parent frame. On some cylinders getWrapPath()
    does not include the final tangent. Never use this polyline for length.
    """
    current = geometry.getCurrentPath(state)
    points = []
    disagreement = 0.0
    for i in range(current.getSize()):
        point = current.get(i)
        if point.getConcreteClassName() == "PathWrapPoint":
            wrap = osim.PathWrapPoint.safeDownCast(point)
            arc = wrap.getWrapPath(state)
            # With multiple wraps the cached ground point can differ from
            # the final local tangent (e.g. medial gastrocnemius). Transform
            # both tangent and arc in the same final parent frame.
            transform = wrap.getParentFrame().findStationLocationInGround
            station = _xyz(transform(state, wrap.getLocation(state)))
            cached = _xyz(point.getLocationInGround(state))
            mismatch = dist(cached, station)
            disagreement = max(disagreement, mismatch) if isfinite(mismatch) else float("inf")
            if arc.getSize():
                samples = [_xyz(transform(state, arc.get(j))) for j in range(arc.getSize())]
                # Only tangencies can be duplicated at the junction. Keep
                # the full resolution of OpenSim's interior arc samples.
                if points and dist(points[-1], samples[0]) <= 1e-6:
                    samples.pop(0)
                if samples and dist(samples[-1], station) <= 1e-6:
                    samples.pop()
                points.extend(samples)
        else:
            station = _xyz(point.getLocationInGround(state))
        points.append(station)
    path = np.asarray(points, dtype=np.float32)
    if len(path) < 2 or not np.isfinite(path).all():
        return None, disagreement
    return path, disagreement


class AnatomyRecorder:
    """Collect optional paths after realizePosition, without touching coordinates."""

    def __init__(self, model, count, *, mot_path=None, coordinates=None):
        self._tracks = []
        self._disagreement = {}
        self._neutral = {}
        muscles = model.getMuscles()
        if not muscles.getSize():
            return
        import opensim as osim

        self._osim = osim
        self._source = [osim.GetVersion()]
        if mot_path is not None:
            for source in (model.getInputFileName(), mot_path):
                self._source.append(sha256(Path(source).read_bytes()).hexdigest())
        fields = set(coordinates) if coordinates is not None else None
        rest = neutral_state(model, model.getWorkingState(), osim)
        for key, unit in _UNITS.items():
            if not muscles.contains(key) or (fields is not None and not _required(unit) <= fields):
                continue
            try:
                muscle = muscles.get(key)
                geometry = muscle.getGeometryPath()
                points = geometry.getPathPointSet()
                if points.getSize() < 2:
                    continue
                parents = tuple(points.get(i).getParentFrame().getName() for i in (0, points.getSize() - 1))
                if parents != unit.attachments:
                    continue
                self._tracks.append((key, muscle, geometry, np.full(count, np.nan), [None] * count))
                self._disagreement[key] = 0.0
                if rest is not None:
                    length = muscle.getLength(rest)
                    path, delta = _ground_path(osim, rest, geometry)
                    if isfinite(length) and length > 0 and delta <= _STATION_ATOL and path is not None:
                        self._neutral[key] = (length * 1000, path)
            except (RuntimeError, ValueError, AttributeError, IndexError):
                continue

    def capture(self, state, index):
        for key, muscle, geometry, lengths, paths in self._tracks:
            try:
                length = muscle.getLength(state)
                if isfinite(length) and length > 0:
                    lengths[index] = length * 1000
                    paths[index], delta = _ground_path(self._osim, state, geometry)
                    self._disagreement[key] = max(self._disagreement[key], delta)
            except (RuntimeError, ValueError, AttributeError, IndexError):
                continue

    def arrays(self):
        if not self._tracks:
            return {}
        return _pack_paths(self._tracks, self._disagreement, self._neutral, self._source)


def _pack_paths(tracks, disagreement, neutral, source):
    tracks = [row for row in tracks if np.isfinite(row[-2]).any()]
    if not tracks:
        return {}
    # Pack ragged paths rather than padding every bundle to the longest arc.
    sizes = [len(p) if p is not None else 0 for row in tracks for p in row[-1]]
    bounds = np.cumsum([0, *sizes], dtype=np.int64)
    arrays = [p for row in tracks for p in row[-1] if p is not None]
    missing = np.empty((0, 3), np.float32)
    neutral = [neutral.get(row[0], (np.nan, missing)) for row in tracks]
    offsets = np.cumsum([0, *(len(p) for _, p in neutral)], dtype=np.int64)
    return dict(
        anatomy_version=np.asarray(_VERSION),
        anatomy_source=np.asarray(source),
        anatomy_keys=np.asarray([row[0] for row in tracks]),
        anatomy_length_mm=np.stack([row[3] for row in tracks]),
        anatomy_wrap_disagreement_m=np.asarray([disagreement[row[0]] for row in tracks]),
        anatomy_bounds=np.stack((bounds[:-1], bounds[1:]), axis=1).reshape(len(tracks), -1, 2),
        anatomy_points=np.concatenate(arrays) if arrays else np.empty((0, 3), np.float32),
        anatomy_neutral_length_mm=np.asarray([length for length, _ in neutral]),
        anatomy_neutral_bounds=np.column_stack((offsets[:-1], offsets[1:])),
        anatomy_neutral_points=np.concatenate([p for _, p in neutral]),
    )


def available(model):
    if not model or model.get("anatomy_version") != _VERSION:
        return ()
    keys = model.get("anatomy_keys", ())
    if not len(keys) or "anatomy_length_mm" not in model:
        return ()
    counts = model["anatomy_length_mm"].shape
    if len(counts) != 2 or counts[0] != len(keys) or ("times" in model and counts[1] != len(model["times"])):
        return ()
    # Preserve the original getLength() output for inspection. If the
    # cached and final tangents disagree, the atlas still renders that
    # structure, without offering a mutually inconsistent curve and path.
    mismatch = model.get("anatomy_wrap_disagreement_m")
    if mismatch is None or mismatch.shape != (len(keys),):
        return ()
    return tuple(_ALL_UNITS[key] for key, delta in zip(keys, mismatch) if key in _ALL_UNITS and delta <= _STATION_ATOL)


def length_mm(model, key):
    """One model muscle–tendon unit. Never derive this from the display mesh."""
    index = model["anatomy_keys"].tolist().index(key)
    return model["anatomy_length_mm"][index]


def path_points(model, key, index):
    row = model["anatomy_keys"].tolist().index(key)
    a, b = model["anatomy_bounds"][row, index]
    return model["anatomy_points"][a:b]
