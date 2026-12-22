"""Reference mesh checks and isolated OpenSim path regressions. No recordings required."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pose2sim_pipeline_gui import lab_anatomy as anatomy
from pose2sim_pipeline_gui.lab_atlas import ATLAS, tracks_for


@pytest.fixture(scope="module")
def atlas():
    with np.load(ATLAS, allow_pickle=False) as package:
        return dict(package)


def test_atlas_has_unique_bilateral_identities_and_names(atlas):
    assert atlas["license"] == "CC BY-SA 4.0"
    notice = ATLAS.with_name("NOTICE.md").read_text(encoding="utf-8")
    assert "BodyParts3D" in notice and "Z-Anatomy" in notice and "CC BY-SA 4.0" in notice
    assert len(set(atlas["keys"])) == len(set(atlas["labels"])) == 687
    assert (atlas["kinds"] == "muscle").sum() == 462
    assert (atlas["kinds"] == "tendon").sum() == 15
    assert (atlas["kinds"] == "bone").sum() == 210
    assert set(atlas["regions"]) == {"躯干", "上肢", "下肢", "头颈"}
    assert set(atlas["layers"]) == {"浅层", "中层", "深层", "骨骼"}
    assert len(atlas["attachment_keys"]) == len(atlas["attachment_centers"]) == 703
    assert np.isfinite(atlas["attachment_centers"]).all()
    lookup = dict(zip(atlas["keys"], atlas["labels"]))
    for name, cn in anatomy.TRACK_GROUPS.items():
        assert lookup[f"{name}.r"] == "右" + cn
        assert lookup[f"{name}.l"] == "左" + cn
    for i, key in enumerate(atlas["keys"]):
        side = atlas["sides"][i]
        if side:
            assert key.endswith("." + side)
            assert key[:-1] + ("l" if side == "r" else "r") in lookup
            points = atlas["vertices"][slice(*atlas["vertex_bounds"][i])]
            assert (points[:, 2].mean() > 0) == (side == "r")
    assert lookup["Ascending part of trapezius muscle.r"] == "右斜方肌上束"
    assert lookup["Iliocostalis colli muscle.l"] == "左颈髂肋肌"


def test_atlas_meshes_are_finite_partitioned_and_keep_tendon_material(atlas):
    assert np.isfinite(atlas["vertices"]).all()
    np.testing.assert_allclose(np.linalg.norm(atlas["normals"], axis=1), 1, atol=2e-6)
    for name, data in (("vertex_bounds", "vertices"), ("face_bounds", "faces")):
        bounds = atlas[name]
        assert bounds[0, 0] == 0 and bounds[-1, 1] == len(atlas[data])
        assert np.all(bounds[:, 0] < bounds[:, 1])
        np.testing.assert_array_equal(bounds[:-1, 1], bounds[1:, 0])
    assert len(atlas["faces"]) == len(atlas["face_tendon"])
    for i, key in enumerate(atlas["keys"]):
        lo, hi = atlas["vertex_bounds"][i]
        selection = slice(*atlas["face_bounds"][i])
        faces, tendon = atlas["faces"][selection], atlas["face_tendon"][selection]
        assert lo <= faces.min() and faces.max() < hi
        if atlas["kinds"][i] == "tendon":
            assert tendon.all()
        elif atlas["kinds"][i] == "bone":
            assert not tendon.any()
        elif key in ("Rectus femoris muscle.r", "Brachialis muscle.l", "Gluteus medius muscle.r"):
            assert tendon.any() and not tendon.all()
    a, b, c = atlas["vertices"][atlas["faces"]].transpose(1, 0, 2)
    assert np.all(np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0)


def test_atlas_preserves_parts_with_no_assigned_tendon_faces(atlas):
    counts = np.add.reduceat(atlas["face_tendon"].astype(int), atlas["face_bounds"][:, 0])
    muscles = atlas["kinds"] == "muscle"
    assert np.count_nonzero(muscles & (counts == 0)) == 233
    assert np.count_nonzero(muscles & (counts > 0)) == 229
    lookup = dict(zip(atlas["keys"], counts))
    for side in ("r", "l"):
        for name in ("Internal abdominal oblique muscle", "External abdominal oblique muscle",
                     "Transversus abdominis muscle"):
            assert lookup[f"{name}.{side}"] == 0
        assert lookup[f"Rectus abdominis muscle.{side}"] > 0
    assert lookup["Linea alba"] == 338


def test_only_the_inconsistent_bundle_is_withheld_and_lengths_are_preserved():
    samples = np.array([[90.0, 91.0], [84.0, 83.0], [55.0, 58.0]])
    data = dict(
        times=np.array([0.3, 0.32]),
        anatomy_keys=np.array(["glmed1_r", "glmed2_r", "glmed3_r"]),
        anatomy_version=anatomy._VERSION,
        anatomy_wrap_disagreement_m=np.array([0, 0.003, 0]),
        anatomy_length_mm=samples.copy(),
    )
    visible = tracks_for(data, "Gluteus medius muscle.r")
    assert [row.key for row in visible] == ["glmed1_r", "glmed3_r"]
    assert not tracks_for(data, "Gluteus medius muscle.l")
    np.testing.assert_array_equal(anatomy.length_mm(data, "glmed2_r"), samples[1])
    assert not anatomy.available({**data, "times": np.array([0.0])})
    assert not anatomy.available({**data, "anatomy_version": "old"})
    assert not anatomy.available({})


def test_bundle_names_identify_the_source_model_without_relying_on_numeric_order_alone():
    labels = [unit.label for unit in anatomy._ALL_UNITS.values()]
    assert len(set(labels)) == len(labels)
    for side, prefix in (("r", "右"), ("l", "左")):
        for family, group, parts in (("glmed", "臀中肌", "前中后"), ("glmin", "臀小肌", "前中后"),
                                     ("glmax", "臀大肌", "上中下")):
            units = anatomy.group_units(group, side)
            assert [unit.key for unit in units] == [f"{family}{i}_{side}" for i in range(1, 4)]
            assert [unit.label for unit in units] == [f"{prefix}{group} · {part}束" for part in parts]
        assert anatomy.group_units("肱肌", side)[0].key == "ext_BRA_" + side
        assert anatomy.group_units("肱三头肌内侧头", side)[0].key == "ext_TRImed_" + side
        assert anatomy.group_units("肱三头肌外侧头", side)[0].key == "ext_TRIlat_" + side


def test_wrap_points_use_the_parent_frame_and_keep_both_tangencies():
    def array(values):
        return SimpleNamespace(getSize=lambda: len(values), get=values.__getitem__)

    def vec(x):
        return SimpleNamespace(get=(x, 2, 3).__getitem__)

    def point(x):
        return SimpleNamespace(getConcreteClassName=lambda: "PathPoint", getLocationInGround=lambda state: vec(x))

    frame = SimpleNamespace(findStationLocationInGround=lambda state, p: vec(p.get(0) + 10))

    def wrap(x, samples, cached):
        return SimpleNamespace(
            getConcreteClassName=lambda: "PathWrapPoint",
            getLocationInGround=lambda state: vec(cached),
            getWrapPath=lambda state: array([vec(v) for v in samples]),
            getLocation=lambda state: vec(x),
            getParentFrame=lambda: frame,
        )

    model = SimpleNamespace(PathWrapPoint=SimpleNamespace(safeDownCast=lambda obj: obj))
    path = array([point(8), wrap(1, [], 10.995), wrap(3, [1, 2], 13), point(14)])
    points, disagreement = anatomy._ground_path(model, None, SimpleNamespace(getCurrentPath=lambda state: path))
    np.testing.assert_allclose(points[:, 0], [8, 11, 12, 13, 14])
    assert disagreement == pytest.approx(0.005)


def _template(name):
    pytest.importorskip("opensim")
    spec = importlib.util.find_spec("Pose2Sim")
    if spec is None:
        pytest.skip("Pose2Sim templates unavailable")
    path = Path(spec.origin).parent / "OpenSim_Setup" / f"Model_Pose2Sim_{name}.osim"
    if not path.is_file():
        pytest.skip(f"{name} template unavailable")
    return path


def test_zero_muscle_template_is_an_optional_layer(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = _template("simple")
    import opensim as osim

    model = osim.Model(str(path))
    state = model.initSystem()
    recorder = anatomy.AnatomyRecorder(model, 1)
    recorder.capture(state, 0)
    assert recorder.arrays() == {}


def test_quadriceps_paths_respond_to_the_correct_joint_coordinates(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = _template("muscles_flex")
    import opensim as osim

    model = osim.Model(str(path))
    state = anatomy.neutral_state(model, model.initSystem(), osim)
    assert state is not None
    poses = ((0, 0), (45, 0), (0, 37), (45, 37))
    recorder = anatomy.AnatomyRecorder(model, len(poses))
    coords = model.getCoordinateSet()
    for i, (hip, knee) in enumerate(poses):
        for side in ("r", "l"):
            for name, angle in ((f"hip_flexion_{side}", hip), (f"knee_angle_{side}", knee),
                                (f"knee_angle_{side}_beta", knee)):
                coords.get(name).setValue(state, float(np.deg2rad(angle)), False)
        model.realizePosition(state)
        recorder.capture(state, i)
    tracks = recorder.arrays()
    for side in ("r", "l"):
        for name in ("recfem", "vaslat", "vasint", "vasmed"):
            key = name + "_" + side
            row = list(tracks["anatomy_keys"]).index(key)
            rest, hip, knee, both = anatomy.length_mm(tracks, key)
            assert rest == pytest.approx(tracks["anatomy_neutral_length_mm"][row])
            assert knee > rest
            if name == "recfem":
                assert hip < both < rest
            else:
                assert hip == pytest.approx(rest)
                assert both == pytest.approx(knee)


def test_open_sim_wrapping_bundles_and_missing_coordinate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = _template("muscles_flex")
    import opensim as osim

    model = osim.Model(str(path))
    state = model.initSystem()
    coords = model.getCoordinateSet()
    fields = {coords.get(i).getName() for i in range(coords.getSize())}
    original = {coord.getName(): coord.getValue(state) for coord in coords}
    rest = anatomy.neutral_state(model, state, osim)
    assert rest is not None
    assert {coord.getName(): coord.getValue(state) for coord in coords} == original
    assert original["arm_add_r"] < -1 and original["pro_sup_r"] > 1
    for coord in coords:
        target = 0.94 if coord.getName() == "pelvis_ty" else 0
        assert coord.getValue(rest) == pytest.approx(target)
    latissimus = model.getMuscles().get("LD_R12_r")
    neutral_mm = latissimus.getLength(rest) * 1000
    assert abs(neutral_mm - latissimus.getLength(state) * 1000) > 1
    recorder = anatomy.AnatomyRecorder(model, 3, coordinates=fields)
    incomplete = anatomy.AnatomyRecorder(model, 1, coordinates=fields - {"knee_angle_r_beta", "Abs_r1"})
    direct = model.getMuscles().get("recfem_r")
    expected = []
    for i, knee in enumerate((0.1, 2.3, 0.1)):
        coords.get("knee_angle_r").setValue(state, knee, True)
        model.realizePosition(state)
        expected.append(direct.getLength(state) * 1000)
        recorder.capture(state, i)
        if i == 0:
            incomplete.capture(state, 0)
        assert coords.get("knee_angle_r").getValue(state) == pytest.approx(knee)
    data = recorder.arrays()
    assert set(data["anatomy_keys"]) == set(anatomy._UNITS)
    assert data["anatomy_neutral_length_mm"].shape == data["anatomy_keys"].shape
    row = list(data["anatomy_keys"]).index("LD_R12_r")
    assert data["anatomy_neutral_length_mm"][row] == pytest.approx(neutral_mm)
    start, stop = data["anatomy_neutral_bounds"][row]
    assert stop > start and np.isfinite(data["anatomy_neutral_points"][start:stop]).all()
    assert data["anatomy_neutral_bounds"][-1, 1] == len(data["anatomy_neutral_points"])
    np.testing.assert_array_equal(anatomy.length_mm(data, "recfem_r"), expected)
    paths = [anatomy.path_points(data, "recfem_r", i) for i in range(3)]
    assert len(paths[1]) > len(paths[0]) == len(paths[2])
    assert all(np.isfinite(path).all() for path in paths)
    assert len(tracks_for(data, "Gluteus medius muscle.r")) == 3
    assert len(tracks_for(data, "Psoas major.l")) == 12
    assert len(tracks_for(data, "Multifidus lumborum muscle.l")) == 25
    assert not tracks_for(data, "Brachialis muscle.r")
    remaining = set(incomplete.arrays()["anatomy_keys"])
    assert {"recfem_l", "glmed1_r"} <= remaining
    assert not {"recfem_r", "EO1_l", "IO1_r"} & remaining
