import json
import os
import threading

import cv2
import numpy as np
import pytest
import toml

from pose2sim_pipeline_gui import kineo_bridge as bridge
from pose2sim_pipeline_gui import kineo_compat as compat
from pose2sim_pipeline_gui import kineo_runtime as runtime
from pose2sim_pipeline_gui.kineo_geometry import convert_exports, evaluate


def camera_exports(folder, count=3):
    cameras, intr, extr = [], [], []
    for i in range(count):
        name = f"cam{i + 1:02d}"
        cameras.append(dict(name=name, size=[1280, 720]))
        intr.append(dict(view_id=name, frame_idx=0, resolution_hw=[720, 1280], distortion_model="brown_conrady",
                         K=[[900, 0, 640], [0, 900, 360], [0, 0, 1]],
                         distortion_coefficients=[0.01, -0.005, 0.001, 0, 0.0001]))
        extr.append(dict(view_id=name, frame_idx=0, R=np.eye(3).tolist(), t=[1-i, 0, 0]))
    for kind, records in (("intrinsics", intr), ("extrinsics", extr)):
        (folder / f"cameras_{kind}.json").write_text(json.dumps({"annotations": records[::-1]}))
    return cameras


def test_pose2sim_camera_mapping_and_withheld_projection(tmp_path):
    cameras = camera_exports(tmp_path)
    table = convert_exports(tmp_path, cameras, 1.0)
    assert list(table) == ["cam01", "cam02", "cam03"]
    assert table["cam01"]["size"] == [1280, 720]
    assert table["cam01"]["translation"] == [1., 0., 0.]
    assert table["cam02"]["distortions"][-1] == 0.0001
    xyz = np.random.default_rng(1).uniform([-1, -1, 4], [1, 1, 6], (10*17, 3))
    data = np.ones((10, 3, 17, 3))
    for j, camera in enumerate(table.values()):
        projected = cv2.projectPoints(xyz, np.array(camera["rotation"]), np.array(camera["translation"]),
                                      np.array(camera["matrix"]), np.array(camera["distortions"]))[0]
        data[:, j, :, :2] = projected.reshape(10, 17, 2)
    stats = evaluate(table, data)
    assert all(line["median_px"] < 1e-6 for line in stats.values())
    data[:, 1, :, 1] += 100
    with pytest.raises(ValueError, match="误差"):
        evaluate(table, data)
    data[:, 1, :, 2] = 0
    with pytest.raises(ValueError, match="样本"):
        evaluate(table, data)


@pytest.mark.parametrize("field, value", [
    ("R", [[1, 0, 0], [0, -1, 0], [0, 0, 1]]),
    ("t", [0, float("nan"), 1]),
    ("t", [0, 0, 0]),
    ("view_id", "cam10"),
    ("view_id", "cam01"),
    ("frame_idx", 42),
    ("distortion_model", "opencv_fisheye"),
    ("resolution_hw", [1280, 720]),
    ("K", [[0, 0, 640], [0, 900, 360], [0, 0, 1]]),
])
def test_bad_camera_or_inconsistent_mapping(tmp_path, field, value):
    cameras = camera_exports(tmp_path)
    for path in tmp_path.glob("*.json"):
        rows = json.loads(path.read_text())
        if field in rows["annotations"][0]:
            rows["annotations"][0][field] = value
            path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        convert_exports(tmp_path, cameras, 1.)


def test_baseline_input_and_invalid_scale(tmp_path):
    for invalid in (float("nan"), float("inf"), 0., -1.):
        with pytest.raises(ValueError):
            bridge.KineoOptions(invalid)
    with pytest.raises(ValueError, match="间距"):
        convert_exports(tmp_path, camera_exports(tmp_path), 2.0)


def make_candidate(tmp_path, monkeypatch, replace_existing=False):
    monkeypatch.setattr(bridge, "assert_under_workspace", lambda path: path.resolve())
    project = tmp_path / "trial"
    folder = project / bridge.WORK / ("d" * 32)
    folder.mkdir(parents=True)
    (project / "videos").mkdir()
    (project / "calibration").mkdir()
    for i in ("01", "02", "03"):
        (project / "videos" / f"cam{i}.mp4").write_bytes(b"clip")
    (project / "Config.toml").write_bytes(b"# untouched\n[project]\nmulti_person=false\n[custom]\nmy_value=31\n")
    old = project / "calibration" / "Calib_old.toml"
    old.write_text("old=true\n")
    os.utime(old, (2000000000, 2000000000))
    if replace_existing:
        (project / "calibration" / bridge.NAME).write_bytes(b"old=true")
    table = convert_exports(folder, camera_exports(folder), 1.0)
    candidate_file = folder / bridge.NAME
    candidate_file.write_text(toml.dumps(table))
    options = bridge.KineoOptions(1.)
    return bridge.Candidate(project, folder, bridge._snapshot(project, options, threading.Event()),
                            options, {}, runtime.digest(candidate_file))


@pytest.mark.parametrize("replace_existing", [True, False])
def test_candidate_separate_apply_rollback_exact_restore(tmp_path, monkeypatch, replace_existing):
    candidate = make_candidate(tmp_path, monkeypatch, replace_existing)
    project = candidate.project
    target = project / "calibration" / bridge.NAME
    config = project / "Config.toml"
    original = config.read_bytes()
    assert bridge._active(project).name == "Calib_old.toml"
    bridge.apply_candidate(candidate)
    assert bridge._active(project) == target
    current = toml.load(config)
    assert current["calibration"]["convert"]["convert_from"] == "anipose"
    assert current["triangulation"]["undistort_points"] is True
    assert current["custom"]["my_value"] == 31
    assert not list(candidate.folder.rglob("Config.toml"))
    bridge.rollback(project)
    assert config.read_bytes() == original
    assert bridge._active(project).name == "Calib_old.toml"
    if replace_existing:
        assert target.read_bytes() == b"old=true"
    else:
        assert not target.exists()


def test_stale_video_and_cancellation_block_apply(tmp_path, monkeypatch):
    candidate = make_candidate(tmp_path, monkeypatch)
    stop = threading.Event()
    stop.set()
    with pytest.raises(InterruptedError):
        bridge.apply_candidate(candidate, stop)
    (candidate.project / "videos" / "cam01.mp4").write_bytes(b"new")
    with pytest.raises(ValueError, match="改变"):
        bridge.apply_candidate(candidate)
    assert not (candidate.project / "calibration" / bridge.NAME).exists()


def test_inactive_destination_modified_after_candidate_is_preserved(tmp_path, monkeypatch):
    candidate = make_candidate(tmp_path, monkeypatch)
    target = candidate.project / "calibration" / bridge.NAME
    target.write_bytes(b"other_edit=true")
    with pytest.raises(ValueError, match="改变"):
        bridge.apply_candidate(candidate)
    assert target.read_bytes() == b"other_edit=true"


def test_missing_git_fails_before_install(monkeypatch):
    monkeypatch.setattr(runtime.shutil, "which", lambda _: None)
    with pytest.raises(FileNotFoundError, match="Git for Windows"):
        runtime.install(False)


@pytest.mark.parametrize("uv", [True, False])
def test_install_commands_target_only_the_dedicated_environment(tmp_path, monkeypatch, uv):
    venv = tmp_path / "tools" / "kineo-env"
    python = venv / "Scripts" / "python.exe"
    monkeypatch.setattr(runtime, "VENV", venv)
    monkeypatch.setattr(runtime, "PYTHON", python)
    monkeypatch.setattr(runtime, "_source", lambda *args: None)
    monkeypatch.setattr(runtime, "verify_runtime", lambda *args: None)
    monkeypatch.setattr(runtime.shutil, "which", lambda name: name if uv or name != "uv" else None)
    commands = []

    def record(command, **kwargs):
        commands.append(command)
        if "venv" in command:
            python.parent.mkdir(parents=True)
            python.touch()
            (venv / "pyvenv.cfg").write_text("include-system-site-packages = false")

    monkeypatch.setattr(runtime.subprocess, "run", record)
    runtime.install(False)
    assert str(venv) in commands[0]
    assert ("--without-pip" in commands[0]) != uv
    for command in commands[1:]:
        assert "install" in command
        assert command[command.index("--python") + 1] == str(python)


def test_sampling_rejects_static_people_and_collects_common_frames(tmp_path):
    cameras = []
    for i in range(2):
        name = f"cam{i+1:02d}"
        cameras.append(dict(name=name, size=[1280, 720]))
        folder = tmp_path / (name + "_json")
        folder.mkdir()
        for j in range(30):
            path = folder / f"{name}_{j+i:06d}.json"
            path.write_text(json.dumps({"people": [{"pose_keypoints_2d": [10, 20, .9]*17}]}))
    with pytest.raises(ValueError, match="幅度"):
        bridge._samples(tmp_path, cameras, threading.Event())
    for path in tmp_path.glob("*_json/*_000015.json"):
        path.write_text(json.dumps({"people": [{"pose_keypoints_2d": [100, 20, .9]*17}]}))
    points, ids = bridge._samples(tmp_path, cameras, threading.Event())
    assert points.shape == (29, 2, 17, 3)
    assert ids.tolist() == list(range(1, 30))


def test_tampered_candidate_or_changed_config_protected(tmp_path, monkeypatch):
    candidate = make_candidate(tmp_path, monkeypatch)
    f = candidate.folder / bridge.NAME
    backup = f.read_bytes()
    f.write_bytes(b"bad")
    with pytest.raises(ValueError, match="修改"):
        bridge.apply_candidate(candidate)
    f.write_bytes(backup)
    bridge.apply_candidate(candidate)
    cfg = candidate.project / "Config.toml"
    cfg.write_bytes(b"changed=true")
    with pytest.raises(ValueError, match="修改"):
        bridge.rollback(candidate.project)
    assert cfg.read_bytes() == b"changed=true"


def test_write_failure_recovers_previous_active_file(tmp_path, monkeypatch):
    candidate = make_candidate(tmp_path, monkeypatch)
    original = bridge._replace
    def broken_replace(path, content, timestamp):
        if path.name == "Config.toml":
            raise OSError("write denied")
        original(path, content, timestamp)
    monkeypatch.setattr(bridge, "_replace", broken_replace)
    with pytest.raises(OSError, match="write denied"):
        bridge.apply_candidate(candidate)
    assert not (candidate.project / "calibration" / bridge.NAME).exists()
    assert not (candidate.project / bridge.WORK / "active.json").exists()


def test_reject_multi_subject_and_unknown_layout(tmp_path):
    f = tmp_path / "kps.json"
    person = {"pose_keypoints_2d": [10, 20, .9]*26}
    f.write_text(json.dumps({"people": [person, person]}))
    with pytest.raises(ValueError, match="多人|多个人"):
        bridge._keypoints(f, [1280, 720])
    f.write_text(json.dumps({"people": [{"pose_keypoints_2d": [10, 20, .9]*25}]}))
    with pytest.raises(ValueError, match="仅支持"):
        bridge._keypoints(f, [1280, 720])
    f.write_text(json.dumps({"people": [person]}))
    assert bridge._keypoints(f, [1280, 720]).shape == (17, 3)


@pytest.mark.parametrize("count", [2, 3, 5])
def test_pose2sim_rectified_solver_and_restoration(tmp_path, count):
    if compat.installed_pose2sim_version() != "0.10.51":
        pytest.skip("specific to Pose2Sim 0.10.51")
    from Pose2Sim.common import computeP, retrieve_calib_params
    from Pose2Sim import personAssociation as association, triangulation

    table = convert_exports(tmp_path, camera_exports(tmp_path, count), 1.0)
    filename = tmp_path / bridge.NAME
    filename.write_text(toml.dumps(table))
    params = retrieve_calib_params(filename)
    projection = computeP(filename, undistort=True)
    xyz = np.array([0.4, -0.2, 7.])
    observations = []
    for i in range(count):
        k, d = params["K"][i], params["dist"][i]
        pixel = cv2.projectPoints(xyz, params["R"][i], params["T"][i], k, d)[0]
        uv = cv2.undistortPoints(pixel, k, d, P=params["optim_K"][i]).ravel()
        observations.append([*uv, 0.99])
    coords = np.array(observations)
    config = {"triangulation": {"undistort_points": True}}
    original = association.triangulate_comb
    with compat.rectified_reprojection("personAssociation", [config]):
        error, _, q = association.triangulate_comb(np.zeros(count), coords, projection, params, config)
        np.testing.assert_allclose(q[:3], xyz, atol=1e-5)
        assert error < 1e-4
    assert association.triangulate_comb is original
    original = triangulation.triangulation_from_best_cameras
    with compat.rectified_reprojection("triangulation", [config]):
        q, error, *_ = triangulation.triangulation_from_best_cameras(config, coords.T, coords.T, projection, params)
        np.testing.assert_allclose(q[:3], xyz, atol=1e-5)
        assert error < 1e-4
    assert triangulation.triangulation_from_best_cameras is original
    assert config["triangulation"]["undistort_points"] is True


def test_compatibility_does_not_affect_other_versions_or_unrelated_stages(monkeypatch):
    def unexpected(*args):
        pytest.fail("unexpected Pose2Sim import")
    monkeypatch.setattr(compat, "import_module", unexpected)
    monkeypatch.setattr(compat, "installed_pose2sim_version", lambda: "0.10.51")
    with compat.rectified_reprojection("personAssociation", [{}]):
        pass
    config = {"triangulation": {"undistort_points": True}}
    with compat.rectified_reprojection("calibration", [config]):
        pass
    monkeypatch.setattr(compat, "installed_pose2sim_version", lambda: "0.10.52")
    with compat.rectified_reprojection("personAssociation", [config]):
        pass
