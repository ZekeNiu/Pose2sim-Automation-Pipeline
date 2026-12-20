import json
import os
import shutil

import pytest

from pose2sim_pipeline_gui import environment
from pose2sim_pipeline_gui.calibration_compat import upgrade_image_labels
from pose2sim_pipeline_gui.config_adapter import merged_config, settings_from_config
from pose2sim_pipeline_gui.config_builder import build_config_dict
from pose2sim_pipeline_gui.models import PipelineSettings
from pose2sim_pipeline_gui.pipeline_cli import normalize_config_dicts_for_runtime, prepare_calibration
from pose2sim_pipeline_gui.report import diagnostic_issue_lines, quality_diagnostics_for_project
from pose2sim_pipeline_gui.workspace import ProjectWorkspace


@pytest.fixture(autouse=True)
def modern(monkeypatch):
    monkeypatch.setattr(environment, "installed_pose2sim_version", lambda: "0.10.51")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr("pose2sim_pipeline_gui.workspace.assert_under_workspace", lambda path: path)
    ws = ProjectWorkspace("demo")
    ws.project_dir = tmp_path / "demo"
    ws.output_dir = tmp_path / "output"
    ws.create()
    return ws


def test_native_config_keeps_printed_board_dimensions(tmp_path):
    settings = PipelineSettings(project_name="demo", calibration_mode="board", intrinsics_inner_corners=(5, 8))
    config = build_config_dict(tmp_path, settings)
    calc = config["calibration"]["calculate"]
    assert calc["intrinsics"]["board_type"] == "chess"
    assert calc["intrinsics"]["corners_nb"] == [5, 8]
    assert calc["intrinsics"]["square_size"] == 35
    assert calc["intrinsics"]["show_detection_intrinsics"] is True
    assert "intrinsics_extension" not in calc["intrinsics"]
    assert calc["extrinsics"]["extrinsics_method"] == "chess_static"
    assert calc["extrinsics"]["static"]["square_size"] == 45
    assert "board" not in calc["extrinsics"]
    assert config["pose"]["run_pose_editor"] is False
    assert config["kinematics"]["make_bvh"] is False
    assert config["pose"]["average_likelihood_threshold"] == 0.5
    assert merged_config(tmp_path, config, settings) == config


def test_native_custom_calibration_survives_gui_save(tmp_path):
    config = build_config_dict(tmp_path, PipelineSettings(project_name="demo"))
    calc = config["calibration"]["calculate"]
    calc["intrinsics"].update(board_type="charuco", marker_resolution=6, corners_nb=[6, 9], square_size=62)
    calc["extrinsics"]["extrinsics_method"] = "charuco_static"
    calc["extrinsics"]["static"].update(marker_resolution=4, corners_nb=[8, 9], square_size=55)
    config["pose"].update(run_pose_editor=True, average_likelihood_threshold=0.7)
    config["kinematics"]["make_bvh"] = True
    settings = settings_from_config("demo", config)
    assert settings.calibration_mode == "board"
    assert settings.intrinsics_square_size_mm == 62
    merged = merged_config(tmp_path, config, settings)
    normalize_config_dicts_for_runtime([merged])
    assert merged["calibration"] == config["calibration"]
    assert merged["pose"]["run_pose_editor"] and merged["kinematics"]["make_bvh"]
    assert merged["pose"]["average_likelihood_threshold"] == 0.7


def test_legacy_file_keeps_its_fields_and_custom_scene_until_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(environment, "installed_pose2sim_version", lambda: "0.10.49")
    custom = [[i, i * 0.5, 0] for i in range(8)]
    config = build_config_dict(tmp_path, PipelineSettings(project_name="demo", scene_points_text=repr(custom)))
    config["pose"]["average_likelihood_threshold_pose"] = 0.63
    monkeypatch.setattr(environment, "installed_pose2sim_version", lambda: "0.10.51")
    settings = settings_from_config("demo", config)
    merged = merged_config(tmp_path, config, settings)
    assert merged["calibration"] == config["calibration"]
    cam = tmp_path / "calibration/intrinsics/cam01"
    cam.mkdir(parents=True)
    (cam / "old.png").touch()
    normalize_config_dicts_for_runtime([merged], tmp_path)
    calc = merged["calibration"]["calculate"]
    assert calc["intrinsics"]["board_type"] == "chess"
    assert calc["intrinsics"]["intrinsics_extension"] == "mp4"
    assert calc["extrinsics"]["scene"]["object_coords_3d"] == custom
    assert merged["pose"]["average_likelihood_threshold"] == 0.63
    assert "board_type" not in config["calibration"]["calculate"]["intrinsics"]
    calc["extrinsics"]["extrinsics_method"] = "board"
    normalize_config_dicts_for_runtime([merged])
    assert calc["extrinsics"]["extrinsics_method"] == "chess_static"


def test_old_labels_match_unique_files_only_and_keep_pairs(tmp_path):
    for name in ("intrinsics/cam01/a.png", "intrinsics/cam01/b.png", "intrinsics/cam02/b.png",
                 "extrinsics/cam01.mp4", "extrinsics/cam02.mp4"):
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
    points = dict(image_points_2d=[1, 2], object_points_3d=[1, 2, 3])
    labels = {"intrinsics": [dict(cam_name="a.png", **points), dict(cam_name="b.png", **points)],
              "extrinsics": [dict(cam_name="cam01.mp4", **points), dict(cam_name="cam02.mp4", **points),
                             dict(cam_name="cam02", **points)]}
    path = tmp_path / "Image_points.json"
    original = json.dumps(labels).encode()
    path.write_bytes(original)
    assert upgrade_image_labels(tmp_path) == 2
    assert upgrade_image_labels(tmp_path) == 0
    assert [p.read_bytes() for p in (tmp_path / "_archive").glob("*.json")] == [original]
    labels["intrinsics"][0].update(cam_name="cam01", img_name="a.png")
    labels["extrinsics"][0].update(cam_name="cam01")
    assert json.loads(path.read_bytes()) == labels


def test_reimport_never_reuses_old_frames_or_stale_intrinsics(workspace, tmp_path, monkeypatch):
    assert not environment.pose2sim_intrinsics_video_extraction_bug_present()
    monkeypatch.setattr("pose2sim_pipeline_gui.workspace.normalize_video", shutil.copyfile)
    monkeypatch.setattr("pose2sim_pipeline_gui.workspace.extract_calibration_video_frames",
                        lambda *a, **k: pytest.fail("Use official extraction"))
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"old")
    video, = workspace.import_intrinsics([clip])
    folder = workspace.project_dir / "calibration"
    old = folder / "Calib_scene.toml"
    old.touch()
    os.utime(old, (1, 1))
    frame = video.with_name("cam01_intrinsics_00000.png")
    frame.touch()
    labels = folder / "Image_points.json"
    labels.write_text('{"intrinsics":[{}],"extrinsics":[{}]}', encoding="utf-8")
    clip.write_bytes(b"new")
    with pytest.raises(FileNotFoundError):
        workspace.import_intrinsics([clip, tmp_path / "missing.mp4"])
    assert frame.exists() and video.read_bytes() == b"old"
    workspace.import_intrinsics([clip])
    assert not frame.exists() and video.read_bytes() == b"new"
    assert list((workspace.project_dir / "source/_archive").rglob(frame.name))
    assert json.loads(labels.read_bytes()) == {"intrinsics": [], "extrinsics": [{}]}
    assert workspace.prepare_intrinsics_image_frames() == {}
    assert workspace.status().calibration_pending
    assert "calibration" in workspace.status().missing_steps
    cal = {"calibration_type": "convert"}
    prepare_calibration(workspace.project_dir, cal)
    assert "calculate" not in cal
    cal["calibration_type"] = "calculate"
    prepare_calibration(workspace.project_dir, cal)
    assert cal["calculate"]["intrinsics"]["overwrite_intrinsics"] is True
    old.touch()
    assert not workspace.status().calibration_pending
    cal = {"calibration_type": "calculate"}
    prepare_calibration(workspace.project_dir, cal)
    assert "calculate" not in cal


def test_archive_is_inactive_and_motion_rerun_keeps_force_results(workspace):
    archive = workspace.project_dir / "calibration/_archive"
    archive.mkdir()
    (archive / "previous.toml").touch()
    assert not workspace.status().has_calibration_toml
    force = workspace.output_dir / "forcepose" / "result.csv"
    force.parent.mkdir()
    force.touch()
    report = workspace.output_dir / "old.html"
    report.touch()
    workspace.clear_analysis_results()
    assert force.exists() and not report.exists()


def test_report_flags_estimated_intrinsics_and_too_few_frames_only_for_latest_run(tmp_path):
    log = tmp_path / "logs.txt"
    warning = ("Camera calibration\nCorners were detected only on 3 images for camera cam01. Calibration "
               "of intrinsic parameters may not be accurate.\nMissing intrinsics for some cameras: "
               "they will be estimated from the extrinsics points.\n")
    log.write_text(warning, encoding="utf-8")
    issues = " ".join(diagnostic_issue_lines(quality_diagnostics_for_project(tmp_path)))
    assert "外参点估算内参" in issues and "cam01：3 张" in issues
    log.write_text(warning + "Camera calibration\nIntrinsics error: 0.234 px", encoding="utf-8")
    assert not diagnostic_issue_lines(quality_diagnostics_for_project(tmp_path))
