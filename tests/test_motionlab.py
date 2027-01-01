"""Regression checks for the native application and independent working data."""

import numpy as np
import pytest

from pose2sim_pipeline_gui import lab_projects, workspace, paths, config_builder
from pose2sim_pipeline_gui.checkerboard import generate_checkerboard
from pose2sim_pipeline_gui.config_adapter import merged_config, settings_from_config
from pose2sim_pipeline_gui.models import PipelineSettings
from pose2sim_pipeline_gui.video import VideoInfo


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    for module in (paths, lab_projects, workspace):
        for key, suffix in (
            ("WORKSPACE_ROOT", ""),
            ("PROJECTS_DIR", "projects"),
            ("OUTPUTS_DIR", "outputs"),
            ("GENERATED_CHECKERBOARD_DIR", "boards"),
        ):
            if hasattr(module, key):
                monkeypatch.setattr(module, key, tmp_path / suffix)
    root = workspace.ProjectWorkspace("试次一")
    root.create()
    return root


@pytest.mark.parametrize("outcome", ["released", "occupied", "persistent"])
def test_project_publication_handles_windows_lock(tmp_path, monkeypatch, outcome):
    staged, target = tmp_path / "trial", tmp_path / "MotionLab_Demo"
    staged.mkdir()
    (staged / "input.txt").write_text("original")
    rename = type(staged).rename
    calls = []

    def locked(path, destination):
        calls.append(path)
        if len(calls) == 1 or outcome == "persistent":
            exc = PermissionError("locked")
            exc.winerror = 5
            raise exc
        return rename(path, destination)

    monkeypatch.setattr(type(staged), "rename", locked)
    monkeypatch.setattr(lab_projects.time, "sleep", lambda _: target.mkdir() if outcome == "occupied" else None)
    if outcome == "released":
        lab_projects._publish_project(staged, target)
        assert (target / "input.txt").read_text() == "original" and len(calls) == 2
    else:
        with pytest.raises(FileExistsError if outcome == "occupied" else PermissionError):
            lab_projects._publish_project(staged, target)
        assert (staged / "input.txt").read_text() == "original"
        assert len(calls) == (1 if outcome == "occupied" else 6)


def test_import_all_or_none(isolated, tmp_path, monkeypatch):
    def normalize(src, target):
        target.write_bytes(src.read_bytes())
        if target.name == "cam02.mp4":
            raise ValueError("bad media")
        return VideoInfo(target)

    monkeypatch.setattr(workspace, "normalize_video", normalize)
    monkeypatch.setattr(workspace, "inspect_video", lambda p: VideoInfo(p, rotation=90))
    p = tmp_path / "sample.mp4"
    p.write_bytes(b"ok")
    info = isolated.import_trial_videos([p])[0]
    assert info.path == isolated.project_dir / "videos/cam01.mp4"
    assert info.rotation == 90
    p.write_bytes(b"changed")
    with pytest.raises(ValueError):
        isolated.import_trial_videos([p, p])
    assert (
        info.path.read_bytes() == b"ok"
        and (isolated.project_dir / "source/videos/cam01.mp4").read_bytes() == b"ok"
    )
    isolated.import_trial_videos([p])
    assert info.path.read_bytes() == b"changed"
    assert len(list((isolated.project_dir / "source/_archive").glob("*/videos/cam01.mp4"))) == 1


def test_signature_and_restore_inputs(isolated):
    w = isolated
    movie = w.project_dir / "videos/cam01.mp4"
    movie.write_bytes(b"first")
    lab_projects.remember_inputs(w)
    assert not lab_projects.inputs_changed(w)
    assert lab_projects.inputs_changed(w, True)
    movie.write_bytes(b"other")
    assert lab_projects.inputs_changed(w)
    lab_projects.remember_inputs(w, True)
    assert not lab_projects.inputs_changed(w, True)
    movie.unlink()
    assert lab_projects.inputs_changed(w, True)


def test_history_keeps_live_metrics_and_recordings(isolated):
    w = isolated
    for name in ("captures", "metrics", "forcepose", "reports"):
        (w.output_dir / name).mkdir()
    (w.project_dir / "pose").mkdir()
    history = lab_projects.archive_results(w)
    assert (history / "projects" / w.name / "pose").is_dir()
    assert (history / "outputs" / w.name / "reports").is_dir()
    assert {p.name for p in w.output_dir.iterdir()} == {"captures", "metrics", "forcepose"}


def test_new_trial_and_demo_source_guard(isolated):
    isolated.write_config(PipelineSettings(isolated.name))
    (isolated.project_dir / "calibration/old.toml").write_text("[metadata]")
    trial = lab_projects.new_trial(isolated, "试次二", True)
    assert (trial.project_dir / "calibration/old.toml").is_file()
    assert not (trial.project_dir / "videos").exists()
    with pytest.raises(FileExistsError):
        lab_projects.new_trial(isolated, "试次二", True)
    with pytest.raises(ValueError):
        lab_projects.copy_project("循环", isolated.project_dir.parent)


def test_charuco_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(config_builder, "uses_modern_calibration", lambda: True)
    settings = PipelineSettings(
        "charuco",
        calibration_mode="board",
        intrinsics_board_type="charuco",
        extrinsics_board_type="charuco",
        intrinsic_resolution=4,
        extrinsic_resolution=6,
    )
    cfg = config_builder.build_config_dict(tmp_path, settings)
    recovered = settings_from_config("charuco", cfg)
    assert recovered.intrinsics_board_type == recovered.extrinsics_board_type == "charuco"
    assert (recovered.intrinsic_resolution, recovered.extrinsic_resolution) == (4, 6)
    recovered.edit_board = True
    recovered.extrinsics_board_type = "chess"
    recovered.intrinsics_inner_corners = (6, 9)
    cfg["calibration"]["calculate"]["extrinsics"]["static"]["custom_keep"] = 7
    updated = merged_config(tmp_path, cfg, recovered)["calibration"]["calculate"]
    assert updated["intrinsics"]["corners_nb"] == [6, 9]
    assert updated["extrinsics"]["extrinsics_method"] == "chess_static"
    assert updated["extrinsics"]["static"]["custom_keep"] == 7


def test_detect_printable_charuco(tmp_path):
    cv2 = pytest.importorskip("cv2")
    png, pdf = generate_checkerboard(output_dir=tmp_path, marker_resolution=5)
    img = cv2.imdecode(np.frombuffer(png.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    board = cv2.aruco.CharucoBoard((8, 5), 1.0, 0.75, cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_250))
    corners, ids, _, _ = cv2.aruco.CharucoDetector(board).detectBoard(img)
    assert len(ids) == len(corners) == 28
    assert pdf.read_bytes().startswith(b"%PDF")


def test_angular_velocity_discontinuities():
    pytest.importorskip("PySide6")
    from pose2sim_pipeline_gui.lab_studio import angular_velocity

    t = np.array([0.0, 0.01, 0.02, 0.13, 0.14, 0.15])
    velocity = angular_velocity(40 * t, t)
    assert np.isnan(velocity[2:4]).all()
    assert np.allclose(velocity[[0, 1, 4, 5]], 40)
    assert np.isnan(angular_velocity(np.arange(3), np.array([0.0, 0.1, 0.1]))).all()


def test_ui_reloads_report_and_separates_device_sources(isolated, monkeypatch):
    pytest.importorskip("PySide6")
    from pose2sim_pipeline_gui import desktop
    from PySide6.QtWidgets import QApplication

    root = isolated.project_dir
    monkeypatch.setattr(desktop, "WORKSPACE_ROOT", root.parent.parent)
    monkeypatch.setattr(desktop, "PROJECTS_DIR", root.parent)
    monkeypatch.setattr(desktop.LabWindow, "accelerator", lambda self: None)
    app = QApplication.instance() or QApplication([])
    w = desktop.LabWindow()
    assert [button.isEnabled() for button in w.nav] == [True, True, False, False, False, False, False, False]
    w.go(2)
    assert w.pages.currentIndex() == 1
    w.choose_name(isolated.name)
    assert w.nav[2].isEnabled() and w.nav[3].isEnabled()
    assert not w.setup.calibrate_btn.isEnabled() and not w.edit_top.isEnabled()
    assert not w.nav[desktop.Page.ANALYSIS].isEnabled() and not w.sections[3].isEnabled()
    assert w.reports.data is None
    (root / "kinematics").mkdir()
    (root / "kinematics/test.mot").write_text("inDegrees=yes\nendheader\ntime knee_angle_r\n0 5\n0.1 15\n")
    w.reload_project()
    assert w.nav[desktop.Page.ANALYSIS].isEnabled() and w.sections[3].isEnabled() and not w.sections[2].isEnabled()
    w.go(desktop.Page.RESULTS)
    assert w.result_views.currentWidget() is w.report_pages and w.report_pages.currentWidget() is w.reports
    assert not w.reports.preview_btn.isEnabled()
    assert not w.sections[1].isEnabled()
    (root / "kinematics/test.osim").write_text("<OpenSimDocument/>")
    w.reload_project()
    assert w.reports.preview_btn.isEnabled() and w.sections[1].isEnabled()
    assert w.reports.motion.currentIndex() == 0 and w.reports.stat.text() == "5.0"
    w.reports.measure.setCurrentIndex(1)
    assert w.reports.stat.text() == "100.0"
    w.preview("osim")
    assert w.studio.source.currentIndex() == 0
    w.cam_sync.setChecked(True)
    w.cameras.setCurrentIndex(1)
    assert not w.cam_sync.isChecked()
    w.addresses.setPlainText("0\n1")
    w.offsets.setText("0, 0.03")
    w.cam_sync.setChecked(True)
    assert w.preview_options("camera", root, None, False).offsets_s == (0, 0.03)
    w.addresses.setPlainText("1\n2")
    assert not w.offsets.text() and not w.cam_sync.isChecked()
    w.close()
    w.deleteLater()
    from PySide6.QtCore import QCoreApplication, QEvent

    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_result_error_metrics_require_matching_times(tmp_path):
    pytest.importorskip("PySide6")
    from pose2sim_pipeline_gui.lab_results import marker_quality

    mot = tmp_path / "a.mot"
    mot.touch()
    (tmp_path / "_ik_marker_errors.sto").write_text(
        "endheader\ntime marker_error_RMS marker_error_max\n0 .01 .04\n.01 .03 .09\n"
    )
    t = np.array([0.0, 0.01])
    assert "2.00 cm" in marker_quality(mot, t) and "9.00 cm" in marker_quality(mot, t)
    assert not marker_quality(mot, t + 0.025)
    (tmp_path / "b.mot").touch()
    assert not marker_quality(mot, t)


def test_management_is_independent_and_refreshes_analysis(isolated, monkeypatch):
    pytest.importorskip("PySide6")
    from types import SimpleNamespace
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    from pose2sim_pipeline_gui import desktop, lab_readiness

    root = isolated.project_dir
    monkeypatch.setattr(desktop, "WORKSPACE_ROOT", root.parent.parent)
    monkeypatch.setattr(desktop, "PROJECTS_DIR", root.parent)
    monkeypatch.setattr(desktop.LabWindow, "accelerator", lambda self: None)
    monkeypatch.setattr(lab_readiness.ReadinessPage, "refresh", lambda self: None)
    app = QApplication.instance() or QApplication([])
    w = desktop.LabWindow()
    try:
        w.go(0)
        assert w.workspace is None
        assert all(widget.isHidden() for widget in (w.save_button, w.open_folder, w.trials))
        assert w.readiness.kineo.menu() and w.readiness.force.menu()
        assert [button.text() for button in w.sections] == ["处理录像", "查看运动", "估算受力", "查看报告"]
        assert "实时预览" in w.sections[1].accessibleDescription()
        force_check = SimpleNamespace(ready=True, message="ok")
        w.readiness.component_changed.emit("force", force_check)
        assert w.force.ready
        w.readiness.component_changed.emit("force", None)
        assert not w.force.ready and not w.force.runbtn.isEnabled()
        assert w.pages.currentIndex() == 0
        w.go(1)
        assert w.save_button.isHidden()
        w.choose_name(isolated.name)
        w.go(desktop.Page.CALIBRATION)
        w.setup.cal_choices[2].click()
        assert w.setup.kineo.intrinsics.findData("board") >= 0
        w.setup.kineo.distance.setText("2.5")
        w.go(0)
        w.readiness.component_changed.emit("kineo", None)
        assert w.pages.currentIndex() == 0 and w.setup.kineo.distance.text() == "2.5"
        w.go(desktop.Page.CALIBRATION)
        assert w.setup.cal_pages.currentIndex() == 2
        (root / "calibration/Calib_kineo.toml").write_text("[metadata]\n")
        w.setup.kineo.applied.emit()
        assert w.setup.cal_pages.currentIndex() == 2
        assert "Calib_kineo.toml" in w.setup.history_btn.toolTip()
    finally:
        w.close()
        w.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
