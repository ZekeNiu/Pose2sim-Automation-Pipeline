"""Offline analysis options and real Pose2Sim synchronization on generated motion."""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace

import numpy as np
import pytest

from pose2sim_pipeline_gui.analysis_options import validate_analysis
from pose2sim_pipeline_gui.config_adapter import settings_from_config, merged_config
from pose2sim_pipeline_gui.config_builder import build_config_dict
from pose2sim_pipeline_gui.models import PipelineSettings
from pose2sim_pipeline_gui.pipeline_cli import normalize_config_dicts_for_runtime
from pose2sim_pipeline_gui import sync_selection


@pytest.fixture
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    application = QApplication.instance() or QApplication([])
    yield application
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    application.processEvents()


@pytest.fixture
def editor(app):
    from PySide6.QtWidgets import QWidget
    from pose2sim_pipeline_gui.lab_forms import Setup

    class Host(QWidget):
        def noop(self, *args):
            pass

        calibrate = cal_history = caliscope_open = caliscope_take = external_import = noop

    form = Setup(Host())
    form.load(PipelineSettings("test"))
    yield form
    for widget in (form.params, form.calibration, form.host):
        widget.close()
        widget.deleteLater()


@pytest.mark.parametrize("percent", [0.0, 0.1, 0.5, 1.0, 50.0, 99.5])
def test_percent_units_never_change_with_an_extra_read(tmp_path, monkeypatch, percent):
    from pose2sim_pipeline_gui import environment

    monkeypatch.setattr(environment, "installed_pose2sim_version", lambda: "0.10.51")
    data = build_config_dict(tmp_path, PipelineSettings("test", trimmed_extrema_percent=percent))
    assert data["kinematics"]["trimmed_extrema_percent"] == percent
    for _ in range(2):
        normalize_config_dicts_for_runtime([data])
        settings = settings_from_config("test", data)
        assert settings.trimmed_extrema_percent == percent and not settings.legacy_trim_ratio
        data = merged_config(tmp_path, data, settings)
    assert data["kinematics"]["trimmed_extrema_percent"] == percent


def test_legacy_ratio_only_converted_once(monkeypatch):
    monkeypatch.setattr("pose2sim_pipeline_gui.pipeline_cli.pose2sim_uses_percent_trimmed_extrema", lambda: True)
    data = {"kinematics": {"trimmed_extrema_percent": 0.005}}
    assert settings_from_config("test", data).legacy_trim_ratio
    for _ in range(2):
        normalize_config_dicts_for_runtime([data])
    assert data["kinematics"]["trimmed_extrema_percent"] == 0.5


def test_original_profile_and_unknown_fields_survive_changing_mass(tmp_path, editor):
    cfg = build_config_dict(tmp_path, PipelineSettings("test"))
    cfg["pose"].update(det_frequency=11, mode="performance", save_video="to_images", tracking_detail={"keep": 12})
    cfg["synchronization"]["keypoints_to_consider"] = ["LHip", "RShoulder"]
    cfg["filtering"].update(type="kalman", kalman={"trust_ratio": 700})
    editor.load(settings_from_config("test", cfg))
    editor.mass.setText("65")
    saved = merged_config(tmp_path, cfg, editor.read())
    assert saved["project"]["participant_mass"] == 65
    for section in ("pose", "filtering", "synchronization"):
        assert saved[section] == cfg[section]
    editor.speed.setCurrentIndex(editor.speed.findData("balanced"))
    saved = merged_config(tmp_path, cfg, editor.read())
    assert saved["pose"]["mode"] == "balanced"
    assert saved["pose"]["det_frequency"] == 4


def test_conditional_form_and_actual_runtime_fields(tmp_path, editor):
    editor.pose.setCurrentIndex(editor.pose.findData("Lower_body"))
    assert editor.key.currentData() == "Hip"
    assert editor.key.findData("Neck") < 0
    editor.pose.setCurrentIndex(editor.pose.findData("Body"))
    assert editor.key.currentData() in ("RHip", "LHip", "LShoulder", "RShoulder")
    editor.pose.setCurrentIndex(editor.pose.findData("Body_with_feet"))
    editor.manual.setChecked(True)
    editor.set_analysis_context([], synchronized=True)
    assert not editor.manual.isEnabled() and editor.read().skip_synchronization
    editor.set_analysis_context([], synchronized=False)
    assert editor.manual.isEnabled() and not editor.read().skip_synchronization
    editor.set_analysis_context([], only_2d=True)
    assert editor.sync.isHidden() and editor.height.isHidden()
    editor.set_analysis_context([])
    editor.interval.setText("3")
    editor.min_recon.setText("0.72")
    editor.min_assoc.setText("0.68")
    editor.recon_px.setText("8")
    editor.assoc_px.setText("12")
    editor.rectify.setChecked(True)
    editor.lr_swap.setChecked(True)
    editor.gap.setText("6")
    editor.cutoff.setText("7")
    editor.filter_ik.setChecked(True)
    editor.acc_cutoff.setText("4.25")
    editor.trim.setText("0.5")
    s = editor.read()
    validate_analysis(s, fps=25, cameras=2)
    data = build_config_dict(tmp_path, s)
    assert data["pose"]["det_frequency"] == 3
    assert "undistort_points" not in data["pose"]
    assert data["triangulation"]["undistort_points"] and data["triangulation"]["handle_LR_swap"]
    assert data["triangulation"]["likelihood_threshold_triangulation"] == 0.72
    assert data["triangulation"]["reproj_error_threshold_triangulation"] == 8
    assert data["triangulation"]["interp_if_gap_smaller_than"] == 6
    assert data["personAssociation"]["single_person"]["likelihood_threshold_association"] == 0.68
    assert data["personAssociation"]["single_person"]["reproj_error_threshold_association"] == 12
    assert data["kinematics"]["filter_ik"]
    assert data["filtering"]["acc_minimizing"]["cut_off_frequency"] == 4.25
    assert data["filtering"]["butterworth"]["cut_off_frequency"] == 7
    assert data["kinematics"]["trimmed_extrema_percent"] == 0.5


@pytest.mark.parametrize(
    "changes",
    [
        {"frame_start": 0, "frame_end": 151},
        {"filter_cutoff_hz": 0.5},
        {"filter_cutoff_hz": 15},
        {"filter_order": 3},
        {"sync_cutoff_hz": 0.5},
        {"sync_times_seconds": [-1]},
        {"sync_times_seconds": [2, 3, 4]},
        {"max_gap_frames": 0},
        {"trimmed_extrema_percent": 100},
        {"pose_confidence": -0.01},
        {"triangulation_confidence": 1.1},
        {"association_reprojection_px": 0},
        {"min_cameras": 3},
        {"tracking_mode": "deepsort"},
        {"pose_model": "Body", "tracked_keypoint": "Neck"},
    ],
)
def test_invalid_active_options_are_rejected(changes):
    with pytest.raises(ValueError):
        validate_analysis(PipelineSettings("test", **changes), fps=30, frames=150, cameras=2)


def test_unused_options_do_not_block_valid_runs():
    s = PipelineSettings("test", filter_cutoff_hz=0.5, sync_times_seconds=[-1], min_cameras=4)
    validate_analysis(s, only_2d=True, cameras=1)
    validate_analysis(
        replace(s, filter_enabled=False, skip_synchronization=True, min_cameras=2), fps=15, cameras=2
    )


def test_only_2d_does_not_apply_hidden_edits(editor):
    initial = editor.read()
    editor.mass.clear()
    editor.trim.setText("100")
    editor.filter_ik.setChecked(True)
    editor.set_analysis_context([], only_2d=True)
    actual = editor.read()
    assert actual.participant_mass_kg == initial.participant_mass_kg
    assert actual.trimmed_extrema_percent == initial.trimmed_extrema_percent
    assert actual.filter_ik == initial.filter_ik


def test_sync_rows_follow_timing_source_and_manual_search(editor):
    editor.params.show()
    editor.more.click()
    assert editor.uses_motion_sync()
    assert editor.sync_points.isVisible() and not editor.range.isVisible()
    editor.sync.setText("2,3")
    assert editor.range.isVisible() and editor.range.isEnabled()
    editor.sync.clear()
    editor.manual.setChecked(True)
    assert editor.range.isVisible() and editor.range.isEnabled()
    editor.skip.setChecked(True)
    assert not editor.uses_motion_sync() and not editor.sync_column.isVisible()
    assert not editor.manual.isVisible() and not editor.sync.isVisible()
    assert "取消" in editor.sync_state.text()
    editor.skip.setChecked(False)
    assert editor.sync_column.isVisible() and editor.manual.isChecked()
    editor.set_analysis_context([], needs_timing=True)
    assert not editor.uses_motion_sync() and not editor.sync_column.isVisible()
    assert "原片对时" in editor.sync_state.text()
    editor.set_analysis_context([], synchronized=True)
    assert editor.read().skip_synchronization and not editor.uses_motion_sync()
    assert not editor.sync_buttons.isVisible() and "无需" in editor.sync_state.text()
    editor.set_analysis_context([])
    assert editor.uses_motion_sync() and editor.sync_column.isVisible()
    editor.set_analysis_context([], batch=True)
    assert not editor.edit_area.isVisible() and editor.batch_note.isVisible()


@pytest.mark.parametrize("associated", [True, False])
def test_review_preserves_known_layers_and_only_shows_active_controls(tmp_path, editor, associated):
    paths = [tmp_path / "videos" / f"cam0{i}.mp4" for i in (1, 2)]
    meta = tmp_path / "source" / "pose_editor.json"
    meta.parent.mkdir()
    meta.write_text(json.dumps({"input_layer": "pose-associated" if associated else "pose"}))
    editor.params.show()
    editor.more.click()
    editor.set_analysis_context(paths, reviewed=True)
    assert not editor.pose.isVisible() and not editor.detector_column.isVisible()
    assert editor.review_note.isVisible()
    assert editor.uses_motion_sync() == (not associated)
    if associated:
        assert editor.pages.currentIndex() == 1
        assert not editor.section_buttons[0].isVisible() and not editor.match_form.isVisible()
        assert not editor.multi.isVisible()
    else:
        assert editor.sync_column.isVisible()
        editor.section_buttons[1].click()
        assert editor.key.isVisible()
        editor.multi.click()
        assert not editor.key.isVisible() and editor.multi_note.isVisible()
    assert editor.cameras.isVisible() and editor.rectify.isVisible()


def test_single_camera_preserves_inactive_3d_values(editor):
    editor.params.show()
    editor.more.click()
    editor.trim.setText("broken")
    editor.set_analysis_context(["cam01.mp4"])
    assert not editor.uses_motion_sync()
    assert not editor.mass.isVisible() and not editor.nav.isVisible()
    assert "至少需要两个机位" in editor.sync_state.text()
    assert editor.read().trimmed_extrema_percent == editor.settings.trimmed_extrema_percent


def test_restore_profile_preserves_measurement_and_reverts_custom_values(editor):
    custom = PipelineSettings(
        "demo",
        participant_height_m=1.85,
        participant_mass_kg=82,
        sync_times_seconds=[2.1, 2.2],
        frame_start=8,
        frame_end=112,
        pose_model="Lower_body",
        tracked_keypoint="RKnee",
        speed_preset="accurate",
        detection_interval=13,
        pose_confidence=0.9,
        manual_sync_selection=True,
        association_confidence=0.45,
        sync_keypoints=["RKnee", "LHip"],
        undistort_points=True,
        filter_enabled=False,
        filter_type="kalman",
        filter_cutoff_hz=8,
        interpolation="none",
        max_gap_frames=3,
        marker_augmentation=False,
        filter_ik=True,
        ik_filter_type="butterworth",
    )
    editor.load(custom)
    before = editor.read()
    editor.restore.click()
    reset = editor.read()
    assert reset.pose_model == "Body_with_feet" and reset.tracked_keypoint == "Neck"
    assert reset.pose_confidence == 0.5 and reset.association_confidence == 0.3
    assert reset.marker_augmentation and reset.filter_enabled and reset.filter_cutoff_hz == 6
    assert reset.detection_interval == 4 and reset.speed_preset == "balanced"
    assert reset.undistort_points and reset.sync_times_seconds == before.sync_times_seconds
    assert reset.frame_start == 8 and reset.frame_end == 112 and reset.manual_sync_selection
    assert reset.participant_height_m == 1.85 and reset.participant_mass_kg == 82
    assert editor.restore.text() == "撤销恢复"
    editor.restore.click()
    assert editor.read() == before
    editor.restore.click()
    editor.interval.setText("2")
    assert editor.restore.text() == "恢复推荐值"


def test_each_option_help_and_single_setting_action(app, editor):
    from PySide6.QtWidgets import QPushButton, QMenu, QLabel
    from pose2sim_pipeline_gui.analysis_help import HELP

    editor.params.show()
    editor.more.click()
    editor.section_buttons[1].click()
    editor.key.setCurrentIndex(editor.key.findData("RShoulder"))
    editor.min_assoc.setText("0.71")
    items = {
        b.property("analysis_help"): b
        for b in editor.params.findChildren(QPushButton)
        if b.property("analysis_help")
    }
    assert set(items) == set(HELP) - {"重算", "估力"}
    items["key"].click()
    app.processEvents()
    menu = app.activePopupWidget()
    assert isinstance(menu, QMenu)
    assert any("同一时刻" in item.text() for item in menu.findChildren(QLabel))
    next(b for b in menu.findChildren(QPushButton) if b.text() == "使用推荐值").click()
    assert editor.key.currentData() == "Neck" and editor.min_assoc.text() == "0.71"
    editor.restore.click()
    assert editor.key.currentData() == "RShoulder"
    editor.set_analysis_context([], synchronized=True)
    assert editor.recommendation("sync_points") is None


def test_filter_and_marker_dependencies_do_not_expose_useless_controls(editor):
    editor.params.show()
    editor.more.click()
    editor.section_buttons[2].click()
    assert editor.filter_kind.isVisible() and editor.order.isVisible()
    assert not editor.ik_kind.isVisible()
    editor.filter_xyz.click()
    assert not editor.filter_kind.isVisible() and not editor.order.isVisible()
    editor.filter_ik.click()
    assert editor.ik_kind.isVisible() and editor.acc_cutoff.isVisible()
    editor.interpolation.setCurrentIndex(editor.interpolation.findData("none"))
    assert not editor.gap.isVisible() and editor.gap_fill.isVisible()
    editor.section_buttons[3].click()
    editor.augment.click()
    assert not editor.feet.isVisible()
    editor.pose.setCurrentIndex(editor.pose.findData("Body"))
    assert not editor.augment.isVisible() and editor.model_warning.isVisible()
    editor.load(PipelineSettings("native", pose_model="COCO_17"))
    assert editor.pose.currentData() == "COCO_17" and editor.model_warning.isVisible()
    editor.restore_recommendations("key")
    assert editor.key.currentData() == "RShoulder"
    validate_analysis(editor.read())


def generate_trial(root):
    import cv2

    (root / "videos").mkdir(parents=True)
    for cam, delay in (("cam01", 0), ("cam02", 5)):
        folder = root / "pose" / (cam + "_json")
        folder.mkdir(parents=True)
        video = cv2.VideoWriter(
            str(root / "videos" / (cam + ".mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 30, (480, 300)
        )
        assert video.isOpened()
        try:
            for n in range(120):
                frame = np.full((300, 480, 3), 51, dtype=np.uint8)
                people = []
                for i, x in enumerate([115, 340]):
                    shift = delay if i == 1 else -delay
                    rise = round(48 * math.exp(-(((n - 58 - shift) / 6) ** 2)))
                    points = []
                    for k in range(26):
                        px, py = x + (k % 5 - 2) * 19, 82 + (k // 5) * 31
                        if k == 10:
                            py -= rise
                        points.extend([px, py, 0.88])
                        cv2.circle(frame, (px, py), 4, (155, 155, 155), -1)
                    people.append(dict(pose_keypoints_2d=points))
                (folder / f"{cam}_{n:06d}.json").write_text(json.dumps(dict(people=people)), encoding="utf-8")
                video.write(frame)
        finally:
            video.release()
    settings = PipelineSettings("test", manual_sync_selection=True)
    cfg = build_config_dict(root, settings)
    cfg["synchronization"]["save_sync_plots"] = False
    return cfg


def test_inline_selection_and_real_sync(tmp_path, app, monkeypatch):
    engine = pytest.importorskip("Pose2Sim.synchronization")
    from PySide6.QtWidgets import QWidget
    from pose2sim_pipeline_gui.manual_sync import SyncPanel
    from pose2sim_pipeline_gui.inline_panel import present_inline

    cfg = generate_trial(tmp_path)
    req = sync_selection.request_for(cfg)
    assert len(req["cameras"]) == 2
    anchor = QWidget()
    anchor.resize(940, 610)
    anchor.show()
    ui = SyncPanel(anchor, req)
    present_inline(anchor, ui)
    app.processEvents()
    try:
        assert not ui.isWindow() and not ui.next.isEnabled()
        ui._all(False)
        ui._pick(1, "RWrist")
        assert ui.next.isEnabled() and ui.image.selected == {"RWrist"}
        ui.advance()
        assert ui.cam == 1
        ui._pick(1, "")
        ui.advance()
        reply = ui.result_data
        assert reply["people"] == [1, 1] and reply["selected"] == ["RWrist"]
    finally:
        anchor.close()
        anchor.deleteLater()

    original = engine.select_person
    monkeypatch.setattr(sync_selection, "ask", lambda request: reply)
    with sync_selection.manual_selection([cfg]):
        assert cfg["synchronization"]["keypoints_to_consider"] == ["RWrist"]
        engine.synchronize_cams_all(cfg)
    assert engine.select_person is original
    assert cfg["synchronization"]["keypoints_to_consider"] == "all"
    aligned = tmp_path / "pose-sync" / "cam02_json"
    actual = json.loads((aligned / "cam02_000053.json").read_text())
    # The selected actor's vertical maximum velocity profile was shifted +5 frames.
    ref = json.loads((tmp_path / "pose" / "cam02_json" / "cam02_000058.json").read_text())
    assert actual == ref
    assert (tmp_path / "pose-sync" / "motionlab_selection.json").is_file()
    from pose2sim_pipeline_gui.analysis_evidence import EffectiveSettings

    (tmp_path / "kinematics").mkdir()
    EffectiveSettings(cfg, False).save()
    saved = json.loads((tmp_path / "kinematics/motionlab_analysis.json").read_bytes())
    assert saved["manual_sync"] and saved["settings"]["sync_keypoints"] == ["RWrist"]
    assert saved["settings"]["sync_center_frames"] == reply["frames"]


def test_missing_manual_reply_is_an_abort(tmp_path, monkeypatch):
    pytest.importorskip("Pose2Sim.synchronization")
    cfg = generate_trial(tmp_path)
    monkeypatch.setattr(sync_selection, "ask", lambda request: None)
    with pytest.raises(ValueError, match="取消"):
        with sync_selection.manual_selection([cfg]):
            pytest.fail("cannot launch native dialog after cancellation")
    assert not (tmp_path / "pose-sync").exists()


def test_ansi_path_in_trc_header_does_not_disable_augmentation(tmp_path):
    from pose2sim_pipeline_gui.analysis_evidence import EffectiveSettings

    folder = tmp_path / "pose-3d"
    folder.mkdir()
    (folder / "demo_LSTM.trc").write_bytes(
        b"PathFileType\t4\t(X/Y/Z)\t\xc9\xee\xb6\xd7.trc\r\n"
        b"DataRate\r\n30\r\nFrame#\tTime\tRHJC_study\tLHJC_study\tr_lelbow_study\r\n"
    )
    record = EffectiveSettings(build_config_dict(tmp_path, PipelineSettings("test")), False)
    record.verify_augmentation()
    assert record.options["use_augmentation"] and not record.warnings


def test_partial_augmentation_falls_back_in_only_its_own_trial(tmp_path):
    from types import SimpleNamespace
    from pose2sim_pipeline_gui.analysis_evidence import EffectiveSettings, run_trial_stage

    configs = []
    for name in ("complete", "partial", "missing", "disabled"):
        folder = tmp_path / name
        cfg = build_config_dict(folder, PipelineSettings(name, marker_augmentation=name != "disabled"))
        configs.append(cfg)
        (folder / "pose-3d").mkdir(parents=True)
        (folder / "kinematics").mkdir()
        if name in ("complete", "partial"):
            marker = "RHJC_study LHJC_study " if name == "complete" else ""
            (folder / "pose-3d" / "test_LSTM.trc").write_text(f"\n\n\n{marker}r_lelbow_study\n")
    called = []
    pipeline = SimpleNamespace(config_dicts=configs)
    pipeline.markerAugmentation = lambda: called.extend(pipeline.config_dicts)
    pipeline.kinematics = lambda: pipeline.config_dicts[0]["filtering"].update(type="acc_minimizing")
    records = [EffectiveSettings(cfg, True) for cfg in configs]
    run_trial_stage(pipeline, records, "markerAugmentation")
    run_trial_stage(pipeline, records, "kinematics")
    assert pipeline.config_dicts is configs and called == configs[:3]
    for index, record in enumerate(records):
        meta = json.loads((record.root / "kinematics/motionlab_analysis.json").read_bytes())
        assert meta["settings"]["filter_type"] == "butterworth"
        assert meta["requested_augmentation"] == (index != 3)
        assert meta["augmented"] == (index == 0)
        assert bool(meta["warnings"]) == (index in (1, 2))


def test_imported_interactive_flags_only_change_during_desktop_run(monkeypatch):
    monkeypatch.setenv("MOTIONLAB_SYNC_UI", "1")
    cfg = {
        "pose": {"run_pose_editor": True, "display_detection": True},
        "synchronization": {"display_sync_plots": True, "save_sync_plots": True},
        "filtering": {"display_figures": True, "save_filt_plots": True},
    }
    normalize_config_dicts_for_runtime([cfg])
    assert not cfg["pose"]["run_pose_editor"] and not cfg["pose"]["display_detection"]
    assert not cfg["filtering"]["display_figures"] and cfg["filtering"]["save_filt_plots"]
    assert not cfg["synchronization"]["display_sync_plots"] and cfg["synchronization"]["save_sync_plots"]
