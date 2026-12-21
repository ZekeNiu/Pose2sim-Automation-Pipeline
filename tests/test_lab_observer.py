"""Verify which angles each data source can support and how selection affects the timeline."""

import csv

import numpy as np
import pandas as pd
import pytest

from pose2sim_pipeline_gui.lab_metrics import angular_velocity, mot_catalog, mot_series, point_catalog
from pose2sim_pipeline_gui.live import LiveOptions, iter_live_frames
from pose2sim_pipeline_gui.live_geometry import MotionMetrics
from pose2sim_pipeline_gui.mot import MotData


def sample(tmp_path, *, in_degrees=True):
    frame = pd.DataFrame(
        {
            "time": [0, 0.1, 0.2],
            "knee_angle_r": [10.0, 20.0, 30.0],
            "knee_angle_r_beta": [0.2, 0.3, 0.4],
            "hip_rotation_l": [10.0, 8.0, 6.0],
            "wrist_flex_l": [-5.0, -3.0, -1.0],
            "L4_L5_Flex_Ext": [0.02, 0.03, 0.04],
            "pelvis_tx": [0.0, 0.3, 0.6],
            "pelvis_ty": [1.0, 1.4, 1.8],
            "pelvis_tz": [0.0, 0.0, 0.0],
            "Abs_t1": [0.0, 0.0, 0.0],
            "extra_value": [1.0, 1.0, 1.0],
            "neck_flexion": [np.nan, np.nan, np.nan],
        }
    )
    return MotData(tmp_path / "trial.mot", in_degrees, frame)


def test_segment_angles_and_missing_hand():
    points = {
        "RHip": (0, 1, 0),
        "RShoulder": (0, 2, 0),
        "RElbow": (1, 2, 0),
        "RWrist": (2, 2, 0),
        "RKnee": (0, 0.5, 0),
        "RAnkle": (0, 0, 0),
        "RHeel": (-0.05, 0, 0),
        "RBigToe": (0.2, 0, 0),
        "Hip": (0, 1, 0),
        "Neck": (0, 2, 0),
        "Head": (0, 3, 0),
    }
    m = MotionMetrics()
    first = m.update(0.0, points, "3d")
    assert first["right_hip_deg"] == first["right_elbow_deg"] == first["neck_deg"] == 0
    assert first["right_shoulder_deg"] == first["right_ankle_deg"] == 90
    assert "right_wrist_deg" not in first
    points.update({"RIndex": (2, 3, 0.1), "RPinky": (2, 3, -0.1)})
    second = m.update(0.05, points, "3d")
    assert second["right_wrist_deg"] == 90
    assert "right_wrist_deg_s" not in second
    points["RIndex"] = (3, 2, 0.1)
    points["RPinky"] = (3, 2, -0.1)
    third = m.update(0.1, points, "3d")
    assert third["right_wrist_deg_s"] == pytest.approx(-1800.0)
    del points["RIndex"]
    assert "right_wrist_deg" not in m.update(0.15, points, "3d")
    points["RIndex"] = (3, 2, 0.1)
    assert "right_wrist_deg_s" not in m.update(0.2, points, "3d")


def test_catalogue_depends_on_observed_markers():
    plain = point_catalog(allow_space=False)
    assert all(m.unit == "°" and "旋" not in m.title for m in plain)
    assert "right_wrist_deg" not in {m.field for m in plain}
    assert "right_elbow_deg" in {m.field for m in plain}
    hand = point_catalog({"RElbow", "RWrist", "RIndex", "RPinky"}, allow_space=False)
    assert [m.field for m in hand] == ["right_wrist_deg"]
    sparse = point_catalog({"RHip", "RKnee", "RAnkle"})
    assert {m.field for m in sparse if m.speed} == {"right_knee_deg"}
    assert "pelvis_speed_m_s" not in {m.field for m in sparse}
    assert "right_ankle_speed_m_s" in {m.field for m in sparse}
    assert point_catalog(set()) == []


def test_zero_length_vectors_and_projection_changes():
    points = {"RHip": (0.0, 0.0), "RShoulder": (0.0, 1.0), "RElbow": (0.0, 1.0)}
    m = MotionMetrics()
    assert "right_shoulder_deg" not in m.update(0.0, points, "cam01")
    points["RElbow"] = (0.0, 0.0)
    assert "right_shoulder_deg_s" not in m.update(0.01, points, "cam01")
    points["RElbow"] = (1.0, 1.0)
    assert m.update(0.1, points, "cam01")["right_shoulder_deg_s"] == pytest.approx(1000.0)
    assert "right_shoulder_deg_s" not in m.update(0.12, points, "cam02")


def test_csv_includes_new_angles_and_velocities(tmp_path):
    trc = tmp_path / "arms.trc"
    trc.write_text(
        "PathFileType\t4\t(X/Y/Z)\tarms.trc\n"
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\n"
        "20\t20\t2\t3\tm\nFrame#\tTime\tRShoulder\t\t\tRHip\t\t\tRElbow\n"
        "\t\tX1\tY1\tZ1\tX2\tY2\tZ2\tX3\tY3\tZ3\n\n"
        "1\t0\t0\t2\t0\t0\t1\t0\t0\t1.5\t0\n"
        "2\t0.05\t0\t2\t0\t0\t1\t0\t1\t2\t0\n",
        encoding="utf8",
    )
    frames = list(iter_live_frames(LiveOptions(trc_path=trc, metrics_dir=tmp_path)))
    assert frames[1].metrics["right_shoulder_deg_s"] == pytest.approx(1800)
    with next(tmp_path.glob("motion_*.csv")).open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["right_shoulder_deg_s"] == ""
    assert float(rows[1]["right_shoulder_deg"]) == pytest.approx(90)
    assert float(rows[1]["right_shoulder_deg_s"]) == pytest.approx(1800)
    assert rows[1]["right_wrist_deg"] == ""


def test_unpaired_motion_uses_only_recognized_angles(tmp_path):
    mot = sample(tmp_path)
    axes = {m.coordinate: m for m in mot_catalog(mot)}
    assert set(axes) == {"knee_angle_r", "hip_rotation_l", "wrist_flex_l", "L4_L5_Flex_Ext"}
    assert axes["L4_L5_Flex_Ext"].constrained
    assert "内旋" in axes["hip_rotation_l"].title and "外旋" in axes["hip_rotation_l"].title
    mot.path.with_suffix(".osim").write_text(
        '<Model><Coordinate name="knee_angle_r"/><Coordinate name="pelvis_tx"/></Model>'
    )
    assert [m.coordinate for m in mot_catalog(mot)] == ["knee_angle_r"]


def test_native_mot_metadata_preserves_unknown_rotation_but_no_anatomical_label(tmp_path):
    mot = sample(tmp_path)
    axes = mot_catalog(
        mot,
        {"rotational": np.array(["wrist_flex_l", "extra_value"]), "constrained": np.array(["wrist_flex_l"])},
    )
    assert [m.coordinate for m in axes] == ["wrist_flex_l", "extra_value"]
    assert axes[0].constrained and axes[1].title == "extra_value"
    assert not axes[1].joint
    mot.frame["custom_beta"] = [10.0, 20.0, 30.0]
    assert mot_catalog(mot, {"rotational": ["custom_beta"]})[0].title == "custom_beta"


def test_mot_timeline_linear_and_angular_units(tmp_path):
    mot = sample(tmp_path)
    angles, history = mot_series(mot)
    assert len(history) == 3
    data = history[1][1]
    assert data["hip_rotation_l_deg_s"] == pytest.approx(-20.0)
    assert data["knee_angle_r_deg_s"] == pytest.approx(100.0)
    assert data["origin_vy_m_s"] == pytest.approx(4.0)
    assert data["origin_speed_m_s"] == pytest.approx(5.0)
    assert data["origin_displacement_m"] == pytest.approx(0.5)
    assert not any(m.field.startswith(("knee_angle_r_beta", "Abs_t")) for m in angles)
    mot.in_degrees = False
    assert mot_series(mot)[1][0][1]["hip_rotation_l_deg"] == pytest.approx(np.rad2deg(10.0))
    mot.frame["time"] = [0.0, 0.0, 0.1]
    with pytest.raises(ValueError):
        mot_series(mot)


def test_empty_axes_do_not_break_playback(tmp_path):
    mot = sample(tmp_path)
    mot.frame = mot.frame[["time", "extra_value"]]
    catalog, history = mot_series(mot)
    assert not catalog and len(history) == 3 and not history[0][1]


def test_derivative_skips_missing_samples_and_handles_wrap():
    assert np.allclose(angular_velocity([179, -179, -177], [0.0, 0.1, 0.2]), [20.0, 20.0, 20.0])
    values = angular_velocity([0.0, 1.0, np.nan, 3.0, 4.0], np.arange(5.0))
    assert np.isnan(values[1:4]).all()
    assert values[[0, -1]] == pytest.approx([1.0, 1.0])


@pytest.fixture
def window():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent, Qt
    from PySide6.QtWidgets import QApplication
    from pose2sim_pipeline_gui.lab_observer import Observer

    app = QApplication.instance() or QApplication([])
    w = Observer()
    w.setAttribute(Qt.WA_DontShowOnScreen)
    w.resize(240, 300)
    w.show()
    app.processEvents()
    yield w
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()


def test_observer_selects_and_remembers_multiple_joint_axes(window, tmp_path):
    w = window
    changes = []
    w.changed.connect(lambda: changes.append(w.field))
    assert w.pick("left_hip")
    assert "left_hip" in w.joints and "right_knee" in w.joints
    assert changes[-1] == "left_hip_deg_s"
    w.select_coordinate("hip_rotation_l", speed=True)
    history = w.use_mot(sample(tmp_path))
    assert w.field == "hip_rotation_l_deg_s" and w.unit == "°/s"
    assert w.select_coordinate("wrist_flex_l", speed=False)
    assert w.joints >= {"left_wrist", "left_hip"}
    w.update_values(history[1][1])
    assert w.value.text() == "-3.0" and w.unit == "°"
    w._buttons["hip_rotation_l_deg_s"][0].click()
    assert w.value.text() == "-20.0"
    w.update_values({})
    assert w.value.text() == "—"
    w.use_points()
    assert w.field == "left_hip_deg_s"
    w.use_points(set())
    assert not w.choose_btn.isEnabled()
    assert not w.pick("right_knee")
    assert w.field == ""
    assert not w.grab().isNull()


def test_selection_dialog_filters_without_losing_draft(window):
    from pose2sim_pipeline_gui.lab_observer import SelectionDialog

    w = window
    dialog = SelectionDialog(w, point_catalog(), w.selected, w.selected[0])
    dialog.search.setText("右髋")
    assert dialog.buttons["left_hip_deg"].isHidden()
    assert not dialog.buttons["right_hip_deg"].isHidden()
    dialog.buttons["right_hip_deg"].click()
    dialog.search.clear()
    assert "right_hip_deg" in dialog.selected_fields()
    dialog.reject()
    assert "right_hip_deg" not in w.selected
    dialog.deleteLater()


def test_report_widget_renders_without_shadowing_qpaintdevice(window, tmp_path):
    from PySide6.QtCore import Qt
    from pose2sim_pipeline_gui.lab_results import Results

    results = Results(window)
    results.setAttribute(Qt.WA_DontShowOnScreen)
    results.resize(900, 500)
    folder = tmp_path / "kinematics"
    folder.mkdir()
    path = folder / "demo.mot"
    path.write_text(
        "inDegrees=yes\nendheader\ntime knee_angle_r knee_angle_r_beta pelvis_tx\n0 5 .3 .5\n.1 15 .6 .7\n"
    )
    results.refresh(tmp_path)
    assert callable(results.metric)  # Qt calls this virtual function during native painting.
    assert results.joint.count() == 1
    results.slider.setValue(1)
    results.measure.setCurrentIndex(1)
    assert results.slider.value() == 1 and results.stat.text() == "100.0"
    assert not results.preview_btn.isEnabled()
    results.show()
    assert not results.grab().isNull()
    path.write_text("inDegrees=yes\nendheader\ntime hip_rotation_l\n0 179\n.1 -179\n")
    results.measure.setCurrentIndex(0)
    results.refresh(tmp_path)
    assert results.summary.channels["hip_rotation_l"].rom is None
    assert results.table.item(0, 4).text() == "—"
    assert "角度跨界" in results.defn.text()
    path.write_text("inDegrees=yes\nendheader\ntime knee_angle_r_beta pelvis_tx\n0 .3 .5\n.1 .6 .7\n")
    results.refresh(tmp_path)
    assert not results.joint.isEnabled() and results.stat.text() == "—"
    assert "旋转坐标" in results.defn.text()
    results.close()
    results.deleteLater()
