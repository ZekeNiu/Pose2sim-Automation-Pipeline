"""End-to-end trial handoff on private, generated clips."""
import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui import analysis_time as clock, analysis_run, analysis_inputs, paths
from pose2sim_pipeline_gui.analysis_quality import audit_trial, diagnostics
from pose2sim_pipeline_gui.live_geometry import Camera
from pose2sim_pipeline_gui.models import PipelineSettings
from pose2sim_pipeline_gui.realtime_calibration_core import candidate
from pose2sim_pipeline_gui.realtime_capture import new_measurement
from pose2sim_pipeline_gui.realtime_alignment import compare
from pose2sim_pipeline_gui.workspace import ProjectWorkspace
from test_project_folders import isolated
from test_realtime_alignment import tracks
from test_realtime_capture import Lens
from test_realtime_session import spin
from test_realtime_surface import enter_project
from test_trial_desktop import dashboard


def movie(file, hz):
    out = cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), hz, (96, 64))
    assert out.isOpened()
    for i in range(hz):
        out.write(np.full((64, 96, 3), 10 + i, np.uint8))
    out.release()


def scene():
    cams = {}
    for i in range(2):
        cams[f"cam{i+1:02}"] = Camera.from_table(dict(
            size=[96, 64], matrix=[[90, 0, 48], [0, 90, 32], [0, 0, 1]],
            rotation=[0,0,0], translation=[-i,0,2], distortions=[0]*5,
        ))
    return candidate(cams, {k: {} for k in cams}, "project-scene", {}, scale=True, vertical=True)


def test_no_calibration_no_run_and_no_silent_promotion(isolated):
    w = ProjectWorkspace("一")
    w.create()
    for cam in (1, 2):
        movie(w.project_dir / f"videos/cam0{cam}.mp4", 30)
    with pytest.raises(ValueError, match="相机参数"):
        analysis_run._plan(w, False, False, True, False, None, ())
    cameras, meta = scene()
    with pytest.raises(ValueError, match="尺度"):
        analysis_inputs.publish_calibration(w.project_dir, cameras, dict(meta, scale=False))
    path = analysis_inputs.publish_calibration(w.project_dir, cameras, meta)
    assert analysis_inputs.check_calibration(w.project_dir, clock.videos(w.project_dir)) == path
    plan = analysis_run._plan(w, False, False, True, False, None, ())
    assert "calibration" not in plan.steps and plan.detects
    path.write_bytes(path.read_bytes()+b"\n")
    with pytest.raises(ValueError, match="修改"):
        analysis_inputs.check_calibration(w.project_dir, clock.videos(w.project_dir))


def test_camera_move_prevents_full_calibration_but_not_work_video(isolated, monkeypatch):
    from pose2sim_pipeline_gui import capture_geometry
    w = ProjectWorkspace("变化")
    w.create()
    w.write_config(PipelineSettings(w.name))
    for cam, fps in enumerate((60, 30), 1):
        movie(w.project_dir / f"videos/cam0{cam}.mp4", fps)
    cal = analysis_inputs.publish_calibration(w.project_dir, *scene())
    monkeypatch.setattr(capture_geometry, "capture_geometry",
                        lambda *_: {"state":"closed", "events":[{"kind":"geometry"}]})
    with pytest.raises(ValueError, match="机位"):
        analysis_inputs.check_calibration(w.project_dir, clock.videos(w.project_dir))
    result = clock.prepare_trial(w, None, print)
    assert cal.is_file() and not list((result.project_dir / "calibration").glob("*.toml"))
    assert clock.verify_timeline(result.project_dir)["complete"] == 30


def test_retiming_keeps_independent_project_and_rechecks_content(isolated):
    pytest.importorskip("av")
    w = ProjectWorkspace("测试")
    w.create()
    w.write_config(PipelineSettings(w.name))
    for cam, fps in enumerate((60, 30), 1):
        movie(w.project_dir / f"videos/cam0{cam}.mp4", fps)
    original = {f: f.read_bytes() for f in clock.videos(w.project_dir)}
    assert not clock.regular_rate(list(original))
    with pytest.raises(InterruptedError):
        clock.prepare_trial(w, None, print, lambda: True, target_name="已取消")
    assert not paths.project_dir("已取消").exists()
    target = clock.prepare_trial(w, None, print)
    assert not clock.synchronized(target.project_dir)
    assert clock.regular_rate(clock.videos(target.project_dir))
    m = clock.verify_timeline(target.project_dir)
    assert m["frames"] == m["complete"] == 30
    assert m["indices"][0] == list(range(0, 60, 2))
    assert m["indices"][1] == list(range(30))
    assert all(p.read_bytes() == data for p, data in original.items())
    clock.videos(target.project_dir)[0].write_bytes(b"x")
    with pytest.raises(ValueError, match="已改变"):
        clock.verify_timeline(target.project_dir)


def test_no_frame_reuse_gap_and_bad_timing():
    a = np.arange(20) * 100.
    m = clock.sample_grid([(0, a), (3, np.delete(a, [4, 5]))], 10)
    assert m["complete"] == 18
    assert m["indices"][1][3:7] == [6, -1, -1, 7]
    with pytest.raises(ValueError):
        clock.sample_grid([(0, a), (0, a[::-1])], 10)
    pair = tracks()
    d = {"indices": [[1], [2]]}
    pair[1].clock[2]["host_ns"] = pair[0].clock[1]["host_ns"]
    clock.check_clock_bounds(pair, d)
    assert d["worst_clock_bound_ms"] == 1
    pair[1].clock[2]["uncertainty_ns"] = 80_000_000
    with pytest.raises(ValueError, match="不确定度"):
        clock.check_clock_bounds(pair, d)
    pair = tracks()
    pair[1].evidence.update(timeSource="host_receive")
    with pytest.raises(ValueError, match="收帧"):
        clock._clock_axes(pair, None)
    report = compare(pair, [[11, 12]], [[201, 202]])
    _, method = clock._clock_axes(pair, report)
    assert method == "event_offset"
    report["cameras"][0]["raw_pts"] = "changed"
    with pytest.raises(ValueError, match="不同"):
        clock._clock_axes(pair, report)
    with pytest.raises(ValueError, match="留出事件"):
        clock._clock_axes(pair, compare(pair, [[11, 12]], [[201, 207]]))


def test_quality_does_not_count_filled_values_as_observations(tmp_path):
    folder = tmp_path / "kinematics"
    folder.mkdir()
    file = folder / "m.mot"
    file.write_text("endheader\ntime knee_angle_l\n0 30\n1 50\n")
    (tmp_path / "logs.txt").write_text("Frames 3 to 5 were interpolated.\n")
    audit_trial(tmp_path)
    assert {"日志记录的插补", "标记拟合"} <= {row[1] for row in diagnostics(tmp_path)}
    file.write_text("endheader\ntime knee_angle_l\n1 30\n1 50\n")
    assert next(diagnostics(tmp_path))[3] == 3
    with pytest.raises(ValueError):
        audit_trial(tmp_path)


def test_recording_controls_first_open_and_cancel(dashboard):
    m = enter_project(dashboard)
    s = m.session
    s.attach("0", "电脑", opener=Lens)
    spin(lambda: bool(m.tiles and m.tiles["cam01"].image.paints))
    assert m.record_options.isVisible() and m.save_video.isHidden() and m.save_data.isHidden()
    m.record_options.click()
    assert m.save_video.isVisible() and m.save_video.isChecked() and m.act.isVisible()
    m.record_options.click()
    QApplication.processEvents()
    assert m.save_video.isHidden() and not s.busy and not s.output


def test_group_created_only_on_save_and_files_kept_separate(isolated):
    group = paths.project_dir("实时监控")
    assert not group.exists()
    first = new_measurement(["侧面"])
    second = new_measurement(["侧面"])
    assert first.project_dir.parent == second.project_dir.parent == group
    assert first.name != second.name
    assert clock.read_sheet(first.project_dir).trial_id != clock.read_sheet(second.project_dir).trial_id
