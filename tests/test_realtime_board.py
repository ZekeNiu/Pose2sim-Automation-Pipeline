"""Deterministic board capture and joint geometry. No camera or filesystem input."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication
from test_realtime_calibration import board_image, project, rig, snapshot
from test_realtime_calibration_flow import flow, wait  # noqa: F401

from pose2sim_pipeline_gui.realtime_board import BoardSeries, StableBoard, read_boards
from pose2sim_pipeline_gui.realtime_calibration_core import check_reference, profiles
from pose2sim_pipeline_gui.realtime_calibration_fit import (
    Detection,
    Target,
    fit_board,
    fit_board_scene,
    fit_scene,
    reference_layout,
)


def placements(cameras):
    xyz = np.array([[x * 0.035, -y * 0.035, 0] for x in range(1, 8) for y in range(1, 5)])
    for i in range(3):
        rotation = cv2.Rodrigues(np.array([0.11 * i, 0.07 * (i - 1), 0.04]))[0]
        position = xyz @ rotation.T + [-0.06 * i, 0.02 * i, 0.03 * i]
        yield {k: Detection(xyz, project(c, position)) for k, c in cameras.items()}


def test_auto_stability_no_frozen_frame_no_motion_no_repeat():
    cams = rig()
    observed = profiles(snapshot(cams))
    series = BoardSeries()
    sample = StableBoard()
    first, second, third = list(placements(cams))

    def take(views, a, b):
        return sample.accept(views, dict(cam01=a, cam02=b), observed, series, common=True)[0]

    assert not take(first, 0.0, 0.0)
    assert not take(first, 0.45, 0.0)
    assert not take(first, 0.5, 0.5)
    # The common still window is too short.
    assert not take(first, 0.8, 0.81)
    selected = take(first, 1, 1)
    assert selected == first
    series.append(Target(), observed, selected)
    assert not take(first, 1.6, 1.6)  # Duplicate.
    assert not take(second, 2.1, 2.1)  # Moving.
    assert not take(third, 2.6, 2.6)
    assert not take(third, 4.8, 4.8)  # Disconnected.
    assert take(third, 5.3, 5.3)


def test_partial_charuco_reordering_and_focus_change():
    cams = rig()
    snap = snapshot(cams)
    observed = profiles(snap)
    series, stable = BoardSeries(), StableBoard()
    first = next(placements(cams))
    times = dict.fromkeys(cams, 0.5)
    assert not stable.accept(first, times, observed, series, common=False)[0]
    old = first["cam01"]
    partial = {"cam01": Detection(old.xyz[4:20][::-1], old.uv[4:20][::-1])}
    selected, _ = stable.accept(partial, dict.fromkeys(cams, 1.0), observed, series, common=False)
    assert selected.keys() == {"cam01"}
    series.append(Target(), observed, first)
    snap["cam01"]["meta"]["focus_diopters"] = 2.0
    changed = profiles(snap)
    with pytest.raises(ValueError, match="对焦"):
        series.check(Target(), changed)
    assert series.renew_lenses(changed) == ["cam01"]
    assert not series.by_camera()["cam01"]
    assert len(series.by_camera()["cam02"]) == 1


def test_auto_board_detection_and_blur_check():
    from pose2sim_pipeline_gui.realtime_board import sharp_corners

    image = board_image(rig()["cam01"], "charuco")
    results, failures = read_boards({"cam01": image}, Target(), auto=True)
    assert not failures and results
    assert not sharp_corners(np.full_like(image, 128), results["cam01"])


def test_selected_origin_is_explicit_and_preserves_input_order():
    cameras = rig()
    rows = list(placements(cameras))
    first = rows[0]
    fitted, _ = fit_board(cameras, rows, origin=2)
    assert rows[0] is first
    r = cv2.Rodrigues(np.array([0.22, 0.07, 0.04]))[0]
    for key, initial in cameras.items():
        expected = r.T @ (initial.center - [-0.12, 0.04, 0.06])
        np.testing.assert_allclose(fitted[key].center, expected, atol=1e-6)
    with pytest.raises(ValueError, match="原点"):
        fit_board(cameras, rows, origin=-1)


@pytest.mark.parametrize("frame", [False, True])
def test_joint_pose_recovers_measured_scene_and_length(frame):
    cameras = rig()
    xyz = np.asarray(reference_layout([.18, .15, .09] if frame else [.18, .15], frame=frame))
    uv = {k: project(c, xyz).tolist() for k, c in cameras.items()}
    if frame:
        uv["cam01"][2] = None
    scene = fit_scene(cameras, uv, xyz * 1000, allow_hidden=True)
    captured = list(placements(cameras))
    fitted, report = fit_board_scene(scene, captured)
    assert report["placements"] == 3
    assert report["scene_only_fit"] == scene[1]["fit"]
    assert all(q["p95_px"] < 0.001 for q in report["board_fit"].values())
    for k, c in cameras.items():
        np.testing.assert_allclose(fitted[k].center, c.center, atol=1e-5)
        np.testing.assert_array_equal(fitted[k].matrix, c.matrix)
    # A separate rigid segment, unused in both fits.
    endpoints = np.array([[0.01, -0.07, 0.13], [0.17, 0.05, 0.13]])
    observations = {k: project(c, endpoints).tolist() for k, c in cameras.items()}
    result = check_reference(fitted, observations, 200, endpoints * 1000)
    assert abs(result["error_mm"]) < 0.001
    assert max(result["position_error_mm"]) < 0.001


def test_joint_inconsistent_observations_rejected():
    cameras = rig()
    xyz = np.asarray(reference_layout([.18, .15, .09], frame=True))
    uv = {k: project(c, xyz).tolist() for k, c in cameras.items()}
    scene = fit_scene(cameras, uv, xyz * 1000)
    captured = list(placements(cameras))
    with pytest.raises(ValueError):
        fit_board_scene(scene, [{"cam01": captured[0]["cam01"]}])
    captured[1]["cam02"].uv[:, 1] += 50
    with pytest.raises(ValueError):
        fit_board_scene(scene, captured)
    with pytest.raises(ValueError, match="长度"):
        reference_layout([.2, -1], frame=False)


def test_fixed_scene_resolves_board_ambiguity_without_private_3d_points(monkeypatch):
    from pose2sim_pipeline_gui import realtime_calibration_fit as fit

    cams = rig()
    xyz = np.asarray(reference_layout([.18, .15, .09], frame=True))
    uv = {k: project(c, xyz).tolist() for k, c in cams.items()}
    scene = fit_scene(cams, uv, xyz * 1000)

    def ambiguous(*_):
        raise ValueError("平面姿态不明确")

    monkeypatch.setattr(fit, "_planar_pose", ambiguous)
    rows = list(placements(cams))
    with pytest.raises(ValueError, match="不明确"):
        fit_board(cams, rows)
    fitted, _ = fit_board_scene(scene, rows)
    for k in cams:
        np.testing.assert_allclose(fitted[k].center, cams[k].center, atol=1e-6)


def finish_auto(panel):
    until = time.monotonic() + 4
    while panel.auto_job and time.monotonic() < until:
        QApplication.processEvents()
        time.sleep(0.003)
    assert not panel.auto_job


def test_auto_controls_pause_and_explicit_coordinate_frame(flow):
    dialog, _, views, _, host, _ = flow
    host.resize(640, 365)
    dialog.show_method("board")
    dialog.chime.setChecked(False)

    def sample(n, start=False):
        for v in views.values():
            v.update(received_s=n / 10.0, frame=n)
        (dialog.auto_btn.click if start else dialog._auto_tick)()
        finish_auto(dialog)

    sample(1, True)
    sample(6)
    assert all(len(v) == 1 for v in dialog.samples.values())
    sample(11)
    assert all(len(v) == 1 for v in dialog.samples.values())
    dialog.auto_btn.click()
    dialog._use_lens(rig(), profiles(views), {})
    assert not dialog.placements
    sample(12, True)
    sample(18)
    dialog.auto_btn.click()
    assert len(dialog.placements) == 1 and dialog.origin_index is None
    dialog.next_btn.click()
    assert not dialog.proposal and "原点" in dialog.message.text()
    dialog.set_origin.click()
    dialog.next_btn.click()
    wait(dialog)
    assert not dialog.proposal[1]["scale"] and not dialog.check_btn.isVisible()
    dialog.show_method("board")
    dialog.drop_board.click()
    assert not dialog.placements and dialog.origin_index is None
    dialog.stage.setCurrentIndex(0)
    assert len(dialog.samples["cam01"]) == 1
    dialog.undo_board.click()
    assert not dialog.samples


def test_auto_discards_late_result_and_fails_on_focus_change(flow):
    d, _, views, _, _, _ = flow
    d.show_method("board")
    d.chime.setChecked(False)
    for item in views.values():
        item.update(frame=1, received_s=0.2)
    d.auto_btn.click()
    finish_auto(d)
    for item in views.values():
        item.update(frame=2, received_s=0.8)
    d._auto_tick()
    d.auto_btn.click()
    finish_auto(d)
    assert not d.samples and not d.auto_timer.isActive()
    d.auto_btn.click()
    views["cam02"]["meta"]["focus_diopters"] = 3.0
    finish_auto(d)
    assert not d.auto_timer.isActive() and "对焦" in d.message.text()


def test_frame_setup_joint_reference_comparison_and_undo(flow):
    d, _, views, applied, _, _ = flow
    cams = rig()
    d._use_lens(cams, profiles(views), {})
    d.show_method("board")
    d.next_btn.click()
    wait(d)
    d.joint_btn.click()
    assert d.page == "board" and "实测" in d.message.text()
    d.measured.setChecked(True)
    d.joint_btn.click()
    assert d.page == "scene" and d.joint.isChecked()
    d.scene_layout.setCurrentIndex(2)
    for o, val in zip(d.spans, ["0.18", "0.15", "0.09"]):
        o.setText(val)
    d.fill_points.click()
    d.next_btn.click()
    assert d.scene_coords.shape == (8, 3)
    for k, cam in cams.items():
        d.scene.pixels[k][:] = project(cam, d.scene_coords / 1000).tolist()
    d.next_btn.click()
    wait(d)
    assert d.compare.count() == 2 and not applied
    d.confirmed.setChecked(True)
    d.compare.setCurrentIndex(1)
    assert not d.confirmed.isChecked() and d.proposal[1]["source"] == "实测场景点"
    d.check_btn.click()
    d.next_btn.click()
    for k, cam in cams.items():
        d.reference.pixels[k][:] = project(cam, [[0.01, -0.07, 0.13], [0.17, 0.05, 0.13]]).tolist()
    d.length.setText("200")
    d.next_btn.click()
    assert "other_error_mm" in d.proposal[1]["quality"]["checks"][-1]
    d.compare.setCurrentIndex(0)
    d.confirmed.setChecked(True)
    d.apply_btn.click()
    assert applied[-1][1]["source"] == "标定板与场景点"
    d.undo_btn.click()
    assert applied[-1] == ({}, {})
