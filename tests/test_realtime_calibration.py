"""Synthetic geometry, existing TOML and the live non-modal dialog."""

from __future__ import annotations

from copy import deepcopy
import json
import os
import time

import cv2
import numpy as np
import pytest
import toml

from pose2sim_pipeline_gui.live_geometry import Camera
from pose2sim_pipeline_gui.realtime_calibration_core import (
    camera_issues,
    camera_table,
    candidate,
    check_reference,
    match_parameters,
    profiles,
    read_parameters,
    restore_cameras,
    usable_cameras,
)
from pose2sim_pipeline_gui.realtime_calibration_fit import (
    Detection,
    Target,
    detect,
    fit_board,
    fit_intrinsics,
    fit_motion,
    fit_scene,
    motion_sample,
)


def camera(center=(0.0, 0.0, 1.0), angle=0.0):
    k = np.array([[1000.0, 0.0, 640.0], [0.0, 1000.0, 360.0], [0.0, 0.0, 1.0]])
    r = np.diag([1.0, -1.0, -1.0]) @ cv2.Rodrigues(np.array([0.0, angle, 0.0]))[0]
    return Camera((1280, 720), k, np.zeros(5), np.column_stack((r, -r @ center)), np.array(center))


def rig():
    return {"cam01": camera((-0.22, 0.0, 1.0), 0.32), "cam02": camera((0.51, -0.06, 1.0), -0.35)}


def project(cam, xyz):
    return cv2.projectPoints(
        np.asarray(xyz, float), cam.extrinsic[:, :3], cam.extrinsic[:, 3], cam.matrix, cam.distortion
    )[0].reshape(-1, 2)


def snapshot(cams):
    return {
        name: dict(
            device=name,
            segment="A",
            mode="phone",
            config={"width": 1920, "height": 1080, "lens": "0", "zoom": 1.0, "token": "private"},
            meta=dict(physicalLens="0", focus_diopters=1.0, crop="0 0 4000 3000"),
            image=np.zeros((720, 1280, 3), np.uint8),
            time_s=1.0,
            trusted_time=True,
        )
        for name in cams
    }


def test_scoped_snapshot_export_reopen_and_reconnect(tmp_path):
    cams = rig()
    views = snapshot(cams)
    _, meta = candidate(cams, profiles(views), "test", {}, scale=True)
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(meta), encoding="utf-8")
    assert "private" not in path.read_text()
    restored, old, digest = read_parameters(path)
    assert len(digest) == 64
    assert len(usable_cameras(restored, old, views)) == 2
    changes = [
        {"device": "same-size-replacement"},
        {"segment": "B"},
        {"moved": 1},
        {"stale": True},
        {"image": np.zeros((120, 640, 3), np.uint8)},
    ]
    for key, value in [
        ("config", {"lens": "another"}),
        ("config", {"mirror": True}),
        ("config", {"focusLockLost": True}),
        ("config", {"stabilize": True}),
        ("meta", {"physicalLens": "alternate"}),
        ("meta", {"focus_diopters": 1.5}),
        ("meta", {"crop": "100 150 3300 2700"}),
    ]:
        changes.append({key: dict(views["cam01"][key], **value)})
    for change in changes:
        changed = {**views, "cam01": {**views["cam01"], **change}}
        assert set(camera_issues(cams, old, changed)) == {"cam01"}
        assert set(usable_cameras(cams, old, changed)) == {"cam02"}
    views["cam01"]["segment"] = "B"
    assert len(match_parameters(restored, old, profiles(views))) == 2
    views["cam01"]["moved"] = 1
    with pytest.raises(ValueError, match="移动"):
        match_parameters(restored, old, profiles(views))
    assert len(match_parameters(restored, old, profiles(views), only_lens=True)) == 2
    views["cam01"]["device"] = "other"
    with pytest.raises(ValueError, match="设备"):
        match_parameters(restored, old, profiles(views), only_lens=True)
    with pytest.raises(ValueError):
        restore_cameras({**old, "scale": "false"})


def test_import_and_field_of_view(tmp_path):
    cams = rig()
    external = {k.replace("cam", "view"): camera_table(cam) for k, cam in cams.items()}
    file = tmp_path / "CameraArray.toml"
    file.write_text(toml.dumps(external), encoding="utf-8")
    original = file.read_bytes()
    parsed, old, _ = read_parameters(file)
    settings = profiles(snapshot(cams))
    with pytest.raises(ValueError, match="同名"):
        match_parameters(parsed, old, settings)
    mapping = {"cam01": "view01", "cam02": "view02"}
    settings["cam01"]["size"] = [640, 360]
    with pytest.raises(ValueError):
        match_parameters(parsed, old, settings, mapping=mapping)
    adjusted = match_parameters(parsed, old, settings, mapping=mapping, resize=True)
    assert adjusted["cam01"].matrix[0, 2] == pytest.approx(319.75)
    settings["cam01"]["size"] = [640, 480]
    with pytest.raises(ValueError):
        match_parameters(parsed, old, settings, mapping=mapping, resize=True)
    assert file.read_bytes() == original


def test_prepare_changes_session_then_explicit_review_requires_stable_view():
    cams = rig()
    snap = snapshot(cams)
    for v in snap.values():
        v["config"]["lockFocus"] = False
        v["meta"].update(rotation=90, lens="0", focal_mm=5.0, zoomRatio=1.0)
    _, old = candidate(cams, profiles(snap), "board", {}, scale=True)
    for v in snap.values():
        v.update(segment="ready")
        v["config"].update(lockFocus=True, focalLength=5.0)
    assert not usable_cameras(cams, old, snap)
    ready = profiles(snap)
    checked = match_parameters(cams, old, ready)
    _, new = candidate(checked, ready, "reviewed", {}, scale=old["scale"])
    assert len(usable_cameras(cams, new, snap)) == 2
    snap["cam01"]["meta"]["focus_diopters"] = 1.2
    with pytest.raises(ValueError, match="对焦"):
        match_parameters(cams, old, profiles(snap))
    assert set(usable_cameras(cams, new, snap)) == {"cam02"}


def board_image(cam, kind):
    ar = cv2.aruco
    code = ar.DICT_APRILTAG_36h11 if kind == "april" else ar.DICT_4X4_250
    dictionary = ar.getPredefinedDictionary(code)
    if kind == "charuco":
        raw = ar.CharucoBoard((8, 5), 1.0, 0.75, dictionary).generateImage((800, 500))
    elif kind == "chess":
        raw = np.kron((np.indices((5, 8)).sum(axis=0) % 2) * 255, np.ones((100, 100))).astype("uint8")
    else:
        raw = ar.generateImageMarker(dictionary, 3, 200)
    h, w = raw.shape
    corners = np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]], dtype=np.float32)
    xyz = np.column_stack((corners * [0.00035, -0.00035], np.zeros(4)))
    transform = cv2.getPerspectiveTransform(corners, project(cam, xyz).astype("f"))
    image = cv2.warpPerspective(raw, transform, cam.size, borderValue=255)
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("kind", ["charuco", "chess", "aruco", "april"])
def test_physical_board_detection(kind):
    cams = rig()
    target = Target(kind=kind, mm=35.0 if kind in ("charuco", "chess") else 70.0)
    views = {k: detect(board_image(c, kind), target) for k, c in cams.items()}
    assert all(len(v.uv) >= 4 for v in views.values())
    fitted, quality = fit_board(cams, [views])
    assert quality["placements"] == 1
    for key, cam in fitted.items():
        assert np.linalg.norm(cam.center - cams[key].center) < 0.08


def test_isolated_chess_pythonw_and_original_pixels(monkeypatch):
    import sys
    from pathlib import Path

    other = Path(sys.executable).with_name("pythonw.exe")
    if other.is_file():
        monkeypatch.setattr(sys, "executable", str(other))
    cam = camera((-.22, 0., 1.), .32)
    image = board_image(cam, "chess")
    threads = cv2.getNumThreads()
    runtime = os.environ.get("OPENCV_OPENCL_RUNTIME")
    observation = detect(image, Target(kind="chess"))
    assert observation.uv.shape == (28, 2)
    assert np.linalg.norm(observation.uv - project(cam, observation.xyz), axis=1).max() < 1.5
    assert cv2.getNumThreads() == threads and os.environ.get("OPENCV_OPENCL_RUNTIME") == runtime


def test_chess_detector_interruption_preserves_previous_placements(monkeypatch):
    import subprocess
    from PySide6.QtWidgets import QApplication
    from pose2sim_pipeline_gui import realtime_calibration_fit as fit
    from pose2sim_pipeline_gui.realtime_calibration import CalibrationDialog

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    cams = rig()
    snap = snapshot(cams)
    for key, c in cams.items():
        snap[key]["image"] = board_image(c, "chess")
    dlg = CalibrationDialog(None, None, lambda: snap, lambda *_: None)
    dlg.kind.setCurrentIndex(dlg.kind.findData("chess"))

    def capture():
        dlg._capture()
        until = time.monotonic() + 9
        while dlg.pending and time.monotonic() < until:
            app.processEvents()
            time.sleep(.01)
        assert not dlg.pending and dlg.pages.isEnabled()

    capture()
    assert len(dlg.placements) == 1, dlg.message.text()
    previous = dlg.placements[0]
    run = subprocess.run
    attempts = iter(("timeout", "crash", "crash", "ok"))

    def simulate(command, **kwargs):
        assert kwargs["env"]["OPENCV_OPENCL_RUNTIME"] == "disabled"
        assert 0 < kwargs["timeout"] <= 3
        attempt = next(attempts)
        if attempt == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if attempt == "crash":
            raise subprocess.CalledProcessError(-2005270523, command)
        return run(command, **kwargs)

    monkeypatch.setattr(fit.subprocess, "run", simulate)
    capture()
    assert "超时" in dlg.message.text() and "中断" in dlg.message.text()
    assert [len(items) for items in dlg.samples.values()] == [1, 1]
    capture()
    assert len(dlg.placements) == 1 and dlg.placements[0] is previous
    assert [len(items) for items in dlg.samples.values()] == [1, 2]
    assert "cam01" in dlg.message.text()
    dlg.close()


def test_multiple_board_positions_intrinsics_and_holdout():
    cams = rig()
    xyz = np.array([[i * 0.035, -j * 0.035, 0.0] for i in range(1, 8) for j in range(1, 5)])
    samples = []
    for i in range(12):
        r = cv2.Rodrigues(np.array([0.13 * (i % 4), -0.18 * (i % 3), 0.03 * i]))[0]
        positions = xyz @ r.T + [0.135 * (i % 4 - 1.5), 0.12 * (i % 3 - 1), 0.01 * i]
        samples.append({k: Detection(xyz, project(c, positions)) for k, c in cams.items()})
    cam, q = fit_intrinsics((1280, 720), [s["cam01"] for s in samples])
    assert cam.matrix[0, 0] == pytest.approx(1000.0, abs=0.01)
    with pytest.raises(ValueError, match="覆盖"):
        fit_intrinsics((1280, 720), [samples[0]["cam01"]] * 10)
    fitted, report = fit_board(cams, samples[:3])
    assert report["placements"] == 3
    reference = np.array([[0.0, 0.0, 0.07], [0.16, 0.12, 0.07]])
    points = {k: project(c, reference).tolist() for k, c in cams.items()}
    first_board_origin = np.array([-0.135 * 1.5, -0.12, 0.0])
    check = check_reference(fitted, points, 200.0, (reference - first_board_origin) * 1000)
    assert abs(check["error_mm"]) < 0.001
    assert max(check["position_error_mm"]) < 0.001
    assert q["rms_px"] < 0.01
    with pytest.raises(ValueError):
        check_reference(fitted, points, -50)


@pytest.mark.parametrize("planar", [True, False])
def test_scene_calibration(planar):
    cams = rig()
    xyz = np.array(
        [[x * 0.09, (y - 1) * 0.1, 0 if planar else (0.04 * x * y)] for x in range(3) for y in range(3)]
    )
    points = {k: project(cam, xyz).tolist() for k, cam in cams.items()}
    results, detail = fit_scene(cams, points, xyz * 1e3)
    assert len(detail["scene_mm"]) == 9
    for name, c in results.items():
        assert np.linalg.norm(c.center - cams[name].center) < 0.0001
    points["cam01"].pop()
    with pytest.raises(ValueError):
        fit_scene(cams, points, xyz * 1e3)


def test_motion_time_gates_relative_metric_and_degeneracy():
    cams = rig()
    cams["cam03"] = camera((0.15, 0.3, 1.0), 0.02)
    snap = snapshot(cams)
    origin = profiles(snap)
    groups = []
    rng = np.random.default_rng(713)
    for i in range(40):
        xyz = rng.uniform([0.01, -0.09, 0.0], [0.22, 0.12, 0.2], size=(16, 3))
        for k, cam in cams.items():
            snap[k].update(time_s=i / 25.0, points2d=dict(enumerate(project(cam, xyz))))
        groups.append(motion_sample(snap, origin, groups[-1] if groups else None))
    assert motion_sample(snap, origin, groups[-1]) is None
    snap["cam02"]["time_s"] += 0.01
    for value in snap.values():
        value["uncertainty_s"] = 0.006
    assert motion_sample(snap, origin) is None
    snap["cam02"]["time_s"] += 0.02
    assert motion_sample(snap, origin) is None
    snap["cam01"]["trusted_time"] = False
    with pytest.raises(ValueError, match="校时"):
        motion_sample(snap, origin)
    base = np.linalg.norm(cams["cam01"].center - cams["cam02"].center)
    for length in (base, None):
        fitted, report = fit_motion(cams, groups, length)
        assert report["held_out_groups"] == 10
        assert report["baseline_m"] == length
        assert np.linalg.norm(fitted["cam02"].center) == pytest.approx(length or 1)
        assert max(v["p95_px"] for v in report["held_out"].values()) < 0.1
    for group in groups:
        group["cam02"] = deepcopy(group["cam01"])
    with pytest.raises(ValueError, match="深度"):
        fit_motion(cams, groups)


def test_dialog_import_apply_undo_preserves_files(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt
    from pose2sim_pipeline_gui.realtime_calibration import CalibrationDialog

    app = QApplication.instance() or QApplication([])
    cams = rig()
    observed = snapshot(cams)
    path = tmp_path / "calibration" / "Calib.toml"
    path.parent.mkdir()
    path.write_text(toml.dumps({k: camera_table(v) for k, v in cams.items()}))
    original = path.read_bytes()
    applied = []
    dialog = CalibrationDialog(None, tmp_path, lambda: observed, lambda *args: applied.append(args))
    dialog.setAttribute(Qt.WA_DontShowOnScreen)
    dialog.show()
    dialog._read(path)
    deadline = time.monotonic() + 4.0
    while dialog.pending and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert not dialog.pending
    dialog._prepare_import(True)
    assert not dialog.proposal
    dialog.accept_lens.setChecked(True)
    dialog._prepare_import(True)
    assert not dialog.apply_btn.isEnabled()
    dialog.confirmed.setChecked(True)
    observed["cam02"]["device"] = "changed"
    dialog.apply_btn.click()
    assert not applied
    observed["cam02"]["device"] = "cam02"
    dialog.confirmed.setChecked(True)
    dialog.apply_btn.click()
    assert len(applied) == 1 and not applied[0][1]["scale"]
    dialog.undo_btn.click()
    assert applied[-1] == ({}, {})
    dialog.close()
    assert path.read_bytes() == original


def test_dialog_static_pair_independent_clicks_after_ready():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from pose2sim_pipeline_gui.realtime_calibration import CalibrationDialog

    app = QApplication.instance() or QApplication([])
    cams = rig()
    snap = snapshot(cams)
    for key, cam in cams.items():
        snap[key]["image"] = board_image(cam, "charuco")
    applied = []
    dlg = CalibrationDialog(None, None, lambda: snap, lambda *args: applied.append(args))
    dlg.setAttribute(Qt.WA_DontShowOnScreen)
    dlg.show()
    dlg._use_lens(cams, profiles(snap), {})
    dlg.measured.setChecked(True)

    def finish():
        deadline = time.monotonic() + 4.0
        while dlg.pending and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert not dlg.pending

    dlg._capture()
    finish()
    dlg._board()
    finish()
    assert dlg.proposal, dlg.message.text()
    dlg.confirmed.setChecked(True)
    dlg.apply_btn.click()
    for v in snap.values():
        v["segment"] = "ready"
    dlg._reuse()
    dlg.accept_lens.setChecked(True)
    dlg._prepare_import(True)
    assert dlg.proposal[1]["quality"]["rechecked_changes"]["cam01"] == ["segment"]
    dlg.confirmed.setChecked(True)
    dlg.apply_btn.click()
    assert len(applied) == 2
    dlg.tab_buttons[-1].click()
    dlg._freeze()
    app.processEvents()
    image = dlg.reference.preview
    reference = np.array([[0.0, 0.0, 0.07], [0.16, 0.12, 0.07]])
    for k, c in cams.items():
        dlg.reference.view.setCurrentText(k)
        app.processEvents()
        area = image.area()
        if area.x() > 1:
            QTest.mouseClick(image, Qt.LeftButton, pos=QPoint(1, 15))
            assert not image.points
        for x, y in project(c, reference):
            QTest.mouseClick(
                image,
                Qt.LeftButton,
                pos=QPoint(
                    round(area.x() + (x + 0.5) * area.width() / 1280),
                    round(area.y() + (y + 0.5) * area.height() / 720),
                ),
            )
        assert len(image.points) == 2
    dlg.length.setText("200")
    dlg._verify()
    assert abs(dlg.proposal[1]["quality"]["checks"][0]["error_mm"]) < 15.0
    assert not dlg.reference.frames
    dlg.on_apply = lambda *_: (_ for _ in ()).throw(OSError("disk"))
    dlg.confirmed.setChecked(True)
    dlg.apply_btn.click()
    assert dlg.current[1]["version"] == applied[1][1]["version"]
    dlg.close()
