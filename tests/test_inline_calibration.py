"""Synthetic images only. No device, project or network is required."""

import json
import os
import time

import cv2
import numpy as np
import pytest
import toml
from PySide6.QtCore import QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QSplitter, QWidget
from test_realtime_calibration import board_image, project, rig, snapshot

from pose2sim_pipeline_gui.inline_panel import present_inline
from pose2sim_pipeline_gui.models import PipelineSettings
from pose2sim_pipeline_gui.project_calibration import ProjectCalibrationPanel
from pose2sim_pipeline_gui.project_calibration_data import (
    auto_points,
    import_parameters,
    objects,
    read_project,
    solve,
)
from pose2sim_pipeline_gui.realtime_calibration_core import (
    camera_table,
    candidate,
    profiles,
)


@pytest.fixture
def gui():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    host = QWidget()
    host.setAttribute(Qt.WA_DontShowOnScreen)
    host.resize(920, 620)
    host.show()
    yield host
    host.close()
    host.deleteLater()
    app.sendPostedEvents(None, QEvent.DeferredDelete)


def spin(p):
    deadline = time.monotonic() + 8
    while p.pending:
        QApplication.processEvents()
        assert time.monotonic() < deadline
        time.sleep(0.005)
    QApplication.processEvents()


def fixture_files(tmp_path):
    cams = rig()
    folder = tmp_path / "calibration"
    ext = folder / "extrinsics"
    ext.mkdir(parents=True, exist_ok=True)
    for key in cams:
        image = np.full((720, 1280, 3), 211, np.uint8)
        cv2.imencode(".png", image)[1].tofile(ext / f"{key}.png")
    path = folder / "rig.toml"
    path.write_text(toml.dumps({k: camera_table(v) for k, v in cams.items()}), encoding="utf-8")
    return cams, path


def test_applying_checked_candidate_uses_callback_only(gui, tmp_path):
    cams, path = fixture_files(tmp_path)
    old = path.read_bytes()
    calls = []
    panel = ProjectCalibrationPanel(tmp_path, PipelineSettings("x"), lambda *args: calls.append(args))
    surface = present_inline(gui, panel)
    spin(panel)
    assert not panel.isWindow() and panel.current.kind == "extrinsics"
    assert panel.sizes == {k: c.size for k, c in cams.items()}
    panel.buttons[1].click()
    panel.use_all.click()
    spin(panel)
    assert panel.proposal and not panel.apply_btn.isEnabled()
    panel.confirmed.setChecked(True)
    panel.apply_btn.click()
    assert len(calls) == 1 and calls[0][1]["source"] == "project-import"
    assert surface.isHidden() and path.read_bytes() == old


def test_mark_undo_hidden_points_and_changed_inputs(gui, tmp_path, monkeypatch):
    cams, path = fixture_files(tmp_path)
    xyz = np.array([[x * 0.09, (y - 1) * 0.1, 0.04 * x * y] for x in range(3) for y in range(3)])
    settings = PipelineSettings("x", scene_points_text=json.dumps(xyz.tolist()))
    calls = []
    p = ProjectCalibrationPanel(tmp_path, settings, lambda *args: calls.append(args))
    present_inline(gui, p)
    spin(p)
    p.buttons[1].click()
    p.use_lens.click()
    spin(p)
    assert p.lenses and p.pages.currentIndex() == 0
    area = p.preview.area()
    QTest.mouseClick(p.preview, Qt.LeftButton, pos=area.center().toPoint())
    assert set(p.current.points) == {0}
    p.hidden.click()
    assert p.current.points[1] is None
    p.undo.click()
    assert 1 not in p.current.points
    p._clear()
    for ix, (name, c) in enumerate(cams.items()):
        assert p.current.name == name
        for j, point in enumerate(project(c, xyz)):
            p._place(None if j == ix else tuple(point))
        p.accept.click()
        spin(p)
    p.fit.click()
    spin(p)
    assert p.proposal, p.message.text()
    result, meta = p.proposal
    assert max(np.linalg.norm(cams[k].center - c.center) for k, c in result.items()) < 0.001
    assert [e["hidden_ids"] for e in meta["quality"]["labels"]["extrinsics"]] == [[1], [2]]
    p.confirmed.setChecked(True)
    path.write_bytes(b"changed")
    p.apply_btn.click()
    assert not calls and not p.confirmed.isChecked() and "变" in p.message.text()
    monkeypatch.setattr("pose2sim_pipeline_gui.project_calibration.confirm", lambda *a: False)
    assert not gui.close() and p.isVisible()
    monkeypatch.setattr("pose2sim_pipeline_gui.project_calibration.confirm", lambda *a: True)
    assert p.close()


@pytest.mark.parametrize("position", ["horizontal", "vertical"])
def test_printed_axes_and_measurement_units(tmp_path, position):
    cams, _ = fixture_files(tmp_path)
    frames, sizes, _ = read_project(tmp_path)
    settings = PipelineSettings("x", calibration_mode="board", extrinsics_board_position=position)
    xyz = objects(settings, "extrinsics")
    assert xyz[0].tolist() == pytest.approx([0.045, -0.045, 0])
    for f in frames:
        f.points = dict(enumerate(project(cams[f.name], xyz)))
        f.approved = True
    (solved, meta), overlay = solve(settings, frames, sizes, cams, {})
    assert meta["vertical"] and meta["scale"] and not meta["floor"]
    for key, c in solved.items():
        assert np.linalg.norm(project(cams[key], xyz) - overlay[key], axis=1).max() < 0.01
        x, y, z = cams[key].center
        assert c.center == pytest.approx([x, -z, y] if position == "vertical" else [x, y, z], abs=0.0005)


def test_resizing_requires_explicit_consent_and_live_eligibility(tmp_path):
    cams = rig()
    expected = {k: (640, 360) for k in cams}
    path = tmp_path / "session.json"
    _, meta = candidate(cams, profiles(snapshot(cams)), "test", {}, scale=True, vertical=True)

    def save():
        path.write_text(json.dumps({"calibration": meta}), encoding="utf-8")

    save()
    with pytest.raises(ValueError, match="视场"):
        import_parameters(path, expected)
    out, details = import_parameters(path, expected, resize=True)
    assert details["quality"]["resized"] and details["quality"]["source_version"] == meta["version"]
    assert out["cam01"].matrix[0, 2] == pytest.approx(cams["cam01"].matrix[0, 2] / 2 - 0.25)
    with pytest.raises(ValueError):
        import_parameters(path, dict(expected, cam01=(640, 370)), resize=True)
    with pytest.raises(ValueError):
        import_parameters(path, dict(expected, cam03=(640, 360)), resize=True)
    meta["vertical"] = False
    save()
    with pytest.raises(ValueError, match="竖直"):
        import_parameters(path, expected, resize=True)
    assert len(import_parameters(path, expected, resize=True, intrinsics_only=True)[0]) == 2


def test_nonblocking_embedded_dialog_does_not_add_splitter_pane(gui):
    splitter = QSplitter(gui)
    splitter.addWidget(QWidget())
    splitter.addWidget(QWidget())
    splitter.setGeometry(10, 20, 650, 440)
    splitter.show()
    d = QDialog(gui)
    surface = present_inline(splitter, d)
    QApplication.processEvents()
    assert not d.isWindow() and splitter.count() == 2 and d.isVisible()
    assert surface.geometry() == splitter.geometry()
    splitter.resize(570, 360)
    QApplication.processEvents()
    assert surface.size() == splitter.size()
    d.reject()
    assert surface.isHidden()


def test_parameter_file_selection_stays_on_page(gui, tmp_path):
    d = QFileDialog(gui, "打开参数", str(tmp_path))
    d.setOption(QFileDialog.DontUseNativeDialog)
    surface = present_inline(gui, d)
    QApplication.processEvents()
    assert not d.isWindow() and d.isVisible()
    assert d.labelText(QFileDialog.Accept) == "打开"
    d.reject()
    assert surface.isHidden()


@pytest.mark.parametrize("problem", ["centre", "focal", "size", "coincident", "infinite"])
def test_import_rejects_unusable_calibration(problem, tmp_path):
    cams = rig()
    values = {k: camera_table(v) for k, v in cams.items()}
    bad = values["cam02"]
    if problem == "centre":
        bad["matrix"][1][2] = -10.0
    elif problem == "focal":
        bad["matrix"][0][0] = 0.0
    elif problem == "size":
        bad["size"] = [720, 1280]
    elif problem == "coincident":
        values["cam02"] = values["cam01"]
    else:
        bad["translation"][0] = float("inf")
    path = tmp_path / "bad.toml"
    path.write_text(toml.dumps(values), encoding="utf-8")
    with pytest.raises(ValueError):
        import_parameters(path, {k: c.size for k, c in cams.items()}, resize=True)


def test_frame_sampling_is_local_and_non_destructive(tmp_path):
    folder = tmp_path / "calibration/intrinsics/cam01"
    folder.mkdir(parents=True)
    video = folder / "lens.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 15, (240, 160))
    try:
        assert writer.isOpened()
        for i in range(32):
            writer.write(np.full((160, 240, 3), i * 5, np.uint8))
    finally:
        writer.release()
    frames, sizes, _ = read_project(tmp_path)
    assert len(frames) >= 10 and sizes == {"cam01": (240, 160)}
    assert abs(float(frames[-1].image().mean()) - frames[-1].index * 5) < 3
    assert list(folder.iterdir()) == [video]


def test_no_unmarked_or_duplicate_slots(tmp_path):
    cams, _ = fixture_files(tmp_path)
    frames, sizes, _ = read_project(tmp_path)
    settings = PipelineSettings("x", calibration_mode="board")
    xyz = objects(settings, "extrinsics")
    for f in frames:
        f.points = dict(enumerate(project(cams[f.name], xyz)))
        f.approved = True
    frames[0].points.pop(4)
    with pytest.raises(ValueError, match="不可见"):
        solve(settings, frames, sizes, cams, {})
    frames[0].points[4] = frames[0].points[5]
    with pytest.raises(ValueError, match="重复"):
        solve(settings, frames, sizes, cams, {})


@pytest.mark.parametrize("kind", ["chess", "charuco"])
def test_machine_numbering_keeps_original_ids(kind):
    settings = PipelineSettings("x", intrinsics_board_type=kind, intrinsic_resolution=4)
    camera = rig()["cam01"]
    measured = auto_points(board_image(camera, kind), settings, "intrinsics")
    expected = project(camera, objects(settings, "intrinsics"))
    assert set(measured) == set(range(28))
    assert sum(v is not None for v in measured.values()) >= 20
    assert max(np.linalg.norm(v - expected[k]) for k, v in measured.items() if v is not None) < 3


def test_manual_calibration_from_intrinsics_to_board(tmp_path):
    cams, _ = fixture_files(tmp_path)
    frames, sizes, _ = read_project(tmp_path)
    settings = PipelineSettings("x", calibration_mode="board", extrinsics_square_size_mm=35)
    xyz = objects(settings, "intrinsics")
    for f in frames.copy():
        f.points = dict(enumerate(project(cams[f.name], xyz)))
        f.approved = True
        for i in range(12):
            rot = cv2.Rodrigues(np.array([0.13 * (i % 4), -0.18 * (i % 3), 0.03 * i]))[0]
            pts = xyz @ rot.T + [0.135 * (i % 4 - 1.5), 0.12 * (i % 3 - 1), 0.01 * i]
            from pose2sim_pipeline_gui.project_calibration_data import Frame

            frame = Frame("intrinsics", f.name, f.path, i, 12)
            frame.points = dict(enumerate(project(cams[f.name], pts)))
            frame.approved = True
            frames.append(frame)
    (out, meta), _ = solve(settings, frames, sizes)
    assert len(meta["quality"]["labels"]["intrinsics"]) == 24
    assert all(np.linalg.norm(cams[k].center - v.center) < 0.005 for k, v in out.items())
