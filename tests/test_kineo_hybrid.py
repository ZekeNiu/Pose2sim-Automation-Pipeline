"""Project-side calibration contract. No Kineo checkout, camera, or network required."""

from dataclasses import replace
from pathlib import Path
from threading import Event
from copy import deepcopy

import cv2
import numpy as np
import pytest
import toml

from pose2sim_pipeline_gui import kineo_bridge as kb
from pose2sim_pipeline_gui.kineo_geometry import compare, evaluate
from pose2sim_pipeline_gui.kineo_board import BoardSettings, board_clips, _extract


def manufactured_views():
    cameras = {}
    xyz = np.random.default_rng(34).uniform([-1, -1, 4], [1, 1, 6], (12 * 17, 3))
    observations = np.ones((12, 3, 17, 3))
    for index in range(3):
        k = np.array([[870.0 + index, 0, 640], [0, 860, 360], [0, 0, 1]])
        d = np.array([0.011, -0.012, 0.002, 0.003, 0.0001])
        r = np.array([0.015, -0.022, 0.01])
        t = np.array([1.0 - index, 0.01 * index, 0.0])
        name = f"cam{index + 1:02d}"
        cameras[name] = dict(
            name=name,
            matrix=k.tolist(),
            distortions=d.tolist(),
            rotation=r.tolist(),
            translation=t.tolist(),
            size=[1280, 720],
        )
        uv = cv2.projectPoints(xyz, r, t, k, d)[0]
        observations[:, index, :, :2] = uv.reshape(-1, 17, 2)
    return cameras, observations


@pytest.fixture()
def project(tmp_path):
    trial = tmp_path.resolve() / "trial"
    (trial / "videos").mkdir(parents=True)
    for i in ("01", "02", "03"):
        (trial / "videos" / f"cam{i}.mp4").write_bytes(b"demo")
        folder = trial / "calibration" / "intrinsics" / f"cam{i}"
        folder.mkdir(parents=True)
        (folder / f"cam{i}_intrinsics.mp4").write_bytes(b"board")
    return trial


def test_reference_in_different_order_compares_same_observations():
    solution, held = manufactured_views()
    held[0, 0, :3, 2] = 0
    reference = deepcopy(dict(reversed(solution.items())))
    reference["cam02"]["translation"][1] += 0.035
    result = compare(solution, reference, held)
    assert list(result) == list(solution)
    assert result["cam01"]["count"] == 201
    assert result["cam02"]["count"] == 204
    assert all(row["candidate"]["p95_px"] < 1e-5 for row in result.values())
    assert result["cam02"]["reference"]["median_px"] > 1
    assert evaluate(solution, held)["cam01"]["count"] == 201


def test_reference_uses_intersection_of_positive_depth_samples():
    solution, held = manufactured_views()
    # One bad detection behind both sets of cameras is excluded.
    held[0, :, :2, :2] = held[0, ::-1, :2, :2].copy()
    result = compare(solution, solution, held)
    assert all(s["available"] == 204 and s["count"] == 202 for s in result.values())


def test_broken_reference_does_not_change_solution_or_allow_bad_comparison(tmp_path):
    solution, held = manufactured_views()
    old = deepcopy(solution)
    old["cam02"]["size"][0] -= 8
    ref = tmp_path / "ref.toml"
    ref.write_text(toml.dumps(old))
    report = kb._comparison(solution, ref, held)
    assert "分辨率" in report["unavailable"] and "cameras" not in report
    assert all(stat["median_px"] < 1e-5 for stat in evaluate(solution, held).values())
    old = deepcopy(solution)
    for entry in old.values():
        entry["translation"] = [0, 0, 0]
    with pytest.raises(ValueError, match="独立机位"):
        compare(solution, old, held)


def test_reference_names_not_file_order_and_no_secret_fallback(project):
    cameras, _ = manufactured_views()
    ref = project / "calibration/intrinsics_only.toml"
    ref.write_text(toml.dumps({f"view{index}": c for index, c in enumerate(cameras.values())}))
    opts = kb.KineoOptions(1, "known", "sync")
    assert kb._reference(project, opts) == ref
    assert kb._camera_table(ref) == cameras
    other = ref.with_name("newer.toml")
    other.touch()
    with pytest.raises(ValueError, match="多份"):
        kb._reference(project, opts)
    opts = replace(opts, reference=ref.name)
    assert kb._reference(project, opts) == ref
    with pytest.raises(ValueError, match="不存在"):
        kb._reference(project, replace(opts, reference="../elsewhere.toml"))
    old = kb._snapshot(project, opts, Event())
    ref.write_text("changed=true")
    assert old != kb._snapshot(project, opts, Event())
    ref.write_text(toml.dumps({"one": cameras["cam01"], "two": cameras["cam01"]}))
    with pytest.raises(ValueError, match="重复"):
        kb._camera_table(ref)


def test_board_inputs_in_snapshot_but_unused_images_do_not_affect_it(project):
    board = BoardSettings("chess", (4, 7), 35.0, 5)
    opts = kb.KineoOptions(2.1, "board", "sync", board=board)
    clips = board_clips(project, kb._videos(project))
    assert len(clips) == 3
    old = kb._snapshot(project, opts, Event())
    (clips[0].parent / "old.png").write_bytes(b"stale")
    assert old == kb._snapshot(project, opts, Event())
    assert old != kb._snapshot(project, replace(opts, board=replace(board, size_mm=30)), Event())
    clips[0].write_bytes(b"changed")
    assert old != kb._snapshot(project, opts, Event())
    with pytest.raises(ValueError, match="不一致"):
        board_clips(project, kb._videos(project)[:2])
    clips[0].unlink()
    with pytest.raises(ValueError, match="内参录像"):
        board_clips(project, kb._videos(project))


def test_preserve_original_intrinsic_precision_and_detect_upstream_changes():
    result, _ = manufactured_views()
    supplied = list(deepcopy(result).values())
    result["cam01"]["distortions"][0] += 1e-9
    kb._locked_intrinsics(supplied, result)
    assert result["cam01"]["distortions"] == supplied[0]["distortions"]
    changed = deepcopy(result)
    changed["cam02"]["matrix"][0][0] += 1.0
    with pytest.raises(ValueError, match="固定内参"):
        kb._locked_intrinsics(supplied, changed)


def test_sensor_dimensions_checked_before_board_detection(tmp_path):
    movie = tmp_path / "cam01.mp4"
    writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (128, 96))
    if not writer.isOpened():
        pytest.skip("No test MP4 encoder")
    try:
        for _ in range(15):
            writer.write(np.zeros((96, 128, 3), np.uint8))
    finally:
        writer.release()
    with pytest.raises(ValueError, match="分辨率"):
        _extract(movie, tmp_path / "bad", [96, 128])
    _extract(movie, tmp_path / "ok", [128, 96])
    assert len(list((tmp_path / "ok").glob("*.png"))) == 10


def test_panel_disables_ambiguous_reference_and_uses_board(project, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import QEvent, QCoreApplication
    from pose2sim_pipeline_gui.kineo_ui import KineoPanel

    app = QApplication.instance() or QApplication([])
    (project / "calibration/first.toml").touch()
    (project / "calibration/second.toml").touch()
    monkeypatch.setattr(kb.runtime, "KINEO", project)
    (project / "kineo").mkdir()
    monkeypatch.setattr(kb.runtime, "PYTHON", Path(__file__))
    board = BoardSettings("charuco", (4, 7), 35.0, 5)
    panel = KineoPanel(project, board_reader=lambda: board)
    try:
        panel.distance.setText("2.1")
        assert not panel.start_btn.isEnabled() and "多份" in panel.status.text()
        panel.reference.setCurrentIndex(1)
        assert panel.start_btn.isEnabled()
        panel.intrinsics.setCurrentIndex(2)
        assert "ChArUco" in panel.board_summary.text()
        assert panel.start_btn.isEnabled()
        assert not panel.reference.isHidden()
        cameras, held = manufactured_views()
        stats = evaluate(cameras, held)
        opts = kb.KineoOptions(2.1, "board", "video", "first.toml", board)
        panel._candidate = kb.Candidate(
            project,
            project / "calibration",
            "sign",
            opts,
            stats,
            "hash",
            dict(cameras=compare(cameras, cameras, held)),
            dict(cameras={n: dict(rms_px=0.2) for n in cameras}),
        )
        panel.refresh()
        assert panel.grid.itemAtPosition(1, 3).widget().text() == "0.00 / 0.00"
        panel.reference.setCurrentIndex(2)
        assert panel._candidate is None and panel.apply_btn.isHidden()
    finally:
        panel.close()
        panel.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
