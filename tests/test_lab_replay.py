"""Regression checks for time matching, rigid display transforms and independent views."""

from threading import Event

import numpy as np
import pytest

from pose2sim_pipeline_gui.lab_replay import recording, matching_indices, nearest_index, Decoder, version
from pose2sim_pipeline_gui.lab_osim import world_vertices


def write_track(path, offset=0):
    lines = [
        "PathFileType\t4\t(X/Y/Z)\ttest.trc",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits",
        "20\t20\t3\t4\tmm",
        "Frame#\tTime\tLHip\t\t\tRHip\t\t\tLKnee\t\t\tLAnkle",
        "\t\tX1\tY1\tZ1\tX2\tY2\tZ2\tX3\tY3\tZ3\tX4\tY4\tZ4",
    ]
    for frame in [40, 41, 42]:
        x = frame * 10
        lines.append(
            "\t".join(
                map(str, [frame, frame / 20 + offset, x, 1200, 0, x + 100, 1200, 0, x, 800, 0, x, 480, 0])
            )
        )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_arbitrary_frame_and_exact_timestamp_pairing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = write_track(tmp_path / "one.trc")
    stop = Event()
    track = recording(path.name, stop)
    assert track.track == path and track.raw_ids == [40, 41, 42]
    assert np.allclose(track.times, [2, 2.05, 2.1])
    assert [nearest_index(track.times, t) for t in [2.04, 2.08, 1, 3]] == [1, 2, 0, 2]
    assert matching_indices([2, 2.01, 2.10, 2.2], path, stop) == [40, None, 42, None]
    assert matching_indices([2], tmp_path / "missing", stop) == [None]
    stamp = version(path)
    write_track(path, offset=1)
    assert version(path) != stamp and matching_indices([3, 3.05], path, stop) == [None, None]
    assert recording(path, stop).raw_ids == [None] * 3


def test_decoder_consolidates_and_tags_each_request(tmp_path, monkeypatch):
    decoder = Decoder(tmp_path, None)
    monkeypatch.setattr(decoder, "_read", lambda *key: (key, {}))
    try:
        for index in range(17):
            decoder.request(index, index / 10, None, [0], False)
        decoder.poll()
        first = decoder.future
        assert first.result(3)[0][0] == 16
        decoder.request(16, 1.6, None, [1], True)
        previous = decoder.poll()
        assert previous[0] != decoder.last_key
        assert decoder.future.result(3)[0] == decoder.last_key
        assert decoder.poll()[0][3:] == ((1,), True)
    finally:
        decoder.close()


def test_axis_labels_have_clearance_on_asymmetric_ranges():
    pytest.importorskip("PySide6")
    from pose2sim_pipeline_gui.lab_canvas import scale_ticks

    for lo, hi in ((-19.1, 1.4), (-0.2, 267), (0, 300), (-120, 110)):
        labels = scale_ticks(lo, hi, 55)
        assert min(np.diff(labels)) * 55 / (hi - lo) >= 20
    assert scale_ticks(-5, 8, 110) == (-5, 0, 8)
    assert scale_ticks(-5, 8, 16) == (-5, 8)


def test_orbit_rigidly_rotates_every_bone_without_changing_pose():
    pytest.importorskip("PySide6")
    from pose2sim_pipeline_gui.lab_canvas import Orbit

    rng = np.random.default_rng(893)
    orbit = Orbit()
    transforms = np.tile(np.eye(4)[:3, :], (2, 4, 1, 1))
    transforms[:, :, :, 3] = rng.normal(size=(2, 4, 3))
    data = dict(poses=transforms, vertices=rng.normal(size=(23, 3, 3)), group=np.arange(23) % 4)
    frame = world_vertices(data, 1)
    vertices = frame.reshape(-1, 3)

    def distances(points):
        return np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)

    before = distances(vertices)
    for yaw, pitch in rng.uniform([-12, -1.4], [12, 1.4], size=(50, 2)):
        orbit.yaw, orbit.pitch = yaw, pitch
        matrix = orbit.rotation()
        assert np.allclose(matrix.T @ matrix, np.eye(3), atol=2e-7)
        assert np.linalg.det(matrix) == pytest.approx(1)
        assert np.allclose(distances(vertices @ matrix.T), before, atol=2e-6)
    assert np.array_equal(world_vertices(data, 1), frame)


def test_toggle_swap_scrub_and_step(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication
    from pose2sim_pipeline_gui.lab_studio import Studio

    app = QApplication.instance() or QApplication([])
    studio = Studio(None)
    try:
        studio.trial = tmp_path
        (tmp_path / "pose-3d").mkdir()
        path = write_track(tmp_path / "pose-3d/test.trc")
        studio.reload()
        studio.caption = "关键点骨架"
        studio.ready(recording(path, Event()))
        assert studio.index == 0 and studio.slider.isEnabled()
        studio.slider.setValue(2)
        assert studio.index == 2 and studio.graph.cursor == pytest.approx(2.10)
        studio.toggle_play()
        assert studio.playing and studio.index == 0
        studio.step(1)
        assert studio.index == 1 and not studio.playing
        deck = studio.deck
        deck.configure(["A", "B", "C"])
        deck.toggle(2, True)
        deck.swap(0, 2)
        assert [deck.cams.widget(i).key for i in range(3)] == [2, 1, 0]
        deck.swap(-1, 1)
        assert deck.row.indexOf(deck.main) == 0
        deck.toggle(-1, False)
        for i in (2, 0, 1):
            deck.toggle(i, False)
        assert not deck.main.isHidden()
        deck.reset()
        assert deck.visible == [0, 1] and deck.row.indexOf(deck.main) == 1
    finally:
        studio.shutdown()
        studio.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()
