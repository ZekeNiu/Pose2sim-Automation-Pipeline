"""Synthetic observations, no hardware or network. Exercise the same interleaved scheduler as the monitor."""

import csv
import time
from collections import deque
from contextlib import closing
from itertools import combinations, product
from random import Random
from types import SimpleNamespace as NS
from uuid import uuid4

import av
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from test_project_folders import isolated
from pose2sim_pipeline_gui import realtime_vision as vision
from pose2sim_pipeline_gui import realtime_records as records
from pose2sim_pipeline_gui.realtime_capture import Frame, new_measurement
from pose2sim_pipeline_gui.realtime_engine import Timeline
from pose2sim_pipeline_gui.realtime_monitor import Monitor
from pose2sim_pipeline_gui.realtime_review import ReviewDialog, export_skeleton
from pose2sim_pipeline_gui.realtime_session import Session
from pose2sim_pipeline_gui.realtime_views import MetricPanel


A, B = "cam01", "cam02"


def _pose(image, bboxes):
    points = np.full((1, 26, 2), 30.0)
    points[0, 11] = (35, 30)
    points[0, 13] = (40, 55)
    points[0, 15] = (40 + image[0, 0, 0] % 8, 82)
    score = np.full((1, 26), 0.9 if image.any() else 0.0)
    return points, score


@pytest.fixture
def detector(monkeypatch):
    def estimator(options, *args, **kw):
        model = NS(det_model=lambda img: [[0, 0, 90, 95]], pose_model=_pose)
        return NS(options=options, model=model, backend="synthetic")

    monkeypatch.setattr(vision, "PoseEstimator", estimator)


def observation(name, index, t, *, lost=False, segment="segment", source="sensor_realtime"):
    image = np.full((100, 100, 3), 0 if lost else index + 1, np.uint8)
    return Frame(name, index, t, t, segment, image, {"timeSource": source}, 0.002)


def process(engine, frames, reference=A):
    return engine.process(
        {k: f.image for k, f in frames.items()},
        {k: f.stamp for k, f in frames.items()},
        {k: f.index for k, f in frames.items()},
        {},
        reference,
        {k for k, f in frames.items() if f.meta["timeSource"] != "unknown"},
        scale=False,
        vertical=False,
    )


def alternate(engine, origin, pairs=30):
    timeline = Timeline()
    for i in range(pairs * 2):
        now = origin + (i + 1) / 60
        name = A if i % 2 == 0 else B
        timeline.add(name, observation(name, i // 2, now))
        frames, matched = timeline.select(now, {}, A)
        assert list(frames) == [name] and not matched
        yield frames, process(engine, frames)


@pytest.mark.parametrize("mode", ["auto", "2d"])
def test_absent_primary_never_clears_history_or_repeats_a_measurement(detector, mode):
    with closing(vision.Vision(mode=mode, device="cpu")) as engine:
        rows = list(alternate(engine, 100.0))
        main = [r for _, r in rows if r["primary_updated"]]
        assert len(main) == 30 and sum(r["quality"]["segment_changed"] for r in main) == 1
        assert sum("left_knee_deg" in r["metrics"] for r in main) == 30
        assert sum("left_knee_deg_s" in r["metrics"] for r in main) == 29
        for i, (_, result) in enumerate(rows[1::2]):
            assert result["time_s"] is None and not result["metrics"] and not result["primary_updated"]
            assert not result["quality"]["segment_changed"]
            assert "left_knee_deg" in result["metrics2d"][B]
            assert ("left_knee_deg_s" in result["metrics2d"][B]) == bool(i)
        engine.reset_views({B})
        assert "left_knee_deg_s" in process(engine, {A: observation(A, 30, 101.03)})["metrics"]
        lost = process(engine, {A: observation(A, 31, 101.06, lost=True)})
        assert lost["primary_updated"] and not lost["metrics"] and lost["quality"]["segment_changed"]
        restored = process(engine, {A: observation(A, 32, 101.09)})
        assert restored["quality"]["segment_changed"] and "left_knee_deg_s" not in restored["metrics"]
        for i in range(10):
            process(engine, {B: observation(B, 50 + i, 101.1 + i / 30)})
        after_gap = process(engine, {A: observation(A, 33, 101.45)})
        assert "left_knee_deg_s" not in after_gap["metrics"] and after_gap["quality"]["segment_changed"]
        unknown = process(engine, {A: observation(A, 34, 101.48, source="unknown")})
        assert "left_knee_deg" in unknown["metrics"] and "left_knee_deg_s" not in unknown["metrics"]
        assert unknown["quality"]["segment_changed"]
        switched = process(engine, {B: observation(B, 61, 101.49)}, B)
        assert switched["quality"]["segment_changed"] and "left_knee_deg_s" not in switched["metrics"]


def test_alternating_frames_reach_the_real_readout_without_blank_or_duplicate_samples(detector):
    app = QApplication.instance() or QApplication([])
    panel = MetricPanel()
    calls = {A: [], B: []}
    monitor = NS(
        panel=panel,
        session=NS(reference=A, origin=100.0),
        costs=deque(),
        samples=deque(),
        metrics=NS(isChecked=lambda: True),
        three=NS(isChecked=lambda: False),
        tiles={k: NS(image=NS(set_observation=lambda f, *args: calls[f.device].append(f.index))) for k in calls},
    )
    try:
        with closing(vision.Vision(mode="auto", device="cpu")) as engine:
            for i, (frames, result) in enumerate(alternate(engine, 100.0)):
                result["processing_ms"] = 1.0
                Monitor.display(monitor, frames, result)
                assert len(panel.rows) == i // 2 + 1
                assert "left_knee_deg" in panel.rows[-1][1]
        assert all(indices == list(range(30)) for indices in calls.values())
        assert len(panel.graph.samples) == 30
        assert sum("left_knee_deg_s" in values for _, values in panel.rows) == 29
    finally:
        panel.deleteLater()
        app.processEvents()


def test_camera_clock_reset_and_pending_old_result_do_not_remove_an_unaffected_observation():
    t = 51.0
    timeline = Timeline()
    previous = {k: observation(k, 3, t) for k in (A, B)}
    for k, frame in previous.items():
        timeline.add(k, frame)
    incoming, _ = timeline.select(t, {}, A)
    timeline.add(B, observation(B, 4, t + 0.03, source="unknown"))
    assert timeline.revisions == {B: 1}
    assert timeline.buffers[A][-1] is previous[A]
    timeline.drop(B)
    assert timeline.revisions == {B: 2}
    result = dict(
        primary_updated=True,
        space="2d",
        points2d={A: {}, B: {}},
        metrics2d={A: {}, B: {}},
        quality={"views": {A: {}, B: {}}},
    )
    session = Session.__new__(Session)
    session.views = {k: NS(accept=lambda *_: False, issue="", frame=None) for k in (A, B)}
    session.latest, session.ctl = {}, None
    session.timeline, session.epoch, session.reference, session.measure = timeline, 1, A, None
    session.engine = NS(poll=lambda: (incoming, (1, {}), result), ready=False)
    frames, valid = session.observe(True)
    assert set(frames) == set(valid["points2d"]) == set(valid["metrics2d"]) == {A}
    assert session.last_result is valid
    other = dict(primary_updated=False, space="2d", points2d={B: {}})
    session.engine.poll = lambda: ({B: observation(B, 1, t + 0.10)}, (1, timeline.revisions), other)
    assert session.observe(True)[1] is other and session.last_result is valid
    fused = dict(
        space="3d",
        points2d={A: {}, B: {}},
        metrics={"com_x_m": 4.0},
        points3d={"Head": [1.0, 2.0, 3.0]},
        metrics2d={A: {"left_knee_deg": 27.0}, B: {}},
        quality={"group": [A, B], "views": {A: {}, B: {}}, "com": {}},
    )
    session.engine.poll = lambda: (previous.copy(), (1, {}), fused)
    frames, retained = session.observe(True)
    assert list(frames) == [A] and retained["metrics2d"][A] == {"left_knee_deg": 27.0}
    assert not retained["primary_updated"] and not retained["metrics"] and not retained["points3d"]


def capture(legacy=False, omit_primary=False):
    w = new_measurement(["主", "侧"])
    sources = {k: {"device": uuid4().hex, "kind": "phone"} for k in (A, B)}
    journal = records.MotionJournal(w, uuid4().hex, sources, {}, {"mode": "2d"}, False)
    try:
        with closing(vision.Vision(mode="2d", device="cpu")) as engine:
            for i, (frames, result) in enumerate(alternate(engine, journal.origin, 6)):
                if omit_primary and A in frames:
                    continue
                if legacy:
                    result.pop("primary_updated")
                    result["quality"]["segment_changed"] = True
                    for view in result["quality"]["views"].values():
                        view.pop("segment_changed", None)
                    result["metrics"].pop("left_knee_deg_s", None)
                journal.add(result, frames, A, "v1")
            if not omit_primary:
                # Same camera, different track. A true break even in historical data.
                result = process(engine, {A: observation(A, 7, journal.origin + 0.24, lost=True)})
                if legacy:
                    result.pop("primary_updated")
                journal.add(result, {A: observation(A, 7, journal.origin + 0.24, lost=True)}, A, "v1")
    finally:
        assert not journal.finish()
    return journal.root / "session.json"


@pytest.mark.parametrize("legacy", [False, True])
def test_interleaved_journal_projects_true_camera_timestamps_and_export(isolated, detector, tmp_path, legacy):
    session = capture(legacy)
    raw = session.with_name("samples.jsonl")
    original = raw.read_bytes()
    m = records.Measurement(session)
    assert not m.partial and m.events == 13 and m.auxiliary == 6
    assert len(m.data) == 7 and m.breaks == {0, 6}
    assert sum("left_knee_deg_s" in v for _, _, v, _ in m.data) == (0 if legacy else 5)
    assert not m.at(1)["result"]["quality"]["segment_changed"] and not m.data[-1][2]
    side = m.for_camera(B)
    assert len(side.data) == 6 and not side.partial
    assert all(ref == B and "left_knee_deg" in values for _, _, values, ref in side.data)
    assert np.allclose(side.times, np.arange(1, 7) / 30)
    assert np.allclose(m.times[:6], (np.arange(6) * 2 + 1) / 60)
    for channel, length in ((m, 7), (side, 6)):
        path = tmp_path / f"{length}.csv"
        channel.export(path, vision.METRICS)
        with path.open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == length and rows[-1]["连续段"] == ("1" if channel.camera else "2")
    video = tmp_path / "side.mp4"
    review = export_skeleton(m, B, video)
    assert "6/6" in review
    with av.open(str(video)) as clip:
        stamps = [float(f.pts * f.time_base) for f in clip.decode(video=0)]
    assert len(stamps) == 6 and np.allclose(stamps, np.arange(6) / 30, atol=0.0001)
    assert raw.read_bytes() == original


def test_only_auxiliary_data_remains_reviewable(isolated, detector):
    m = records.Measurement(capture(omit_primary=True))
    assert m.camera == B and m.auxiliary == m.events == len(m.data) == 6


@pytest.mark.parametrize("legacy", [False, True])
def test_review_switches_between_exact_source_and_primary_without_inserting_gaps(isolated, detector, legacy):
    session = capture(legacy)
    app = QApplication.instance() or QApplication([])
    dlg = ReviewDialog(None, session)
    dlg.show()

    def loaded():
        deadline = time.monotonic() + 5
        while dlg.loading is not None:
            app.processEvents()
            assert time.monotonic() < deadline, dlg.status.text()
            time.sleep(0.005)

    try:
        loaded()
        assert dlg.index == 0 and dlg.projection.isVisible()
        dlg.slider.setValue(4)
        assert len(dlg.metrics.rows) == 5
        dlg.source.setCurrentIndex(dlg.source.findData(B))
        dlg.projection.setChecked(True)
        loaded()
        assert dlg.measurement.camera == B and dlg.index == 3
        assert dlg.item["reference"] == B and dlg.picture.points
        assert dlg.metrics.rows[-1][0] == pytest.approx(4 / 30)
        assert len(dlg.metrics.rows) == 4
        dlg.projection.setChecked(False)
        loaded()
        assert dlg.measurement.camera is None and len(dlg.measurement.data) == 7
        assert dlg.item["reference"] == A
    finally:
        dlg.close()
        app.processEvents()


def test_mixed_host_and_phone_alignment_uses_the_largest_valid_group():
    timeline = Timeline()
    series = {"a": [(21, 0), (39, 0)], "b": [(17, 9), (32, 4)], "c": [(5, 7), (20, 3)], "d": [(32, 3), (46, 2)]}
    for k, events in series.items():
        for idx, (ms, margin) in enumerate(events):
            t = 1 + ms / 1000
            meta = (
                dict(timeSource="host_receive", manual_offset_s=0.0)
                if k == "a"
                else dict(timeSource="sensor_realtime")
            )
            timeline.add(k, Frame(k, idx, t, t, "s", None, meta, margin / 1000 if k != "a" else np.inf))
    frames, good = timeline.select(1.08, set(series), "a")
    assert good == set(series)
    assert [frames[k].index for k in "abcd"] == [0, 1, 1, 0]
    remaining, group = timeline.select(1.09, set(series), "a")
    assert set(remaining) == group == {"a", "d"}
    assert all(f.index == 1 for f in remaining.values())
    assert timeline.select(1.1, set(series), "a") == ({}, set())


def test_matching_agrees_with_exhaustive_pairwise_gate_including_wide_uncertainty():
    rng = Random(173)
    timeline = Timeline()

    def rank(seq):
        times = [round(frame.stamp * 1000) for frame in seq]
        return (len(seq), min(times), min(times) - max(times), any(f.device == "b" for f in seq))

    for _ in range(250):
        cameras = {}
        for key in "abcd":
            stamps = sorted(rng.sample(range(45), 3))
            cameras[key] = [
                Frame(key, i, t / 1000, t / 1000, "s", None, {}, rng.randrange(0, 20) / 1000)
                for i, t in enumerate(stamps)
            ]
        possible = []
        for combo in product(*[[None] + seq for seq in cameras.values()]):
            group = [f for f in combo if f]
            if len(group) < 2:
                continue
            if all(
                round((abs(a.stamp - b.stamp) + a.margin + b.margin) * 1000) <= 20
                for a, b in combinations(group, 2)
            ):
                possible.append(rank(group))
        actual = list(timeline._match(cameras, "b").values())
        assert (rank(actual) if actual else None) == max(possible, default=None)


def test_alignment_at_nanosecond_boundary_does_not_grant_an_extra_frame():
    def group(delta):
        t = 378021.4
        f = Frame("a", 1, t, t, "s", None, {}, 0.009)
        g = Frame("b", 1, t, t + delta, "s", None, {}, 0.006)
        return Timeline()._match({"a": [f], "b": [g]}, "a")

    assert len(group(0.005)) == 2
    assert not group(0.005000001)
