"""Uniform timing checks with generated clocks and disjoint visual events."""
from copy import deepcopy

import numpy as np
import pytest

from pose2sim_pipeline_gui import analysis_time as at, timing_estimator as te
from pose2sim_pipeline_gui.capture_control import Clock
from pose2sim_pipeline_gui.capture_media import ClockHistory
from pose2sim_pipeline_gui.realtime_alignment import Track, compare


def streams(rates=(30, 30), length=5, shifts=None):
    rows = []
    for i, hz in enumerate(rates):
        time = np.arange(length*hz, dtype=float) * 1000/hz
        shift = shifts[i] if shifts else 0.
        clock = [dict(segment="active", host_ns=10**12+round((t+shift)*1e6), uncertainty_ns=2_000_000)
                 for t in time]
        rows.append(Track(str(i), time.tolist(), clock, {"timeSource": "sensor_realtime"}))
    return rows


def test_clock_cannot_replay_the_same_echo_or_extrapolate_across_bad_anchors():
    c = Clock()
    for _ in range(5):
        c.add(100, 210, 211, 121)
    assert not c.estimate(180)
    c.add(200, 310, 311, 221)
    c.add(300, 410, 411, 321)
    assert c.estimate(330)["mapping_version"] == 2
    events = [dict(segment="A", host_ns=t, clock=dict(offset=o, uncertainty=1000, mapping_version=2))
              for t, o in ((1_000_000_000, 50_000), (3_000_000_000, 150_000))]
    assert ClockHistory(events).map(2_000_100_000)["host_ns"] == 2_000_000_000
    events[1]["clock"]["offset"] = 40_000_000
    assert not ClockHistory(events).map(2_000_100_000)
    for e in events:
        e["clock"]["uncertainty"] = -1
    assert not ClockHistory(events).map(2_000_100_000)


def test_single_bad_bound_leaves_a_hole_and_does_not_duplicate_or_shift_neighbours():
    pair = streams()
    pair[1].clock[30]["uncertainty_ns"] = 25_000_000
    grid, method = at.time_grid(pair)
    assert method == "mapped_sensor"
    assert grid["indices"][1][29:32] == [29, -1, 31]
    assert grid["indices"][0][29:32] == [29, 30, 31]
    assert grid["complete"] == grid["frames"]-1
    assert grid["excluded_bins"] == 1
    assert grid["worst_clock_bound_ms"] <= 20
    for r in pair[1].clock:
        r["uncertainty_ns"] = 20_000_000
    with pytest.raises(ValueError, match="不确定度"):
        at.time_grid(pair)


def test_only_repair_unsafe_frame_within_its_own_bin():
    pair = streams((30, 90))
    pair[1].clock[90]["uncertainty_ns"] = 25_000_000
    grid, method = at.time_grid(pair)
    assert method == "mapped_sensor" and grid["complete"] == grid["frames"]
    assert grid["rematched_bins"] == 1 and grid["excluded_bins"] == 0
    assert grid["indices"][1][30] in (89, 91)
    assert max(abs(v) for v in grid["delta_ms"][1]) <= 1000/60
    assert all(len(set(row)) == len(row) for row in grid["indices"])


def test_manual_fit_conflict_detected_even_when_held_residual_zero():
    pair = streams()
    report = compare(pair, [[11, 11], [41, 49]], [[81, 85]])
    with pytest.raises(ValueError, match="校时事件之间"):
        at.time_grid(pair, report)


def test_fusion_checks_all_sources_without_double_counting_same_motion():
    ts = streams()
    first = [(10, 1), (45, -1), (118, 1)]
    def observation(delta, name):
        return te._candidate(ts, [first, [(i+delta, d) for i, d in first]], [90, 90], name)
    one = observation(0, "髋")
    two = observation(0, "手")
    report = te.corroborate(ts, [deepcopy(one), two])
    assert report["time_evidence"]["channels"] == ["髋", "手"]
    assert len(report["events"]) == 3 and report["time_evidence"]["held_count"] == 1
    with pytest.raises(ValueError, match="不同偏移"):
        te.corroborate(ts, [one, observation(3, "屏幕")])


def test_recommended_clock_yields_to_conflict_but_not_to_weak_fallback(monkeypatch):
    ts = streams()
    monkeypatch.setattr(te, "automatic_events", lambda *_: None)
    assert te.recommend(None, None, ts) == (True, None, "")
    edges = [(10, 1), (45, -1), (118, 1)]
    candidate = te._candidate(ts, [edges, [(i+3, d) for i, d in edges]], [90, 90], "手")
    auto = te.corroborate(ts, [candidate])
    monkeypatch.setattr(te, "automatic_events", lambda *_: auto)
    sensor, events, issue = te.recommend(None, None, ts)
    assert not sensor and not events and "不一致" in issue
    for row in ts[1].clock:
        row["uncertainty_ns"] = 30_000_000
    assert te.recommend(None, None, ts) == (False, auto, "")


def test_historical_clock_uses_original_nearest_anchor_rule():
    events = [dict(segment="A", host_ns=t, clock=dict(offset=o, uncertainty=1000))
              for t, o in ((1_000_000_000, 50_000), (3_000_000_000, 150_000))]
    assert ClockHistory(events).map(2_000_100_000)["host_ns"] == 2_000_050_000


def test_triangle_uses_only_a_supported_independent_lag():
    from pose2sim_pipeline_gui.sync_selection import check_cycles, UncertainMotion
    x = np.random.default_rng(670).normal(size=160)
    y = np.roll(x, 9)
    check_cycles(y, 5, [(x, -4)])
    check_cycles(y, 6, [(x, -4)])
    check_cycles(y, 5, [(np.zeros(160), 100)])
    with pytest.raises(UncertainMotion, match="时差不一致"):
        check_cycles(y, 7, [(x, -4)])


@pytest.mark.parametrize("hz", [30, 30000/1001])
def test_one_frame_tolerance_on_nonreference_cameras(hz):
    views = streams((30,30,30))
    for t in views:
        t.pts = [i * 1000/hz for i in range(len(t.pts))]
    fit = [[10, 10, 10], [50, 50, 50]]
    at._clock_axes(views, compare(views, fit, [[131,132,131]]))
    with pytest.raises(ValueError, match="相差超过一帧"):
        at._clock_axes(views, compare(views, fit, [[131,132,130]]))


def test_sensor_checks_all_pairs_not_only_relative_to_reference(monkeypatch):
    ts = streams((30, 30, 30))
    checks = [{"channel":"测试", "frames":[{"role":"held", "frames":[90,91,89]}]}]
    monkeypatch.setattr(te, "automatic_events", lambda *_: dict(time_evidence=dict(checks=checks)))
    sensor, report, why = te.recommend(None, None, ts)
    assert not sensor and not report and "不一致" in why


def test_verified_clock_scan_is_opt_in_cached_and_stops_at_unusable_view(tmp_path, monkeypatch):
    ts = streams()
    for n, t in enumerate(ts):
        t.source = tmp_path / str(n)
        t.source.write_bytes(bytes(3-n))
        t.stamp = (t.source.stat().st_size, t.source.stat().st_mtime_ns)
        t.evidence.update(files={"video.mp4": f"test-{n}"}, raw_pts="clock")
    monkeypatch.setattr(te, "_poses", lambda *_: {})
    calls = []
    monkeypatch.setattr(te, "_decode_edges", lambda track, *_: calls.append(track.name) or [])
    assert te.recommend(None,None,ts) == (True,None,"")
    assert not calls
    assert te.recommend(None,None,ts,check_light=True)[0]
    assert calls == ["1"]
    assert te.recommend(None,None,ts)[0]
    assert calls == ["1"]
    ts[1].evidence["raw_pts"] = "changed"
    assert te.recommend(None,None,ts,check_light=True)[0]
    assert calls == ["1","1"]
