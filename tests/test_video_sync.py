"""Timing regressions using only generated observations, images and point files."""
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from pose2sim_pipeline_gui import analysis_time as clock, sync_selection as sync, timing_estimator as estimator
from pose2sim_pipeline_gui.analysis_flow import before_analysis, TimingPanel, TimingRecordPanel
from pose2sim_pipeline_gui.workspace import ProjectWorkspace
from test_analysis_handoff import movie
from test_analysis_options import generate_trial
from test_project_folders import isolated
from test_realtime_alignment import tracks
from test_timing_flow import clips, Host, wait


def test_offset_is_supported_by_the_reported_peak():
    x = np.zeros(60)
    x[42:49] = [1, 2, 3, 4, 2, 2, 1]
    for delay in (0, 4, -5):
        y = np.roll(x, delay)
        y[3:5] = np.nan
        offset, peak, lags, r = sync.motion_lag(x, y, 30)
        assert offset == delay and peak == pytest.approx(1.)
        assert r[lags == -offset][0] == peak
        assert np.isnan(r).any()
    with pytest.raises(sync.UncertainMotion, match="共同运动"):
        sync.motion_lag(x, x * 0, 30)
    with pytest.raises(sync.UncertainMotion, match="相似动作"):
        sync.motion_lag(np.tile(x, 4), np.tile(x, 4), 120)


@pytest.mark.parametrize("delay", [12, -11])
def test_recheck_both_search_limits_even_for_a_high_peak(delay):
    x = np.random.default_rng(730).normal(size=100)
    y = np.roll(x, delay)
    with pytest.raises(sync.UncertainMotion, match="边界"):
        sync.motion_lag(x, y, 12)  # upstream search interval is [-12, 12)
    assert sync.motion_lag(x, y, 13)[0] == delay


def test_stationary_ends_do_not_shrink_the_search_bounds():
    x = np.zeros(60)
    x[-1] = 1
    offset, peak, _, scores = sync.motion_lag(x, x, 30)
    assert np.isfinite(scores).sum() == 1
    assert offset == 0 and peak == pytest.approx(1.)


def test_usable_pairwise_peaks_can_have_too_little_joint_overlap():
    ref = (0, 120)
    for span in ((48, 168), (-48, 72)):
        sync.check_joint_support([ref, span])
    with pytest.raises(sync.UncertainMotion, match="共同动作过短"):
        sync.check_joint_support([ref, (48, 168), (-48, 72)])
    sync.check_joint_support([ref, (-4, 116), (6, 126), (0, 119)])


def test_automatic_uncertain_switches_to_manual_once(tmp_path, monkeypatch):
    engine = pytest.importorskip("Pose2Sim.synchronization")
    cfg = generate_trial(tmp_path)
    options = cfg["synchronization"]
    options["synchronization_gui"] = False
    original = dict(options)
    calls = []
    run = engine.synchronize_cams_all

    def retry(config):
        calls.append(config["synchronization"]["synchronization_gui"])
        if len(calls) == 1:
            raise sync.UncertainMotion("需要选择")
        return run(config)

    def reply(request):
        assert request["reason"] == "需要选择"
        return dict(people=[1, 1], selected=["RWrist"], frames=[56, 61], radii=[1.5, 1.5])

    monkeypatch.setenv("MOTIONLAB_SYNC_UI", "1")
    monkeypatch.setattr(sync, "ask", reply)
    monkeypatch.setattr(engine, "synchronize_cams_all", retry)
    with sync.manual_selection([cfg]):
        engine.synchronize_cams_all(cfg)
    assert calls == [False, True] and options == original
    assert engine.synchronize_cams_all is retry
    assert (tmp_path / "pose-sync/motionlab_selection.json").exists()


def test_disjoint_motion_events_required(monkeypatch):
    pair = tracks()
    curves = []
    for n in (0, 1):
        x = np.arange(401) - n
        curves.append(sum(.25*np.exp(-((x-k)/12)**2) for k in (54, 146, 303)))
    monkeypatch.setattr(estimator, "_poses", lambda *_: {"髋部起伏": curves})
    report = estimator.automatic_events(None, None, pair)
    assert [e["role"] for e in report["events"]] == ["fit", "fit", "held"]
    assert report["results"][0]["models"][0]["offset_ms"] == pytest.approx(-110.1, abs=.2)
    assert abs(report["results"][0]["checks"][0]["offset_ms"]) < 25
    curves[1][250:] = 0
    assert estimator.automatic_events(None, None, pair) is None


def test_light_events_require_common_direction_and_holdout():
    pair = tracks()
    for t in pair:
        t.evidence["timeSource"] = "host_receive"
    first = [(22, 1), (70, -1), (270, 1)]
    other = [(i+1, s) for i, s in first]
    report = estimator._candidate(pair, [first, other], [240, 240], "明暗")
    assert report["events"][2]["role"] == "held"
    assert estimator._candidate(pair, [first, other[:-1]], [240, 240], "明暗") is None
    other[-1] = (271, -1)
    assert estimator._candidate(pair, [first, other], [240, 240], "明暗") is None


def test_reject_moving_or_ambiguous_sync_marker():
    fixed = [(10, 1, 33, 12, 20, 14), (50, -1, 33, 12, 20, 14), (90, 1, 34, 12, 20, 14)]
    assert len(estimator._panel_edges(fixed, 65)) == 3
    moving = [(10, 1, 33, 12, 20, 14), (50, -1, 78, 40, 20, 14), (90, 1, 34, 12, 20, 14)]
    assert not estimator._panel_edges(moving, 65)
    second = [(i+2, s, x+48, y, w, h) for i, s, x, y, w, h in fixed]
    assert not estimator._panel_edges(sorted(fixed+second), 65)


def test_work_videos_reuse_cancellation_and_space(isolated, monkeypatch):
    w = ProjectWorkspace("同步测试")
    w.create()
    for i, rate in enumerate([30, 60], 1):
        movie(w.project_dir / f"videos/cam0{i}.mp4", rate)
    a = clock.prepare_trial(w, None, print)
    prior = (a.project_dir / clock.MAP).read_bytes()
    assert clock.prepare_trial(w, None, print).name == a.name
    assert clock.prepare_trial(w, None, print, reuse=False).name != a.name
    with pytest.raises(InterruptedError):
        clock.prepare_trial(w, None, print, stopped=lambda: True)
    monkeypatch.setattr(clock.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    with pytest.raises(ValueError, match="空间不足"):
        clock.prepare_trial(w, None, print, reuse=False)
    assert (a.project_dir / clock.MAP).read_bytes() == prior


def test_preflight_frame_rate_and_independent_manual_entry(isolated):
    app = QApplication.instance() or QApplication([])
    w = ProjectWorkspace("普通录像")
    w.create()
    for i, rate in enumerate([30, 60], 1):
        movie(w.project_dir / f"videos/cam0{i}.mp4", rate)
    host = Host(w)
    from PySide6.QtWidgets import QCheckBox, QLineEdit
    host.setup = SimpleNamespace(skip=QCheckBox(), manual=QCheckBox(), frame_start=QLineEdit(), frame_end=QLineEdit())
    host.estimate_force = QCheckBox()
    host.choose_name = lambda name, **_: setattr(host, "workspace", ProjectWorkspace(name))
    started = []
    host.analyze = lambda **kwargs: started.append(kwargs)
    panel = TimingPanel(host, w, None)
    panel.manual_action()
    assert host.setup.manual.isChecked() and not host.setup.skip.isChecked()
    before_analysis(host, w, None, False)
    assert started == [dict(existing=False, timing_checked=True)]
    assert clock.verify_timeline(host.workspace.project_dir)["method"] == "playback"
    history = TimingRecordPanel(host, host.workspace)
    host.allow_trial_switch = lambda: True
    history.open_source()
    assert host.workspace.name == w.name
    host.close()
    app.processEvents()


def test_camera_capture_without_events_offers_review(isolated):
    app = QApplication.instance() or QApplication([])
    w = clips()
    host = Host(w)
    panel = TimingPanel(host, w, clock.capture_record(w.project_dir))
    try:
        wait(lambda: not panel.timer.isActive())
        assert panel.stack.currentWidget() is panel.picker
        assert "手动选帧" in panel.issue.text()
        assert not (w.project_dir / clock.MAP).exists()
    finally:
        panel.reject()
        host.close()
        app.processEvents()


@pytest.mark.parametrize("screen", [False, True])
def test_captured_light_changes_build_reusable_automatic_mapping(isolated, screen):
    from pose2sim_pipeline_gui.capture_store import CaptureStore, _folder
    from pose2sim_pipeline_gui.realtime_alignment import load_capture
    from pose2sim_pipeline_gui.realtime_capture import Frame, LocalClip, finish_clip, new_measurement
    from test_capture_store import CAPTURE, CAMERAS

    w = new_measurement(["正面", "侧面"])
    store = CaptureStore()
    store.begin(w, CAPTURE, CAMERAS, local=CAMERAS)
    for device, camera in CAMERAS.items():
        image = np.zeros((64, 96, 3), np.uint8)
        clip = LocalClip(_folder(CAPTURE, device), CAPTURE, device, image, 30)
        for i in range(130):
            pixels = image[12:29, 20:46] if screen else image
            pixels[:] = 220 if 15 <= i-camera < 55 or i-camera >= 104 else 15
            ns = 5_000_000_000 + round(i * 1e9 / 30)
            clip.write(Frame(device, i, ns/1e9, ns/1e9, "local", image,
                             {"timeSource": "host_receive", "host_ns": ns}))
        finish_clip(clip, store)
    record = clock.capture_record(w.project_dir)
    ts = load_capture(w, record)
    auto = estimator.automatic_events(w, record, ts)
    assert auto["source"].endswith("明暗变化")
    assert [e["role"] for e in auto["events"]] == ["fit", "fit", "held"]
    assert auto["results"][0]["models"][0]["offset_ms"] == pytest.approx(-1000/30, abs=.01)
    target = clock.prepare_trial(w, None, print, automatic=auto)
    data = clock.verify_timeline(target.project_dir)
    assert data["method"] == "event_offset" and data["alignment"] == auto
    assert data["indices"][0][0] + 1 == data["indices"][1][0]
    assert clock.prepare_trial(w, None, print, automatic=auto).name == target.name
    app = QApplication.instance() or QApplication([])
    host = Host(target)
    panel = TimingRecordPanel(host, target)
    panel.reject()
    host.close()
    app.processEvents()
