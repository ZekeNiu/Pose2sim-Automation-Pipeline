"""Synthetic monitor, alignment and control checks. No camera or physical timing assertion."""

import asyncio
import json
import struct
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from pose2sim_pipeline_gui import capture_control, capture_link, capture_media, capture_preview, capture_timing
from test_capture_store import CAPTURE, LEFT, videos


def test_binary_monitor_rotation_mirror_and_time_evidence():
    image = np.zeros((24, 36, 3), np.uint8)
    image[:12, :18, 1] = 250
    body = cv2.imencode(".jpg", image)[1].tobytes()
    header = json.dumps(
        dict(
            codec="jpeg",
            width=36,
            height=24,
            rotation=90,
            mirror=True,
            session=31,
            sequence=9,
            frame=401,
            timeSource="sensor_realtime",
            sensor_ns=3223212345,
            matched=True,
        )
    ).encode()

    async def packet():
        stream = asyncio.StreamReader()
        stream.feed_data(struct.pack(">II", len(header), len(body)) + header + body)
        result = await capture_preview.read_frame(stream)
        stream.feed_data(struct.pack(">II", 1, 32 * 1024 * 1024))
        with pytest.raises(ValueError):
            await capture_preview.read_frame(stream)
        return result

    item = asyncio.run(packet())
    decoder = capture_preview.Decoder()
    t, sensor, index, bgr, meta = decoder.decode(item)
    assert sensor == 3223212345 and index == 401 and meta["timeSource"] == "sensor_realtime"
    assert bgr.shape == (36, 24, 3) and bgr[2, 3, 1] > 220
    meta["matched"] = False
    assert decoder.decode(item)[-1]["timeSource"] == "unknown"
    meta.update(codec="avc", key=False)
    assert decoder.decode(item) is None


def test_media_is_bound_to_active_control_and_subscription(tmp_path):
    link = capture_link.Link(None, tmp_path)
    link.pair = "d" * 32
    link.expiry = time.monotonic() + 15
    _, token = link._authenticate(dict(type="hello", v=1, device=LEFT, pair=link.pair, channel="control"))
    hello = dict(type="hello", v=1, device=LEFT, channel="media", token=token, session="z")
    with pytest.raises(ValueError):
        link._authenticate(hello)
    link.media_sessions[LEFT] = "z"
    with pytest.raises(ValueError):
        link._authenticate(hello)
    link._subscribe(LEFT, True)
    assert link._authenticate(hello)[0] == LEFT
    link.media_sessions[LEFT] = "y"
    with pytest.raises(ValueError):
        link._authenticate(hello)
    link.frames[LEFT] = "some frame"
    link._subscribe(LEFT, False)
    assert not link.frames


def test_focus_undo_mirror_and_deny_outdated_clicks():
    sent = []
    ctl = capture_control.Coordinator.__new__(capture_control.Coordinator)
    ctl.phones = {}
    ctl.active = {}
    ctl.link = SimpleNamespace(send=lambda d, **msg: sent.append(msg), frames={})
    phone = ctl.phone(LEFT)
    phone.online = True
    phone.status = {"state": "idle", "remote": True}
    ctl.link.frames[LEFT] = (
        time.monotonic(),
        None,
        23,
        None,
        dict(rotation=90, mirror=True, session=74, crop="0 0 40 40"),
    )
    ctl.focus(LEFT, 0.25, 0.10, True, session=74)
    assert sent[0]["x"] == 0.75 and sent[0]["y"] == 0.1 and sent[0]["lock"]
    with pytest.raises(ValueError):
        ctl.focus(LEFT, session=75)
    with pytest.raises(ValueError):
        ctl.focus(LEFT, session=74, displayed={"rotation": 0})
    phone.status["state"] = "recording"
    with pytest.raises(ValueError):
        ctl.focus(LEFT)
    with pytest.raises(ValueError):
        ctl.camera(LEFT, pause=True)
    ctl.camera(LEFT, dim=True, hidden=True)
    assert sent[-1]["options"]["hidden"]


def test_causal_clock_drift_only_with_long_enough_history():
    now = time.perf_counter_ns()
    ctl = capture_control.Coordinator.__new__(capture_control.Coordinator)
    ctl.phones = {}
    phone = ctl.phone(LEFT)
    phone.online = True
    for i in range(120):
        t = now - (120 - i) * 330000000
        delta = 4_000_000 + i * 6600  # 20 ppm
        phone.clock.add(t, t + delta + 500000, t + delta + 500000, t + 1000000)
        if i == 8:
            assert phone.clock.estimate(t + 1500000)["drift_ppm"] is None
    result = ctl.map_frame(LEFT, now + 4_000_000 + 120 * 6600)
    assert result["drift_ppm"] == pytest.approx(20)
    assert abs(result["host_ns"] - now) < 100
    assert result["segment"] == phone.segment and result["uncertainty_ns"] == 500000
    assert not ctl.map_frame(LEFT, now - 15_000_000_000)


def test_interior_sensor_gap_is_visible_in_raw_timeline(tmp_path, videos):
    rows = []
    base = 11_000_000_000
    for i in range(10):
        us = round(i * 1e6 / 60)
        t = base + us * 1000
        if i != 3:
            rows.append(dict(kind="sensor", sensor_ns=t, frame=i + 100, rolling_ns=13223456))
        rows.append(dict(kind="sample", pts_us=us, encoder_us=t // 1000))
    (tmp_path / "video.mp4").write_bytes(videos[LEFT])
    (tmp_path / "meta.json").write_text(
        json.dumps(
            dict(capture=CAPTURE, device=LEFT, frames=10, firstNs=base, lastNs=t, timeSource="sensor_realtime")
        )
    )
    (tmp_path / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    events = [
        dict(segment="1", host_ns=host, clock=dict(offset=1000, uncertainty=9000))
        for host in (base - 2100, t + 5000)
    ]
    _, report = capture_media.check_phone(tmp_path, CAPTURE, LEFT, events=events)
    assert not report["clock_verified"] and report["sensor_matches"] == report["host_mapped"] == 9
    assert report["interval_count"] == 2
    timeline = [json.loads(x) for x in (tmp_path / "raw_pts.jsonl").read_text().splitlines()]
    assert "sensor_ns" not in timeline[3] and "host_ns" not in timeline[3]
    assert timeline[4]["rolling_ns"] == 13223456 and timeline[4]["frame"] == 104
    assert timeline[4]["host_ns"] == timeline[4]["sensor_ns"] - 1000
    shared = capture_timing.shared_intervals([{"media": report}] * 2)
    assert len(shared) == 2 and shared[0][-1] == 18000


def test_reconnect_has_no_time_mapping_between_segments():
    events = [
        dict(segment=segment, host_ns=host, clock=dict(offset=12, uncertainty=10))
        for segment, host in (("1", 300), ("1", 400), ("2", 700), ("2", 800))
    ]
    mapping = capture_media.ClockHistory(events)
    assert mapping.map(402)["segment"] == "1"
    assert not mapping.map(510)
    assert mapping.map(792)["segment"] == "2"
