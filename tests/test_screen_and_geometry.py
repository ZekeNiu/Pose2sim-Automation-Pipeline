"""Camera-free target, provenance and single-operator regression checks."""
import base64
import json
import re
from urllib.error import HTTPError
from urllib.request import urlopen

import cv2
import numpy as np
import pytest

from test_realtime_calibration import snapshot, rig
from pose2sim_pipeline_gui import paths
from pose2sim_pipeline_gui.capture_geometry import GeometryLog, capture_geometry, check_import
from pose2sim_pipeline_gui.realtime_calibration_core import profiles, read_parameters, candidate
from pose2sim_pipeline_gui.realtime_calibration_fit import Target, _detect_board
from pose2sim_pipeline_gui.screen_board import board_page, BoardLink, measured_pitch


@pytest.mark.parametrize("kind", ["chess", "charuco"])
def test_target_round_trip(kind):
    target = Target(kind, 7, 4)
    page = board_page(target)
    raw = base64.b64decode(re.search(br"base64,([^\"]+)", page).group(1))
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    assert frame.shape[1] * 6 == frame.shape[0] * 9
    obs = _detect_board(cv2.resize(frame, (900, 600)), target)
    assert len(obs.uv) == 28 and obs.uv[:,0].min() == pytest.approx(150, abs=1)
    assert b"@IMAGE@" not in page and b"@ROWS@" not in page
    assert measured_pitch(target, 232, 145) == pytest.approx(29)
    for bad in ("nan", 158, -1):
        with pytest.raises(ValueError):
            measured_pitch(target, 232, bad)


def test_target_link_only_serves_generated_document(monkeypatch):
    from pose2sim_pipeline_gui import capture_link
    with pytest.raises(ValueError):
        BoardLink("0.0.0.0", b"")
    monkeypatch.setattr(capture_link, "phone_endpoint", lambda host: host == "127.0.0.1")
    link = BoardLink("127.0.0.1", b"only this page")
    try:
        with urlopen(link.url, timeout=3) as response:
            assert response.read() == b"only this page"
        with pytest.raises(HTTPError) as exc:
            urlopen(link.url + "/other", timeout=3)
        assert exc.value.code == 404
    finally:
        link.close()
    assert not link.thread.is_alive()


@pytest.mark.parametrize("change", ["device", "placement", "focus", "rotate", "stabilize"])
def test_observed_change_cannot_be_erased_by_restoring_settings(tmp_path, monkeypatch, change):
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    snap = snapshot(rig())
    baseline = profiles(snap)
    log = GeometryLog(tmp_path, "test", "trial", snap)
    record = dict(capture="test", trial_id="trial", cameras={"cam01":1, "cam02":2})
    with pytest.raises(ValueError, match="未结束"):
        check_import(dict(profiles=baseline), capture_geometry(tmp_path, record))
    changed = snapshot(rig())
    c = changed["cam01"]
    if change == "device":
        c["device"] = "different"
    elif change == "placement":
        c["moved"] = 1
    elif change == "focus":
        c["meta"]["focus_diopters"] = 3.0
    elif change == "rotate":
        c["meta"]["rotation"] = 180
    else:
        c["config"]["stabilize"] = True
    log.observe(changed)
    log.observe(changed)
    log.observe(snap)
    log.finish()
    doc = capture_geometry(tmp_path, record)
    assert len(doc["events"]) == 2 and doc["events"][0]["reason"]
    assert "private" not in str(doc)
    with pytest.raises(ValueError):
        check_import(dict(profiles=baseline), doc)
    if change == "placement":
        check_import(dict(profiles=baseline), doc, only_lens=True)


def test_late_first_preview_is_checked_until_the_recording_ends(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    log = GeometryLog(tmp_path, "test", "trial", {}, names=["cam01"])
    views = snapshot(rig())
    log.observe(views)
    assert "cam01" in log.data["profiles"]
    check_import({}, log.data | {"state": "closed"})
    views["cam01"]["moved"] = 1
    log.observe(views)
    log.finish()
    with pytest.raises(ValueError, match="机位"):
        check_import({}, log.data)


def test_manual_nested_import_does_not_drop_known_problems(tmp_path):
    cams = rig()
    _, old = candidate(cams, profiles(snapshot(cams)), "test", {}, scale=True, vertical=True)
    path = tmp_path / "session.json"
    for flag in ({"issues":{"cam02":"changed"}},{"interruptions":[1]}, {"state":"open"}):
        path.write_text(json.dumps(dict(calibration=old, **flag)), encoding="utf-8")
        with pytest.raises(ValueError):
            read_parameters(path)
    with pytest.raises(ValueError, match="设备"):
        check_import(old, {"devices":{"cam01":"another"}})
    updated = dict(old["profiles"]["cam01"], placement=1)
    with pytest.raises(ValueError, match="移动"):
        check_import(old, {"profiles":{"cam01":updated}})
    check_import(old, {"profiles":{"cam01":updated}}, only_lens=True)
