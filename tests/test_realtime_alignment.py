"""Independent timing events, disconnection boundaries and immutable published measurements."""

import json
import time

import numpy as np
from PySide6.QtWidgets import QApplication
import pytest

from pose2sim_pipeline_gui import realtime_alignment as align
from pose2sim_pipeline_gui.capture_store import CaptureStore, _folder
from pose2sim_pipeline_gui.realtime_capture import Frame, LocalClip, finish_clip, new_measurement
from test_capture_store import CAPTURE, LEFT, RIGHT, digest, export, take, videos
from test_project_folders import isolated


def tracks():
    # Simulated 1,000 ppm difference in playback cadence and one frame of start offset.
    def series(name, factor, origin):
        pts = [i * 100 * factor for i in range(401)]
        clock = [
            dict(host_ns=round((i * 100 + origin) * 1e6), segment="one", uncertainty_ns=500000) for i in range(401)
        ]
        return align.Track(name, pts, clock, {})

    return [series("reference", 1, 2000), series("other", 1.001, 1920)]


def test_offset_and_linear_models_need_disjoint_evidence():
    data = align.compare(tracks(), [[11, 12], [391, 392]], [[2, 3], [201, 202], [399, 400]], 0.5, "模拟")
    result = data["results"][0]
    assert result["models"][0]["drift_ppm"] == pytest.approx(-999.000999)
    assert [c["third"] for c in result["checks"]] == [0, 1, 2]
    assert [c["clock_ms"] for c in result["checks"]] == [20, 20, 20]
    assert [c["nearest_ms"] for c in result["checks"]] == [0, 0, 0]
    assert result["baseline"]["same_ms"] == [80.0, 80.0]
    assert result["baseline"]["nearest_ms"] == [20.0, 20.0]
    assert max(abs(c["affine_ms"]) for c in result["checks"]) < 1e-7
    assert abs(result["checks"][0]["offset_ms"]) > 19
    one = align.compare(tracks(), [[11, 12]], [[399, 400]])
    assert "affine_ms" not in one["results"][0]["checks"][0]
    assert "未知" in align.summary(one)
    with pytest.raises(ValueError, match="重复"):
        align.compare(tracks(), [[10, 10]], [[10, 10]])
    with pytest.raises(ValueError, match="重复"):
        align.compare(tracks(), [[10, 10]], [[11, 10]])
    with pytest.raises(ValueError):
        align.compare(tracks(), [], [[1, 2]], float("nan"))


def test_clock_gap_and_new_segment_never_share_a_correction():
    series = tracks()
    series[1].clock[101] = {}
    for frame in series[1].clock[102:]:
        frame["segment"] = "two"
    result = align.compare(series, [[10, 11], [21, 22]], [[50, 51], [101, 102], [360, 361]])
    assert len(result["windows"]) == 2
    before, missing, after = result["results"][0]["checks"]
    assert "affine_ms" in before
    assert "clock_ms" not in missing and "offset_ms" not in missing
    assert "clock_ms" in after and "offset_ms" not in after
    with pytest.raises(ValueError, match="时钟"):
        align.compare(series, [[101, 102]], [])
    assert align.parse_events("1，2\n3 4\n") == [[1, 2], [3, 4]]


def test_mixed_verified_receipt_and_sensor_clock_fit_without_exposure_claim(isolated, videos, tmp_path):
    """Real mux and publication. Clock mapping and the 8 ms receipt delay are synthetic."""
    w = new_measurement(["电脑", "手机"])
    store = CaptureStore()
    store.begin(w, CAPTURE, {LEFT: 1, RIGHT: 2}, local={LEFT: 1}, phones={RIGHT: "手机"})
    base = 5_000_000_000
    image = np.zeros((96, 128, 3), np.uint8)
    clip = LocalClip(_folder(CAPTURE, LEFT), CAPTURE, LEFT, image, 60)
    for i in range(10):
        ns = base + round(i * 1e9 / 60) + 8_000_000
        clip.write(
            Frame(LEFT, 32 + i, ns / 1e9, ns / 1e9, "local", image, {"timeSource": "host_receive", "host_ns": ns})
        )
    finish_clip(clip, store)
    src = tmp_path / "phone"
    manifest = export(src, RIGHT, videos[RIGHT])
    offset = 1_000_000_000
    sensors = [base + offset + round(i * 1e9 / 60) for i in range(10)]
    rows = []
    for i, stamp in enumerate(sensors):
        rows.append(dict(kind="sensor", frame=i, sensor_ns=stamp))
        rows.append(dict(kind="sample", pts_us=round(i * 1e6 / 60), encoder_us=stamp // 1000))
    (src / "frames.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (src / "meta.json").write_text(
        json.dumps(
            dict(
                capture=CAPTURE,
                device=RIGHT,
                frames=10,
                timeSource="sensor_realtime",
                firstNs=sensors[0],
                lastNs=sensors[-1],
            )
        )
    )
    for entry in manifest:
        body = (src / entry["name"]).read_bytes()
        entry.update(size=len(body), sha256=digest(body))
    (src / "manifest.json").write_text(json.dumps(dict(files=manifest, capture=CAPTURE, device=RIGHT)))
    for i, role in enumerate(("start", "stop")):
        store.event(
            CAPTURE,
            RIGHT,
            host_ns=base + i * 200_000_000,
            kind=role,
            segment="first",
            clock=dict(offset=offset, uncertainty=500_000),
        )
    store.import_files(CAPTURE, RIGHT, src)
    record = store.list_for(w)[0]
    local_file = store.evidence(w, CAPTURE) / LEFT / "raw_pts.jsonl"
    original = local_file.read_bytes()
    local, phone = align.load_capture(w, record)
    assert local.clock[0]["host_ns"] == base + 8_000_000
    assert local.clock[0]["uncertainty_ns"] is None
    assert phone.clock[0]["host_ns"] == base
    for pair, sign in (([local, phone], -1), ([phone, local], 1)):
        report = align.compare(pair, [[2, 2], [8, 8]], [[1, 1], [5, 5], [10, 10]], 1.0, "合成时间")
        checks = report["results"][0]["checks"]
        assert [row["third"] for row in checks] == [0, 1, 2]
        assert all(row["receipt_ms"] == sign * 8 and "clock_ms" not in row for row in checks)
        assert all(row["uncertainty_ms"] is None and abs(row["affine_ms"]) < 0.02 for row in checks)
        assert "使用主机收帧时间" in align.summary(report)
        assert "无法估计曝光时差" in align.summary(report)
    revision = align.save_revision(w, record, align.compare([local, phone], [[2, 2]], [[9, 9]]))
    assert json.loads(revision.read_bytes())["results"][0]["uses_receipt"]
    assert local_file.read_bytes() == original
    rows = [json.loads(line) for line in original.splitlines()]
    rows[0]["host_ns"] += 1
    local_file.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="收帧记录"):
        align.load_capture(w, record)


def test_published_take_dialog_revisions_and_original_protection(take, videos, tmp_path):
    workspace, store = take
    for device in (LEFT, RIGHT):
        export(tmp_path / device, device, videos[device])
        store.import_files(CAPTURE, device, tmp_path / device)
    capture = store.evidence(workspace, CAPTURE)
    original = (capture / "session.json").read_bytes()
    app = QApplication.instance() or QApplication([])
    dlg = align.AlignmentDialog(None, workspace)

    def wait():
        limit = time.monotonic() + 10
        while dlg.timer.isActive() and time.monotonic() < limit:
            app.processEvents()
            time.sleep(0.01)
        assert dlg.save.isEnabled(), dlg.issue.text()

    dlg.show()
    try:
        wait()
        assert len(dlg.tracks) == 2
        assert "缺少连续" in dlg.report.toPlainText()
        dlg.held.setPlainText("1 2\n5 6\n9 10")
        dlg.run.click()
        assert "起点" in dlg.report.toPlainText()
        for n in (1, 2):
            dlg.save.click()
            wait()
            assert len(list(align.revisions(workspace, CAPTURE).glob("*.json"))) == n, dlg.issue.text()
        dlg._restore(1)
        assert "5  6" in dlg.held.toPlainText()
        assert (capture / "session.json").read_bytes() == original
        saved = json.loads(next(align.revisions(workspace, CAPTURE).glob("*.json")).read_bytes())
        assert saved["capture"] == CAPTURE and saved["events"][0]["role"] == "held"
        with (capture / LEFT / "frames.jsonl").open("ab") as bad:
            bad.write(b"{}\n")
        with pytest.raises(ValueError, match="核收"):
            align.load_capture(workspace, dlg.record)
    finally:
        dlg.close()
        app.processEvents()
