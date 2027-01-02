"""Controlled working videos with known sample phases and single-person detections."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import av
import numpy as np
import pytest

from pose2sim_pipeline_gui import subframe as sf


def _movie(path, count):
    with av.open(str(path), "w") as target:
        stream = target.add_stream("libx264", rate=25)
        stream.width, stream.height = 192, 128
        stream.pix_fmt = "yuv420p"
        for row in range(count):
            frame = av.VideoFrame.from_ndarray(np.full((128, 192, 3), row, dtype=np.uint8), "rgb24")
            for packet in stream.encode(frame):
                target.mux(packet)
        for packet in stream.encode():
            target.mux(packet)


def _file(layer, k, row):
    return Path(layer) / f"cam{k:02d}_json" / f"cam{k:02d}_{row:06d}.json"


def _write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def _read(path):
    return json.loads(path.read_bytes())


def _manifest(root):
    return {p.relative_to(root): sf._digest(p) for p in root.rglob("*") if p.is_file()}


def _refresh(root, data):
    delta = np.array(data["delta_ms"], float)
    valid = np.isfinite(delta).all(axis=0)
    data["complete"] = int(valid.sum())
    data["spread_max_ms"] = float(np.ptp(delta[:, valid], axis=0).max())
    data["spread_p95_ms"] = float(np.percentile(np.ptp(delta[:, valid], axis=0), 95))
    _write(root / sf.MAP, data)


def _make(tmp_path, deltas=None, *, event=False):
    root = tmp_path / "source_trial"
    deltas = deltas or [[0] * 8, [5] * 8]
    n = len(deltas[0])
    (root / "videos").mkdir(parents=True)
    (root / "Config.toml").write_text(
        '[project]\nmulti_person=false\nframe_rate="auto"\nframe_range="auto"\n'
        '[pose]\npose_model="Body_with_feet"\n'
        "[triangulation]\nlikelihood_threshold_triangulation=0.30\n"
    )
    data = {
        "version": 1,
        "method": "event_offset" if event else "mapped_sensor",
        "start_ms": 140.25,
        "fps": 25,
        "frames": n,
        "working": {},
        "tracks": [],
        "delta_ms": deltas,
        "indices": [],
        "alignment": None,
    }
    for k, values in enumerate(deltas, 1):
        path = root / f"videos/cam{k:02d}.mp4"
        _movie(path, n)
        data["working"][path.name] = sf._digest(path)
        data["tracks"].append(
            {
                "camera": k,
                "timeSource": "host_receive" if event else "sensor_realtime",
                "files": {"video.mp4": str(k) * 64},
            }
        )
        data["indices"].append([row * k if v is not None else -1 for row, v in enumerate(values)])
        for row, d in enumerate(values):
            raw = {"people": []}
            if d is not None:
                # A constant-velocity point sampled at the actual device time.
                t = row * 40 + d
                points = [[50 + (j % 3) * 15 + 0.03 * t, 20 + 3 * j, 0.90 - row * 0.02] for j in range(26)]
                raw = {"people": [{"person_id": [-1], "pose_keypoints_2d": np.ravel(points).tolist()}]}
            for layer in ("pose", "pose-associated"):
                _write(root / _file(layer, k, row), raw)
    if event:
        assert len(deltas) == 2
        cams = [
            {"name": str(k), "frame_count": n * k, "step_ms": 40 / k, **e}
            for k, e in enumerate(data["tracks"], 1)
        ]
        roles = [("fit", 1, 0), ("held", 4, 2), ("held", 7, -6)]
        data["alignment"] = {
            "windows": [{}],
            "cameras": cams,
            "events": [
                {"window": 0, "role": role, "ms": [i * 40, i * 40 + 1 + err], "frames": [i, i * 2]}
                for role, i, err in roles
            ],
            "results": [
                {
                    "camera": "2",
                    "models": [{"offset_ms": -1}],
                    "checks": [
                        {"window": 0, "offset_ms": err, "frames": [i, i * 2]}
                        for role, i, err in roles
                        if role == "held"
                    ],
                }
            ],
        }
    else:
        data.update(clock_uncertainty_ms=[2] * len(deltas), worst_clock_bound_ms=20)
    _refresh(root, data)
    return root


def _change(root, k, row, f):
    for layer in ("pose", "pose-associated"):
        path = root / _file(layer, k, row)
        payload = _read(path)
        f(payload["people"][0]["pose_keypoints_2d"])
        _write(path, payload)


def _run(root, strategy="linear", name="copy"):
    copy = shutil.copytree(root, root.parent / name)
    info = sf.apply_subframe(root, copy, strategy=strategy, source_name="测试组/单人")
    assert _read(copy / sf.RECORD) == info
    assert sf.read_summary(copy) == {k: v for k, v in info.items() if k != "frames"}
    assert info["source"] == "测试组/单人"
    assert not sf.eligibility(copy)[0]
    summary = info["summary"]
    assert summary["estimated"] + summary["observed"] + summary["missing"] == 26 * len(info["cameras"]) * len(
        info["frames"]
    )
    assert 0 <= summary["fallback"] <= summary["observed"]
    return copy, info


def _codes(data, row, view=1):
    return data["frames"][row]["views"][view]["points"]


def test_nonuniform_actual_times_both_directions_raw_index_and_conservative_score(tmp_path):
    root = _make(
        tmp_path, [[2, 1, 2, 3, 2, 1, 2, 1], [8, 8, 9, 8, 7, 9, 8, 7], [-4, -6, -5, -7, -4, -6, -5, -7]]
    )
    assert sf.eligibility(root)[0] and sf.eligibility(root, verify=True)[0]
    before = _manifest(root)
    assert sf.read_summary(root) is None
    copy, data = _run(root)
    assert before == _manifest(root)
    after = _manifest(copy)
    for key, digest in before.items():
        if key.parts[0] != "pose-associated" or "cam01" in key.name:
            assert after[key] == digest
    assert data["summary"]["estimated"] == 14 * 26
    assert data["summary"]["fallback"] == 2 * 26
    assert _codes(data, 0) == "B" * 26 and _codes(data, 7, 2) == "B" * 26
    frame = data["frames"][2]
    assert frame["target_ms"] == pytest.approx(222.25)
    b, c = frame["views"][1:]
    assert b["index"] == 4 and b["neighbor_index"] == 2 and b["neighbor_weight"] == pytest.approx(7 / 41)
    assert c["index"] == 6 and c["neighbor_index"] == 9 and c["neighbor_weight"] == pytest.approx(7 / 38)
    for k, confidence in ((2, 0.86), (3, 0.84)):
        point = _read(copy / _file("pose-associated", k, 2))["people"][0]["pose_keypoints_2d"][:3]
        assert point == pytest.approx([50 + 0.03 * 82, 20, confidence])


def test_auto_uses_max_held_error_not_mean_or_clock_bound(tmp_path):
    root = _make(tmp_path, [[0] * 8, [5, 3, 6, 7, -4, 4, -8, -3]], event=True)
    _, auto = _run(root, "auto")
    assert auto["strategy"] == "auto"
    assert auto["time_margin_ms"] == [0, 6]
    assert [_codes(auto, i)[0] for i in range(8)] == list("HHHEHHEH")
    assert auto["summary"]["estimated"] == 52
    _, linear = _run(root, "linear", "manual")
    assert linear["summary"]["estimated"] == 6 * 26
    data = _read(root / sf.MAP)
    data["alignment"]["results"][0]["checks"].pop()
    _write(root / sf.MAP, data)
    with pytest.raises(sf.NoAdjustment, match="缺少"):
        _run(root, "auto", "no_margin")


def test_sensor_uses_sum_of_per_view_uncertainties_and_keeps_old_records(tmp_path):
    root = _make(tmp_path, [[0] * 8, [4, 4, 5, 5, 3, 5, 4, 4]])
    _, auto = _run(root, "auto")
    assert auto["summary"]["estimated"] == 3 * 26
    assert auto["time_margin_ms"] == [0, 4]
    data = _read(root / sf.MAP)
    del data["clock_uncertainty_ms"]
    _write(root / sf.MAP, data)
    original = _manifest(root)
    with pytest.raises(sf.NoAdjustment):
        _run(root, "auto", "unknown")
    assert _manifest(tmp_path / "unknown") == original
    _, manual = _run(root, "linear", "manual")
    assert manual["summary"]["estimated"] == 7 * 26


def test_no_fill_no_bridging_a_missing_frame_or_point(tmp_path):
    root = _make(tmp_path, [[0, 0, 0, 0, 0, None, 0, 0], [5, 5, None, 5, 5, 5, 5, 5]])
    _change(root, 2, 3, lambda p: p.__setitem__(2, 0))
    _change(root, 2, 4, lambda p: p.__setitem__(5, 0.1))
    _change(root, 2, 4, lambda p: p.__setitem__(6, 201))
    _change(root, 1, 4, lambda p: p.__setitem__(11, 0.1))
    _change(root, 2, 4, lambda p: p.__setitem__(12, 159))
    copy, data = _run(root)
    assert _codes(data, 2) == "V" * 26 and _codes(data, 3) == "M" + "G" * 25
    assert _codes(data, 4)[:6] == "NCXRJE"
    assert _codes(data, 5) == "R" * 26
    assert _read(copy / _file("pose-associated", 2, 2))["people"] == []
    assert data["summary"]["missing"] == 2 * 26 + 4


def test_no_extrapolation_over_20_ms_no_large_gap_or_reordered_frame(tmp_path):
    root = _make(tmp_path, [[0, 0, -10, 0, 0, 0, 0, 0], [-3, 12, 14, -16, 16, 0, 0, -8]], event=True)
    _, data = _run(root)
    assert [_codes(data, i)[0] for i in range(8)] == list("EETGGOOB")
    assert data["summary"]["fallback"] == 4 * 26


def test_unreliable_identity_or_disappearing_track_is_never_joined(tmp_path):
    root = _make(tmp_path)
    raw = root / _file("pose", 2, 2)
    payload = _read(raw)
    other = json.loads(json.dumps(payload["people"][0]))
    other["pose_keypoints_2d"][0] += 10
    payload["people"].append(other)
    _write(raw, payload)
    for layer in ("pose", "pose-associated"):
        path = root / _file(layer, 2, 4)
        person = _read(path)
        person["people"][0]["person_id"] = [1]
        _write(path, person)
    _change(root, 2, 6, lambda p: p.__setitem__(15, 150))
    _, data = _run(root)
    assert [_codes(data, i)[0] for i in range(8)] == list("BEAAAAAA")


@pytest.mark.parametrize(
    "problem", ["duplicate", "nan", "swapped", "playback", "supports", "bound", "receipt"]
)
def test_reject_broken_or_unsupported_timeline(tmp_path, problem):
    root = _make(tmp_path)
    data = _read(root / sf.MAP)
    if problem == "duplicate":
        data["indices"][1][2] = data["indices"][1][1]
    elif problem == "nan":
        data["delta_ms"][0][5] = float("nan")
    elif problem == "swapped":
        data["tracks"].reverse()
    elif problem == "playback":
        data["method"] = "playback"
    elif problem == "supports":
        data["complete"] = 7
    elif problem == "bound":
        data["worst_clock_bound_ms"] = 4
    else:
        data["tracks"][0]["timeSource"] = "host_receive"
    _write(root / sf.MAP, data)
    assert not sf.eligibility(root)[0]
    with pytest.raises(ValueError):
        _run(root)


@pytest.mark.parametrize(
    "problem",
    [
        "video",
        "mapping",
        "stale",
        "revision",
        "model",
        "multi",
        "same_person_twice",
        "lost_frame",
        "extra_frame",
        "gap_with_points",
        "segments",
        "check_mismatch",
    ],
)
def test_strict_file_provenance_and_event_evidence(tmp_path, problem):
    root = _make(tmp_path, event=True)
    raw = root / _file("pose", 2, 2)
    if problem == "video":
        with (root / "videos/cam02.mp4").open("ab") as f:
            f.write(b"changed")
    elif problem == "mapping":
        raw.write_bytes((root / _file("pose", 2, 3)).read_bytes())
    elif problem == "stale":
        (root / "pose-sync").mkdir()
    elif problem == "revision":
        _write(root / "source/pose_editor.json", {})
    elif problem in ("model", "multi"):
        cfg = root / "Config.toml"
        text = cfg.read_text()
        cfg.write_text(
            text.replace("Body_with_feet", "CUSTOM") if problem == "model" else text.replace("false", "true")
        )
    elif problem == "same_person_twice":
        payload = _read(raw)
        payload["people"] *= 2
        _write(raw, payload)
    elif problem == "lost_frame":
        raw.unlink()
    elif problem == "extra_frame":
        _write(root / _file("pose-associated", 2, 50), {})
    else:
        data = _read(root / sf.MAP)
        if problem == "gap_with_points":
            data["indices"][1][2] = -1
            data["delta_ms"][1][2] = None
        elif problem == "segments":
            data["alignment"]["windows"].append({})
        else:
            data["alignment"]["results"][0]["checks"][0]["offset_ms"] = 0
        _refresh(root, data)
    before = _manifest(root)
    assert not sf.eligibility(root, verify=True)[0]
    with pytest.raises(ValueError):
        _run(root)
    assert before == _manifest(root) == _manifest(tmp_path / "copy")


def test_refuses_overwrite_alias_copy_difference_and_cancel(tmp_path):
    root = _make(tmp_path)
    before = _manifest(root)
    with pytest.raises(ValueError, match="独立"):
        sf.apply_subframe(root, root)
    copy = shutil.copytree(root, tmp_path / "copy")
    with pytest.raises(InterruptedError):
        calls = iter([False] * 8 + [True])
        sf.apply_subframe(root, copy, stopped=lambda: next(calls))
    assert before == _manifest(copy)
    path = copy / _file("pose", 1, 5)
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="变化"):
        sf.apply_subframe(root, copy)
    path.unlink()
    path.hardlink_to(root / _file("pose", 1, 5))
    with pytest.raises(ValueError, match="链接"):
        sf.apply_subframe(root, copy)
    assert before == _manifest(root)


def test_summary_truncation_and_rollback(tmp_path, monkeypatch):
    root = _make(tmp_path)
    copy, _ = _run(root)
    record = copy / sf.RECORD
    original_record = record.read_bytes()
    record.write_bytes(original_record.replace(b'"row":0', b'"row":9', 1))
    with pytest.raises(ValueError):
        sf.read_summary(copy)
    record.write_bytes(original_record[:-40])
    with pytest.raises(ValueError):
        sf.read_summary(copy)
    original = Path.rename

    def fail(self, target):
        if target.name == "subframe.json":
            raise PermissionError("busy")
        return original(self, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(PermissionError):
        _run(root, name="rollback")
    assert _manifest(root) == _manifest(tmp_path / "rollback")


def test_nan_placeholder_allowed_but_real_detection_without_recorded_frame_rejected(tmp_path):
    root = _make(tmp_path, [[0] * 8, [None] + [5] * 7])
    path = root / _file("pose", 2, 0)
    _write(path, {"people": [{"pose_keypoints_2d": [float("nan")] * 78}]})
    assert sf.eligibility(root, verify=True)[0]
    path.write_bytes((root / _file("pose", 2, 1)).read_bytes())
    with pytest.raises(ValueError, match="无原片"):
        _run(root)


def test_malformed_pose_is_identified_even_with_empty_association(tmp_path):
    root = _make(tmp_path)
    _write(root / _file("pose-associated", 2, 3), {"people": [{}]})
    _write(root / _file("pose", 2, 3), {})
    with pytest.raises(ValueError, match="cam02_000003"):
        _run(root)
