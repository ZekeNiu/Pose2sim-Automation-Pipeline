from __future__ import annotations

import csv
from dataclasses import replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
import time
import zipfile

import cv2
import numpy as np
import pytest
import toml

from pose2sim_pipeline_gui import live, live_models, live_sources
from pose2sim_pipeline_gui.live_geometry import Camera, MotionMetrics, triangulate


def _write_trc(path, times=(2., 2.05, 2.10), unit="mm"):
    markers = ["LHip", "RHip", "LKnee", "LAnkle"]
    lines = [
        "PathFileType\t4\t(X/Y/Z)\ttest.trc",
        "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits",
        f"20\t20\t{len(times)}\t4\t{unit}",
        "Frame#\tTime\t" + "\t\t\t".join(markers),
        "\t\t" + "\t".join(f"{d}{i+1}" for i in range(4) for d in "XYZ"), "",
    ]
    for i, t in enumerate(times):
        x = i * 50
        coords = [x, 1200, 0, x + 100, 1200, 0, x, 800, 0, x + 100, 500, 0]
        lines.append("\t".join(map(str, [i + 40, t, *coords])))
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _projection(cx):
    return dict(size=[160, 120], matrix=[[100., 0., 80.], [0., 100., 60.], [0., 0., 1.]],
                rotation=[0., 0., 0.], translation=[-cx, 0., 0.], distortions=[0.] * 4)


def test_trc_timestamps_units_metrics_and_csv(tmp_path):
    trc = _write_trc(tmp_path / "trace.trc")
    before = trc.read_bytes()
    settings = live.LiveOptions(trc_path=trc, metrics_dir=tmp_path)
    frames = list(live.iter_live_frames(settings))
    assert [f.time_s for f in frames] == [2., 2.05, 2.10]
    assert frames[0].frame_index == 40
    assert frames[0].points3d["LHip"] == (0., 1.2, 0.)
    assert "pelvis_speed_m_s" not in frames[0].metrics
    assert frames[1].metrics["pelvis_speed_m_s"] == pytest.approx(1.)
    assert frames[2].metrics["pelvis_vx_m_s"] == pytest.approx(1.)
    assert frames[2].metrics["pelvis_displacement_m"] == pytest.approx(.1)
    csv_file, = tmp_path.glob("motion_*.csv")
    with csv_file.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["space"] for r in rows] == ["3D"] * 3
    assert rows[0]["pelvis_speed_m_s"] == ""
    assert float(rows[-1]["pelvis_speed_m_s"]) == pytest.approx(1.)
    list(live.iter_live_frames(settings))
    assert len(list(tmp_path.glob("motion_*.csv"))) == 2
    assert trc.read_bytes() == before


def test_trc_unconfirmed_mapping_hides_all_images_and_missing_points(tmp_path):
    path = _write_trc(tmp_path / "trace.trc")
    path.write_text(path.read_text().replace("0\t1200\t0\t100", "\t1200\t0\t100"), encoding="utf-8")
    frames = list(live.iter_live_frames(live.LiveOptions(trc_path=path, sources=("missing.mp4",))))
    assert not frames[0].images and "LHip" not in frames[0].points3d
    assert "pelvis_speed_m_s" not in frames[1].metrics


@pytest.mark.parametrize(("unit", "times"), [("in", [1, 2]), ("m", [3, 3]), ("cm", [3, math.nan])])
def test_invalid_time_or_unit_rejected(tmp_path, unit, times):
    with pytest.raises(ValueError):
        list(live.iter_live_frames(live.LiveOptions(trc_path=_write_trc(tmp_path / "a.trc", times, unit))))


def test_time_based_flexion_in_degrees_gap_reset_and_2d_isolation():
    engine = MotionMetrics()

    def pose(theta):
        a = math.radians(theta)
        return {"LHip": (0, 1), "LKnee": (0, 0), "LAnkle": (math.sin(a), -math.cos(a))}

    a = engine.update(3.0, pose(0.), "2d:1")
    b = engine.update(3.04, pose(4.), "2d:1")
    c = engine.update(3.10, pose(10.), "2d:1")
    assert a == {"left_knee_deg": 0.}
    assert b["left_knee_deg_s"] == pytest.approx(100.)
    assert c["left_knee_deg_s"] == pytest.approx(100.)
    assert all("speed" not in k for k in c)
    assert "left_knee_deg_s" not in engine.update(3.5, pose(45.), "2d:1")
    assert "left_knee_deg_s" not in engine.update(3.53, pose(45.), "2d:2")
    engine.update(3.55, {}, "2d:2")
    assert "left_knee_deg_s" not in engine.update(3.56, pose(45.), "2d:2")


def test_triangulation_orientation_outliers_and_cheirality():
    cams = {str(i): Camera.from_table(_projection(i)) for i in range(3)}
    obs = {str(i): {"Neck": (80 + (1 - i) * 20, 70)} for i in range(3)}
    points, rms = triangulate(cams, obs, 1.)
    assert points["Neck"] == pytest.approx((.5, 5., 1.))
    assert rms < 1e-9
    obs["2"]["Neck"] = (70., 118.)
    assert triangulate(cams, obs, 1.)[0]["Neck"] == pytest.approx((.5, 5., 1.))
    del obs["0"]
    assert triangulate(cams, obs, 1.) == ({}, None)
    for dx in (-20., .01, 0.):
        obs = {"0": {"Hip": (80., 50.)}, "1": {"Hip": (80. - dx, 50.)}}
        assert triangulate(cams, obs, 1.) == ({}, None)


def _make_video(path, count=5):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20., (160, 120))
    assert writer.isOpened()
    for i in range(count):
        writer.write(np.full((120, 160, 3), i * 8, np.uint8))
    writer.release()
    return str(path)


class _FakePose:
    backend = "test"

    def __init__(self, options, log):
        pass

    def infer(self, camera, image, index):
        x = (80. if camera == "cam01" else 60.) + index
        points = {"LHip": (x, 50.), "RHip": (x + 10., 50.), "LKnee": (x, 65.),
                  "LAnkle": (x, 70.), "LShoulder": (x, 40.), "Neck": (x, 45.)}
        return points, ""


@pytest.fixture
def video_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "PoseEstimator", _FakePose)
    files = tuple(_make_video(tmp_path / "videos" / f"cam0{i}.avi") for i in (1, 2))
    calib = tmp_path / "Calib.toml"
    calib.write_text(toml.dumps({"cam01": _projection(0.), "cam02": _projection(1.)}))
    return live.LiveOptions(mode="video", sources=files, calib_path=calib, smoothing_hz=0)


def test_video_alignment_and_fallback(video_setup, tmp_path):
    base = video_setup
    frames = list(live.iter_live_frames(base))
    assert len(frames) == 5 and all(not f.trusted for f in frames)
    assert "left_knee_deg" in frames[0].metrics and "pelvis_speed_m_s" not in frames[1].metrics
    assert not frames[0].points3d and len(frames[0].points2d) == 2
    single = list(live.iter_live_frames(replace(base, sources=base.sources[:1])))
    assert "单机位" in single[0].status
    sync = replace(base, synchronized=True, metrics_dir=tmp_path)
    frames = list(live.iter_live_frames(sync))
    assert all(f.trusted for f in frames)
    assert frames[1].metrics["pelvis_speed_m_s"] == pytest.approx(1.)
    mismatched = replace(sync, offsets_s=(0., .013), max_skew_ms=10.)
    frames = list(live.iter_live_frames(mismatched))
    assert "时间差" in frames[0].status and not frames[0].trusted
    shifted = list(live.iter_live_frames(replace(sync, offsets_s=(0., .05))))
    assert shifted[0].source_indices == {"cam01": 0, "cam02": 1}
    assert not shifted[-1].trusted and "pelvis_speed_m_s" not in shifted[-1].metrics
    calib = toml.load(base.calib_path)
    calib["cam01"]["size"] = [320, 240]
    base.calib_path.write_text(toml.dumps(calib))
    frame = next(live.iter_live_frames(sync))
    assert not frame.trusted and "尺寸" in frame.status


def test_trc_mapping_is_verified_through_unique_source_frames(video_setup, tmp_path):
    raw = tmp_path / "pose" / "cam01_json"
    aligned = tmp_path / "pose-associated" / "cam01_json"
    folder = tmp_path / "pose-3d"
    for p in (raw, aligned, folder):
        p.mkdir(parents=True)
    for i in range(3):
        data = {"people": [{"pose_keypoints_2d": [i, i+1, .9]}]}
        (raw / f"cam01_{i}.json").write_text(json.dumps(data))
        (aligned / f"cam01_{i+40}.json").write_text(json.dumps(data))
    settings = live.LiveOptions(trc_path=_write_trc(folder / "trace.trc"), sources=video_setup.sources[:1])
    frames = list(live.iter_live_frames(settings))
    assert [frame.source_indices["cam01"] for frame in frames] == [0, 1, 2]
    video = Path(settings.sources[0])
    os.utime(video, (time.time()+120, time.time()+120))
    assert not any(f.images for f in live.iter_live_frames(settings))
    manual = replace(settings, synchronized=True, offsets_s=(-2.,))
    frames = list(live.iter_live_frames(manual))
    assert [frame.source_indices["cam01"] for frame in frames] == [0, 1, 2]


def test_trc_alignment_uses_one_layer_for_all_views_and_checks_each_image(video_setup, tmp_path):
    def write_person(stage, camera, index, identity, extra=False):
        folder = tmp_path / stage / f"{camera}_json"
        folder.mkdir(parents=True, exist_ok=True)
        people = [] if identity is None else [{"pose_keypoints_2d": [identity, 2, .7]}]
        if extra:
            people.insert(0, {"pose_keypoints_2d": [999, 1, .8]})
        (folder / f"{camera}_{index:06d}_keypoints.json").write_text(json.dumps({"people": people}))

    for number, camera in enumerate(("cam01", "cam02"), start=1):
        for i in range(5):
            write_person("pose", camera, i, i, extra=True)
        for i in range(3):
            # The second camera has no selected detection for the middle TRC frame.
            identity = None if (number == 2 and i == 1) else i + number
            write_person("pose-sync", camera, i + 40, identity)
            if number == 1:
                # An incomplete association layer must not override synchronization.
                write_person("pose-associated", camera, i + 40, i)
    folder = tmp_path / "pose-3d"
    folder.mkdir()
    trc = _write_trc(folder / "test.trc")
    options = live.LiveOptions(trc_path=trc, sources=video_setup.sources)
    frames = list(live.iter_live_frames(options))
    assert [f.source_indices for f in frames] == [
        {"cam01": 1, "cam02": 2}, {"cam01": 2}, {"cam01": 3, "cam02": 4}
    ]
    assert all(f.trusted for f in frames)
    assert frames[1].metrics["pelvis_speed_m_s"] == pytest.approx(1.)
    assert frames[2].images["cam02"].mean() == pytest.approx(32., abs=1.)

    # Same numbers, unrelated time base. Do not infer an offset from the header.
    _write_trc(trc, times=(3., 3.05, 3.10))
    assert not any(f.images for f in live.iter_live_frames(options))
    # One unmatched non-empty detection contradicts the two good matches.
    write_person("pose-sync", "cam02", 41, 456)
    _write_trc(trc)
    assert all(set(f.images) == {"cam01"} for f in live.iter_live_frames(options))


def test_video_uses_sync_and_not_association_as_proof(video_setup, tmp_path):
    for i in (1, 2):
        cam = f"cam0{i}"
        raw = tmp_path / "pose" / f"{cam}_json"
        aligned = tmp_path / "pose-associated" / f"{cam}_json"
        for path in (raw, aligned):
            path.mkdir(parents=True)
            for index in range(5):
                data = {"people": [{"pose_keypoints_2d": [index, index + 1, .9]}]}
                (path / f"{cam}_{index}.json").write_text(json.dumps(data))
    assert not next(live.iter_live_frames(video_setup)).trusted
    for i in (1, 2):
        cam = f"cam0{i}"
        folder = tmp_path / "pose-sync" / f"{cam}_json"
        folder.mkdir(parents=True)
        for index in range(4):
            raw = tmp_path / "pose" / f"{cam}_json" / f"{cam}_{index + i - 1}.json"
            (folder / f"{cam}_{index}.json").write_bytes(raw.read_bytes())
    frame = next(live.iter_live_frames(video_setup))
    assert frame.trusted and frame.source_indices == {"cam01": 0, "cam02": 1}
    (folder / "cam02_2.json").write_bytes((folder / "cam02_3.json").read_bytes())
    assert not next(live.iter_live_frames(video_setup)).trusted


def test_two_capture_channels_compare_host_time_without_claiming_hardware_sync(video_setup, monkeypatch):
    class Source:
        def isOpened(self):
            return True
        def get(self, attr):
            return 25.
        def read(self):
            time.sleep(.01)
            return True, np.zeros((120, 160, 3), dtype=np.uint8)
        def release(self):
            pass
    monkeypatch.setattr(live_sources, "_open_camera", lambda *args: Source())
    settings = replace(video_setup, mode="camera", sources=("0", "rtsp://user:pass@localhost/video"),
                       max_skew_ms=150.)
    assert not next(live.iter_live_frames(settings)).trusted
    frame = next(live.iter_live_frames(replace(settings, synchronized=True)))
    assert frame.trusted and "主机估计" in frame.status and frame.skew_ms is not None
    delayed = replace(settings, synchronized=True, offsets_s=(0., 1.))
    frame = next(live.iter_live_frames(delayed))
    assert frame.skew_ms > 150. and not frame.trusted
    assert "pass" not in frame.status


@pytest.mark.parametrize("dropped", [0, 1])
def test_camera_disconnect_breaks_3d_and_preserves_reference(video_setup, monkeypatch, dropped, tmp_path):
    disconnect = threading.Event()
    released = [threading.Event(), threading.Event()]

    class Source:
        def __init__(self, index):
            self.index = index
            self.sent = False

        def isOpened(self):
            return True

        def get(self, attr):
            return 25.

        def read(self):
            if self.sent:
                assert disconnect.wait(2.)
                if self.index == dropped:
                    raise OSError("rtsp://private:secret@localhost/disconnected")
                assert released[dropped].wait(2.)
                time.sleep(.01)
            self.sent = True
            return True, np.zeros((120, 160, 3), np.uint8)

        def release(self):
            released[self.index].set()

    monkeypatch.setattr(live_sources, "_open_camera", lambda src, *a: Source(int(src)))
    settings = replace(video_setup, mode="camera", sources=("0", "1"), synchronized=True,
                       max_skew_ms=200., metrics_dir=tmp_path)
    messages = []
    stream = live.iter_live_frames(settings, on_log=messages.append)
    try:
        first = next(stream)
        assert first.trusted and len(first.images) == 2
        disconnect.set()
        second = next(stream)
        third = next(stream)
        assert all(not f.trusted and not f.points3d and "中断" in f.status for f in (second, third))
        assert set(second.images) == {("cam01", "cam02")[1-dropped]}
        assert "left_knee_deg_s" not in second.metrics
        assert ("left_knee_deg_s" in third.metrics) is (dropped == 1)
        assert all("pelvis_speed_m_s" not in f.metrics for f in (second, third))
    finally:
        disconnect.set()
        stream.close()
    assert all(s.is_set() for s in released)
    metrics_file, = tmp_path.glob("motion_*.csv")
    contents = metrics_file.read_text(encoding="utf-8-sig")
    assert "secret" not in contents + "".join(messages)
    rows = list(csv.DictReader(io.StringIO(contents)))
    assert [row["space"] for row in rows] == ["3D", "2D", "2D"]
    assert rows[-1][f"cam0{dropped + 1}_index"] == ""


def test_camera_recorder_and_cancellation_without_camera(tmp_path, monkeypatch):
    class Source:
        released = False
        def isOpened(self):
            return True
        def get(self, attr):
            return 25.
        def read(self):
            time.sleep(.01)
            return True, np.zeros((120, 160, 3), dtype=np.uint8)
        def release(self):
            self.released = True

    source = Source()
    monkeypatch.setattr(live, "PoseEstimator", _FakePose)
    monkeypatch.setattr(live_sources, "_open_camera", lambda *args: source)
    settings = live.LiveOptions(mode="camera", sources=("0",), record_dir=tmp_path)
    stop = threading.Event()
    stream = live.iter_live_frames(settings, stop)
    assert not next(stream).trusted
    time.sleep(.08)
    second = next(stream)
    stop.set()
    assert not list(stream) and source.released
    folder, = tmp_path.glob("capture_*")
    with (folder / "cam01.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 2
    assert int(rows[-1]["source_index"]) >= second.source_indices["cam01"]
    assert float(rows[0]["host_time_s"]) < float(rows[-1]["host_time_s"])
    cap = cv2.VideoCapture(str(folder / "cam01.mp4"))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == len(rows)
    cap.release()


def test_live_models_download_is_explicit_and_non_destructive(tmp_path, monkeypatch):
    model = b"test fixture"
    monkeypatch.setattr(live_models, "_MODELS", {"pose": ("test", len(model), hashlib.sha256(model).hexdigest())})
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    def response(url):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr("model/end2end.onnx", model)
            archive.writestr("../other.onnx", model)
        data.seek(0)
        data.url = url
        return data
    monkeypatch.setattr(live_models, "urlopen", lambda url, timeout: response(url))
    with pytest.raises(FileNotFoundError):
        live.ensure_live_models()
    path = live.ensure_live_models(download=True)["pose"]
    assert path.read_bytes() == model
    assert not list(tmp_path.rglob("other.onnx"))
    path.write_bytes(b"existing")
    with pytest.raises(ValueError, match="SHA-256"):
        live.ensure_live_models(download=True)
    assert path.read_bytes() == b"existing"


def test_model_cancel_and_corrupt_download_leave_no_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_HOME", str(tmp_path))
    cancel = threading.Event()
    cancel.set()
    monkeypatch.setattr(live_models, "urlopen", lambda *a, **kw: pytest.fail("unexpected request"))
    with pytest.raises(InterruptedError):
        live.ensure_live_models(download=True, stop_event=cancel)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(live_models, "_MODELS", {"det": ("bad", 3, "0" * 64)})
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("model/end2end.onnx", b"bad")
    data.seek(0)
    data.url = "https://test.invalid"
    monkeypatch.setattr(live_models, "urlopen", lambda *a, **kw: data)
    with pytest.raises(ValueError, match="SHA-256"):
        live.ensure_live_models(download=True)
    assert not list((tmp_path / "hub/checkpoints").iterdir())


def test_bad_sources_and_pre_cancelled_frames():
    with pytest.raises(ValueError):
        live.LiveOptions(mode="camera", sources=("0", "00")).validate()
    with pytest.raises(ValueError):
        live.LiveOptions(mode="camera", sources=("a.mp4",)).validate()
    with pytest.raises(ValueError):
        live.LiveOptions(mode="video", sources=("a.mp4",), offsets_s=(math.nan,)).validate()
    stop = threading.Event()
    stop.set()
    assert list(live.iter_live_frames(live.LiveOptions(mode="camera", sources=("0",)), stop)) == []
