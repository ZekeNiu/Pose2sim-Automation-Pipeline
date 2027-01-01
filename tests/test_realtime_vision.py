"""Synthetic, deterministic checks. These tests require neither models nor cameras."""

import json

import numpy as np
import pytest

from pose2sim_pipeline_gui import realtime_vision as vision
from pose2sim_pipeline_gui.live_geometry import Camera
from pose2sim_pipeline_gui.realtime_metrics import Kinematics, estimate_com
from pose2sim_pipeline_gui.realtime_mono import mono_available


def test_four_crops_exact_same_tensor_as_per_pixel_normalization():
    class Model:
        mean = (123.675, 116.28, 103.53)
        std = (58.395, 57.12, 57.375)
        model_input_size = (16, 16)

        def preprocess(self, pixels, box):
            if self.mean is not None:
                pixels = (pixels - self.mean) / self.std
            return pixels, box, 1.0

    model = Model()
    samples = np.arange(256, dtype=np.uint8).reshape(16, 16)
    pixels = np.stack([samples, samples.T, 255 - samples], axis=2)
    crops = [(np.roll(pixels, i, axis=0), i) for i in range(4)]
    got, transforms = vision._pose_inputs(model, crops)
    ref = np.stack([model.preprocess(p, i)[0] for p, i in crops])
    assert np.array_equal(got, ref.transpose(0, 3, 1, 2).astype(np.float32))
    assert got.flags.c_contiguous and transforms == [(i, 1.0) for i in range(4)]


def _body():
    return {
        side + point: (x, y, z)
        for side, x in (("L", -0.2), ("R", 0.2))
        for point, y, z in (
            ("Ear", 1.7, 0.0),
            ("Shoulder", 1.5, 0.0),
            ("Elbow", 1.2, 0.0),
            ("Wrist", 0.95, 0.0),
            ("Hip", 1.0, 0.0),
            ("Knee", 0.5, 0.0),
            ("Ankle", 0.0, 0.0),
            ("Heel", 0.0, -0.05),
            ("BigToe", 0.0, 0.2),
        )
    }


def test_com_requires_all_segments_and_is_translation_equivariant():
    body = _body()
    com, missing = estimate_com(body)
    assert not missing and com[0] == pytest.approx(0.0, abs=1e-8)
    offset = np.array([0.1, 0.2, 0.4])
    moved = estimate_com({k: np.array(v) + offset for k, v in body.items()})[0]
    assert np.allclose(moved, com + offset)
    body.pop("LEar")
    assert estimate_com(body) == (None, ["LEar"])


def test_conventions_and_discontinuities():
    calc = Kinematics()
    body = _body()
    for i in range(5):
        t = i / 30.0
        points = {k: np.array(p) + (t, 0.0, 0.0) for k, p in body.items()}
        points["COM"] = estimate_com(points)[0]
        data = calc.update(points, t, "3d", "a")
        assert not data.keys() - vision.METRICS.keys()
        if i > 0:
            assert data["com_speed_m_s"] == pytest.approx(1.0)
    assert data["left_knee_deg"] == pytest.approx(0.0)
    assert data["trunk_tilt_deg"] == pytest.approx(0.0)
    assert data["left_ankle_deg"] == pytest.approx(90.0)
    assert data["knee_diff_deg"] == pytest.approx(0.0)
    assert data["pelvis_path_m"] == pytest.approx(t)
    assert data["pelvis_acc_m_s2"] == pytest.approx(0.0, abs=1e-8)
    no_axis = calc.update(points, 0.16, "3d", "a", vertical=False)
    assert "trunk_tilt_deg" not in no_axis and "com_y_m" not in no_axis
    assert "left_knee_deg" in no_axis
    for space in ("3d", "mono"):
        vals = calc.update(points, 0.2, space, "b", scale=False)
        assert all("_m" not in k for k in vals)
        assert "left_knee_deg_s" not in vals
    assert "pelvis_yaw_deg" not in vals
    assert "left_ankle_index_deg" in vals
    flat = {k: (x, -y) for k, (x, y, z) in points.items()}
    calc.update(flat, 0.23, "2d", "c")
    assert "left_knee_deg_s" in calc.update(flat, 0.25, "2d", "c")
    assert "left_knee_deg_s" not in calc.update(flat, 0.26, "2d", "c", trusted=False)
    assert "left_knee_deg_s" not in calc.update(flat, 0.3, "2d", "c")
    assert "left_knee_deg_s" not in calc.update(flat, 0.32, "2d", "new")
    assert "left_knee_deg_s" not in calc.update(flat, 0.9, "2d", "new")


def test_ambiguity_and_occlusion_do_not_reassign_target():
    a, b = np.array([10.0, 20.0, 70.0, 180.0]), np.array([190.0, 45.0, 320.0, 120.0])
    assert vision._select_box([a, b], None)[0] is None
    assert np.allclose(vision._select_box([b, a], a)[0], a)
    assert vision._select_box([b], a)[0] is None
    assert vision._select_box([a, a + 5], a)[0] is None
    assert vision._select_box([], b)[0] is None
    prior = _body()
    current = prior.copy()
    current["LKnee"], current["RKnee"] = prior["RKnee"], prior["LKnee"]
    current["LElbow"] = (22.0, 5.0, 1.0)
    info = {}
    vision._check_spatial(current, prior, info)
    assert not current.keys() & {"LKnee", "RKnee", "LElbow"}
    assert "左右" in info["LKnee"]["reason"] and "长度" in info["LElbow"]["reason"]


def test_derivative_timestamps_during_warmup_and_missing():
    engine = Kinematics()
    for i in range(8):
        t = 43.0 + i / 30.0
        values = engine.update({"LWrist": (0.0, 2.0 * (t - 43.0) ** 2, 0.0)}, t, "3d", "1")
        if i >= 2:
            assert values["left_wrist_acc_m_s2"] == pytest.approx(4.0)
        else:
            assert "left_wrist_acc_m_s2" not in values
    engine.update({}, 43.3, "3d", "1")
    restored = engine.update({"LWrist": (0.0, 0.3, 0.0)}, 43.33, "3d", "1")
    assert "left_wrist_speed_m_s" not in restored
    assert restored["left_wrist_path_m"] == 0.0


def _cameras():
    return {
        name: Camera.from_table(
            dict(
                size=[640, 480],
                matrix=[[550, 0, 320], [0, 550, 240], [0, 0, 1]],
                rotation=[0, 0, 0],
                translation=[offset, -0.8, 4.0],
                distortions=[0.0] * 5,
            )
        )
        for name, offset in (("a", -1.0), ("b", 0.8), ("c", 0.2))
    }


class FakeTracker:
    batch = False

    def __init__(self):
        self.tracks, self.missed = {}, {}

    def predict(self, images, times, indices):
        obs = {}
        for k in images:
            cam = _cameras()[k]
            obs[k] = {}
            for part, p in _body().items():
                u, v, z = cam.matrix @ cam.extrinsic @ [*p, 1.0]
                obs[k][part] = (u / z, v / z)
        return obs, {k: {p: 0.85 for p in v} for k, v in obs.items()}, {k: {"track": 1} for k in obs}


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(vision, "PoseEstimator", lambda *args, **kw: type("Detector", (), {"backend": "fake"}))
    monkeypatch.setattr(vision, "_Tracking", lambda *_: FakeTracker())
    return vision.Vision(device="cpu")


def test_geometry_uses_only_eligible_views_and_resets_on_dimension_change(engine):
    maps = _cameras()

    def infer(times, **kw):
        images = {k: np.zeros((480, 640, 3), np.uint8) for k in times}
        res = engine.process(
            images, times, {k: i for i, k in enumerate(times)}, maps, "a", kw.pop("trusted", set(times)), **kw
        )
        json.dumps(res, allow_nan=False)
        return res

    result = infer({"a": 0.11, "b": 0.12, "c": 0.15})
    assert result["space"] == "3d"
    assert result["quality"]["points"]["RShoulder"]["views"] == ["a", "b"]
    assert result["quality"]["skew_ms"] == pytest.approx(10.0)
    assert result["quality"]["reprojection_px"] < 1e-6
    assert result["com"] is not None
    assert infer({"a": 0.13, "b": 0.14})["metrics"]["com_speed_m_s"] == pytest.approx(0.0, abs=1e-8)
    engine.tracking.tracks["a"] = object()
    engine.tracking.missed["b"] = object()
    tracker = engine.tracking
    engine.reset()
    assert tracker is engine.tracking and not tracker.tracks and not tracker.missed
    assert "com_speed_m_s" not in infer({"a": 0.14, "b": 0.15})["metrics"]
    fallback = infer({"a": 0.16, "b": 0.20})
    assert fallback["space"] == "2d" and "left_knee_deg_s" not in fallback["metrics"]
    assert "left_knee_deg_s" in infer({"a": 0.18})["metrics"]
    assert infer({"a": 0.19, "b": 0.2}, trusted={"a"})["space"] == "2d"
    assert not infer({"c": 0.2})["metrics"]
    relative = infer({"a": 0.3, "b": 0.31}, scale=False)
    assert relative["space"] == "3d" and "com_x_m" not in relative["metrics"]
    assert not relative["quality"]["metric_scale"]
    assert infer({"b": 0.34, "c": 0.35})["space"] == "3d"
    assert not infer({})["metrics"]
    engine.close()


def test_mono_failure_preserves_projection(engine, tmp_path, monkeypatch):
    from pose2sim_pipeline_gui import realtime_mono

    monkeypatch.setattr(realtime_mono, "_HOME", tmp_path)
    assert not mono_available()
    engine.mode = "mono"

    class Failed:
        def infer(self, bgr):
            raise RuntimeError("单目失败")

        def close(self):
            pass

    engine.mono = Failed()
    image = np.zeros((480, 640, 3), np.uint8)
    result = engine.process({"a": image}, {"a": 0.1}, {"a": 1}, {}, "a", {"a"})
    assert "单目失败" in result["status"] and result["space"] == "2d"
    assert "left_knee_deg" in result["metrics"] and "left_knee_deg_s" not in result["metrics"]
    engine.close()
