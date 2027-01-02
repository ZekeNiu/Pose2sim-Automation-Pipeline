"""Detector and pose inputs are independent. No camera or model files are used."""

from contextlib import closing
from types import SimpleNamespace as NS

import numpy as np
import pytest

from pose2sim_pipeline_gui import realtime_vision as rv


BOX = np.array([16.0, 12.0, 96.0, 124.0])


class Subject:
    def __init__(self):
        self.boxes = [BOX]
        self.x = 42.0
        self.missing = set()
        self.crops = []
        self.searches = []

    def det_model(self, image):
        self.searches.append(int(image[0, 0, 0]))
        return self.boxes

    def pose_model(self, image, bboxes):
        self.crops.append(bboxes[0].copy())
        points = dict.fromkeys(rv.HALPE_26, (self.x, 40.0))
        points.update(LHip=(self.x, 62), LKnee=(self.x, 82), LAnkle=(self.x + image[0, 0, 0], 110))
        score = [0.2 if k in self.missing else 0.8 for k in points]
        return np.array([list(points.values())]), np.array([score])


@pytest.fixture
def subject(monkeypatch):
    person = Subject()
    monkeypatch.setattr(
        rv, "PoseEstimator", lambda options, *args, **kw: NS(options=options, model=person, backend="stub")
    )
    with closing(rv.Vision(mode="2d", quality="accurate", device="cpu")) as model:
        def sample(index, pixel=None, stamp=None, width=192):
            image = np.full((144, width, 3), index if pixel is None else pixel, np.uint8)
            result = model.process(
                {"a": image}, {"a": index / 60 if stamp is None else stamp}, {"a": index}, {}, "a", {"a"}
            )
            return result["quality"]["views"]["a"], result["points2d"]["a"], result["metrics"]

        yield person, sample


def test_stable_sampling_preserves_current_pixels_and_real_motion_peaks(subject):
    person, sample = subject
    initial, _, _ = sample(0)
    sample(1)
    person.boxes = [BOX + 4.0]
    moved, points, metrics = sample(2, pixel=28)
    assert moved["track"] == initial["track"]
    assert moved["pose_crop"] == initial["box"] and moved["box"] == (BOX + 4).tolist()
    assert all(np.array_equal(crop, BOX) for crop in person.crops)
    assert points["LAnkle"] == (70, 110) and metrics["left_knee_deg"] == pytest.approx(45)
    assert sample(3, pixel=0)[2]["left_knee_deg"] == pytest.approx(0)
    person.boxes = [BOX + 8.0]
    # Small incremental changes must eventually exceed the fixed margin.
    assert "pose_crop" not in sample(4)[0]
    assert np.array_equal(person.crops[-1], BOX + 8)


def test_partial_visibility_or_second_candidate_uses_current_detection(subject):
    person, sample = subject
    sample(0)
    person.missing = {"RWrist"}
    assert "RWrist" not in sample(1)[1]
    person.boxes = [BOX + 1.0]
    assert "pose_crop" not in sample(2)[0]
    assert np.array_equal(person.crops[-1], BOX + 1)
    person.missing.clear()
    sample(3)
    person.boxes = [BOX + 2.0, BOX + [90, 0, 90, 0]]
    assert "pose_crop" not in sample(4)[0]
    assert np.array_equal(person.crops[-1], BOX + 2)


def test_empty_refresh_ends_history_and_next_frame_gets_one_fresh_search(subject):
    person, sample = subject
    previous, _, _ = sample(0)
    assert "left_knee_deg_s" in sample(1)[2]
    person.boxes = []
    missing, points, metrics = sample(2)
    assert not points and not metrics and missing["retry_s"] == 0
    assert "track" not in missing and "未检测" in missing["reason"]
    person.boxes = [BOX + 2]
    new, points, metrics = sample(3)
    assert person.searches == [0, 2, 3]
    assert points and new["track"] != previous["track"] and "pose_crop" not in new
    assert new["segment_changed"] and "left_knee_deg_s" not in metrics
    sample(4)
    person.boxes = []
    sample(5)
    assert sample(6)[0]["retry_s"] == pytest.approx(0.075 - 1 / 60)
    assert not sample(7)[1] and person.searches == [0, 2, 3, 5, 6]
    person.boxes = [BOX]
    assert sample(10)[1] and person.searches[-1] == 10


def test_edge_of_image_lacks_padding_for_a_stable_crop(subject):
    person, sample = subject
    person.x = 3.0
    person.boxes = [BOX - [15, 0, 15, 0]]
    sample(0)
    sample(1)
    person.boxes = [BOX - [13, 0, 13, 0]]
    assert "pose_crop" not in sample(2)[0]
    assert np.array_equal(person.crops[-1], person.boxes[0])


def test_ambiguous_refresh_and_unrelated_poses_must_break_the_track(subject):
    person, sample = subject
    old, _, _ = sample(0)
    sample(1)
    person.boxes = [BOX + 1, BOX - 1]
    missing, pts, metrics = sample(2)
    assert not pts and not metrics and missing["retry_s"] > 0
    assert "不明确" in missing["reason"] and len(person.crops) == 2
    assert "多人" in sample(8)[0]["reason"]
    person.boxes = [BOX]
    new, _, _ = sample(13)
    assert new["track"] != old["track"]
    person.x += 76
    view, pts, metrics = sample(14)
    assert not pts and not metrics and "突变" in view["reason"]
    assert sample(15)[0]["track"] != new["track"]


@pytest.mark.parametrize("count", [0, 1, 2])
def test_sudden_partial_pose_is_checked_between_refreshes_without_blunting_motion(subject, count):
    person, sample = subject
    old, _, _ = sample(0)
    person.x += 22.0
    person.missing = {"RWrist"}
    person.boxes = [BOX + [22, 0, 22, 0], BOX + [90, 0, 90, 0]][:count]
    view, points, metrics = sample(1, pixel=28)
    assert person.searches == [0, 28] and view["verification_detections"] == count
    if count == 1:
        assert view["track"] == old["track"] and points["LAnkle"] == (92.0, 110.0)
        assert metrics["left_knee_deg"] == pytest.approx(45)
    else:
        assert not points and not metrics and "track" not in view and view["reason"]
        person.boxes = [BOX]
        fresh, _, metrics = sample(2)
        assert fresh["track"] != old["track"] and "left_knee_deg_s" not in metrics


@pytest.mark.parametrize("change", [dict(stamp=0.55), dict(stamp=0), dict(width=196)])
def test_clock_breaks_and_shape_changes_discard_crop_and_track(subject, change):
    person, sample = subject
    old, _, _ = sample(0)
    person.boxes = [BOX + 1]
    new, _, _ = sample(1, **change)
    assert "pose_crop" not in new and new["track"] != old["track"]
    assert np.array_equal(person.crops[-1], BOX + 1)
