from types import SimpleNamespace

import numpy as np
import pytest
from test_realtime_calibration import project, rig

from pose2sim_pipeline_gui.realtime_calibration_checks import image_coverage, scene_coverage, coverage_hint
from pose2sim_pipeline_gui.realtime_calibration_fit import fit_scene, reference_layout


def test_coverage_tracks_real_plate_extent_and_original_numbering():
    size = (300, 240)
    samples = [SimpleNamespace(uv=np.array([[25, 25], [190, 25], [190, 150], [25, 150]]))]
    lens = dict(image_coverage=image_coverage(size, samples))
    pixels = [None, (25, 25), (149, 133), (200, 140), (248, 211)]
    detail = scene_coverage(size, lens, pixels)
    assert detail == dict(count=4, outside=[4, 5], farthest=5, area="右下")
    assert "第 5 点" in coverage_hint(detail)
    assert not coverage_hint(scene_coverage(size, lens, pixels[:3]))
    assert scene_coverage((240, 300), lens, pixels) is None
    assert scene_coverage(size, None, pixels) is None


def test_camera_reports_are_collected_together_and_advice_does_not_refit():
    cameras = rig()
    xyz = np.array(reference_layout([.18, .15, .09], frame=True))
    pixels = {k: project(c, xyz).tolist() for k, c in cameras.items()}
    samples = [SimpleNamespace(uv=np.array([[1, 1], [2, 1], [2, 2], [1, 2]]))]
    quality = {k: dict(image_coverage=image_coverage(c.size, samples)) for k, c in cameras.items()}
    ordinary, _ = fit_scene(cameras, pixels, xyz * 1000)
    checked, detail = fit_scene(cameras, pixels, xyz * 1000, lens_quality=quality)
    for name in ordinary:
        np.testing.assert_array_equal(ordinary[name].extrinsic, checked[name].extrinsic)
        assert detail["scene_coverage"][name]["outside"]
    for p in pixels.values():
        p[0] = None
        p[7][0] += 40
    with pytest.raises(ValueError) as fail:
        fit_scene(cameras, pixels, xyz * 1000, lens_quality=quality, allow_hidden=True)
    assert all(name in str(fail.value) for name in cameras)
    assert "第 8 点" in str(fail.value) and "内参采样区" in str(fail.value)
