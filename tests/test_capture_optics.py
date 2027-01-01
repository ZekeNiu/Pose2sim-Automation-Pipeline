"""Desktop display of synthetic Android Camera2 observations."""
import pytest

from pose2sim_pipeline_gui.capture_optics import optics_lines


@pytest.mark.parametrize("config", [None, {}, {"lens": "0", "physicalLens": "3"}, {"optics": []}])
def test_old_or_malformed_config_has_no_optics_section(config):
    assert optics_lines(config) == []


def test_snapshot_and_static_data_keep_their_sources_and_sensor_coordinates():
    # Same dimensions and independent static / frame vectors as CameraEvidenceTest.
    optics = dict(cameraId="0", logicalMultiCamera=True, physicalIds=["2", "3"],
                  sensorMm=[6.4, 4.8], pixelArrayPx=[4096, 3072], sensorOrientationDeg=90,
                  preCorrectionPx=[12, 8, 4084, 3064], activePx=[48, 36, 4048, 3036],
                  intrinsicSpace="preCorrectionPx", intrinsicsPx=[2900, 2901, 2037, 1525, .5],
                  distortion=[.5, 0, .125, -.25, 0], focusCalibration="calibrated",
                  frame=dict(physicalId="3", focalMm=4.5, aperture=1.8, zoomRatio=1.25,
                             focusDistance=0, focusUnit="diopter", cropSpace="preCorrectionPx",
                             cropPx=[10, 12, 3010, 2012], physicalCropPx=[1, 3, 4001, 3003],
                             intrinsicsPx=[2902, 2903, 2035, 1526, 0]))
    lines = optics_lines(dict(width=1920, height=1080, optics=optics))
    assert len(lines) == 7
    assert all(s in lines[0] for s in ("逻辑相机 0", "快照物理镜头 3", "4.5 mm", "f/1.8", "1.25×"))
    assert "6.4 × 4.8 mm" in lines[1] and "4096 × 3072" in lines[1] and "90°" in lines[1]
    assert "对焦 0 D" in lines[2] and "预校正区" in lines[2] and "[10, 12, 3010, 2012]" in lines[2]
    assert "快照内参" in lines[3] and "2902 / 2903" in lines[3] and "2035 / 1526" in lines[3]
    assert "静态内参" in lines[4] and "2037 / 1525" in lines[4]
    assert "静态畸变" in lines[5] and lines[5].split()[-5:] == ["0.5", "0", "0.125", "-0.25", "0"]
    assert "传感器预校正区域" in lines[-1] and "不能直接替代" in lines[-1]


@pytest.mark.parametrize("point", [[0, 0], [-2, 400], [2304, 3500]])
def test_conflicting_principal_points_and_zero_distortion_are_flagged(point):
    optics = dict(intrinsicSpace="preCorrectionPx", preCorrectionPx=[2, 6, 4610, 3506],
                  intrinsicsPx=[3300, 3300, 2304, 1750, 0],
                  frame=dict(intrinsicsPx=[3300, 3300, *point, 0], distortion=[0]*5))
    lines = optics_lines({"optics": optics})
    assert "快照内参" in lines[3] and "主点异常" in lines[3]
    assert "静态内参" in lines[4] and "2304 / 1750" in lines[4] and "异常" not in lines[4]
    assert "全零" in lines[5]
    optics["frame"]["intrinsicsPx"] = optics["intrinsicsPx"]
    assert "静态内参" not in "".join(optics_lines({"optics": optics}))


def test_static_characteristics_are_never_presented_as_the_active_lens():
    optics = dict(cameraId="0", logicalMultiCamera=True, physicalIds=["ONLY_ID"],
                  focalLengthsMm=[8.7], intrinsicSpace="preCorrectionPx",
                  intrinsicsPx=[3300, 3301, 1511, 1455, 0], missing=["distortion"])
    summary = "\n".join(optics_lines({"optics": optics}))
    assert "无镜头快照" in summary and "静态内参" in summary and "未提供可用畸变系数" in summary
    optics["frame"] = dict(focusUnit="uncalibrated", focusDistance=27, cropSpace="activePx",
                           cropPx=[0, 0, 2000, 1500], distortion=[0, 0, 0, 0, 0])
    summary = "\n".join(optics_lines({"optics": optics}))
    assert "物理镜头 未确认" in summary and "焦距未知" in summary
    assert "ONLY_ID" not in summary and "8.7 mm" not in summary
    assert "27（未校准）" in summary and "27 D" not in summary
    assert "有效区" in summary and "快照畸变" in summary and "静态内参" in summary


def test_unknown_coordinate_space_and_missing_fields_remain_unknown():
    optics = dict(intrinsicSpace="unknown", intrinsicsPx=[1234, 1234, 511, 522, 0],
                  focusCalibration="approximate", frame=dict(focusUnit="diopter", focusDistance=1.25,
                                                             cropPx=[5, 3, 1925, 1083]))
    text = "\n".join(optics_lines({"optics": optics}))
    assert "1234" not in text and "未提供可用" in text and "坐标系未知" in text
    assert "约 1.25 D" in text and "尺寸未知" in text
    assert 3 <= len(optics_lines({"optics": {}})) <= 6


@pytest.mark.parametrize("bad", [True, None, {}, [], 10**500, float("inf"), float("-inf"), float("nan"),
                                 "<b>伪造</b>\n", "9" * 4000])
def test_untrusted_metadata_is_bounded_and_never_interpreted_as_markup_or_measurements(bad):
    optics = dict(cameraId=bad, sensorMm=[bad, 8], pixelArrayPx=[bad, 100], sensorOrientationDeg=bad,
                  intrinsicSpace="preCorrectionPx", intrinsicsPx=[bad, 5, 6, 7, 8],
                  distortion=[0, 0, 0, 0, bad], focusCalibration=bad,
                  frame=dict(physicalId=bad, focalMm=bad, aperture=bad, zoomRatio=bad, focusDistance=bad,
                             cropPx=[bad, 1, 2, 3], cropSpace=bad, intrinsicsPx=[1] * 80, distortion=[1]))
    lines = optics_lines({"optics": optics})
    assert 3 <= len(lines) <= 6 and all(len(s) < 120 and len(s.splitlines()) == 1 for s in lines)
    text = "".join(lines)
    assert all(s not in text for s in ("<", "nan", "inf", "True", "mm", "°", " px", "f/"))
    assert "焦距未知" in text and "对焦读数未知" in text and "未提供可用" in text
