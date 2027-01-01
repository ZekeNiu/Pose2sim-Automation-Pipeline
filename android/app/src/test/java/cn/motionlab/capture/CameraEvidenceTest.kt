package cn.motionlab.capture

import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics as CC
import android.hardware.camera2.CameraMetadata as CM
import android.hardware.camera2.CaptureResult as R
import android.util.Size
import android.util.SizeF
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowCameraCharacteristics
import org.robolectric.shadows.ShadowCaptureResult

/** Synthetic Camera2 observations. No camera or calibration files are opened. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class CameraEvidenceTest {
    private val cc = ShadowCameraCharacteristics.newCameraCharacteristics()
    private val result = ShadowCaptureResult.newCaptureResult()

    @Test fun cameraAndFrameKeepDistinctOpticsAndCoordinateSystems() {
        shadowOf(cc).apply {
            set(CC.REQUEST_AVAILABLE_CAPABILITIES, intArrayOf(CM.REQUEST_AVAILABLE_CAPABILITIES_BACKWARD_COMPATIBLE))
            set(CC.SENSOR_INFO_PIXEL_ARRAY_SIZE, Size(4096, 3072))
            set(CC.SENSOR_INFO_PHYSICAL_SIZE, SizeF(6.4f, 4.8f))
            set(CC.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE, Rect(12, 8, 4084, 3064))
            set(CC.SENSOR_INFO_ACTIVE_ARRAY_SIZE, Rect(48, 36, 4048, 3036))
            set(CC.LENS_INFO_AVAILABLE_FOCAL_LENGTHS, floatArrayOf(4.5f))
            set(CC.LENS_INFO_FOCUS_DISTANCE_CALIBRATION, CM.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_CALIBRATED)
            set(CC.LENS_INTRINSIC_CALIBRATION, floatArrayOf(2900f, 2901f, 2037f, 1525f, 0.5f))
            set(CC.LENS_DISTORTION, floatArrayOf(0.5f, 0f, 0.125f, -0.25f, 0f))
        }
        shadowOf(result).apply {
            set(R.SENSOR_TIMESTAMP, 12345678901234L)
            set(R.LENS_FOCAL_LENGTH, 4.5f)
            set(R.LENS_FOCUS_DISTANCE, 0f)
            set(R.LENS_INTRINSIC_CALIBRATION, floatArrayOf(2902f, 2903f, 2035f, 1526f, 0f))
            set(R.SCALER_CROP_REGION, Rect(10, 12, 3010, 2012))
            set(R.DISTORTION_CORRECTION_MODE, CM.DISTORTION_CORRECTION_MODE_OFF)
            set(R.CONTROL_ZOOM_RATIO, 1.25f)
            set(R.CONTROL_VIDEO_STABILIZATION_MODE, CM.CONTROL_VIDEO_STABILIZATION_MODE_PREVIEW_STABILIZATION)
            set(R.LENS_OPTICAL_STABILIZATION_MODE, CM.LENS_OPTICAL_STABILIZATION_MODE_OFF)
        }
        val optics = CameraEvidence("1", cc)
        val out = JSONObject(optics.json(result).toString())
        assertEquals("1", out.getString("cameraId"))
        assertEquals("[4096,3072]", out.getJSONArray("pixelArrayPx").toString())
        assertEquals("[12,8,4084,3064]", out.getJSONArray("preCorrectionPx").toString())
        assertEquals("[48,36,4048,3036]", out.getJSONArray("activePx").toString())
        assertEquals("preCorrectionPx", out.getString("intrinsicSpace"))
        assertEquals(2037.0, out.getJSONArray("intrinsicsPx").getDouble(2), 0.0)
        assertEquals(0.5, out.getJSONArray("intrinsicsPx").getDouble(4), 0.0)
        assertEquals(0.125, out.getJSONArray("distortion").getDouble(2), 0.0)
        assertEquals(-0.25, out.getJSONArray("distortion").getDouble(3), 0.0)
        assertEquals(0, out.getJSONArray("missing").length())
        val frame = out.getJSONObject("frame")
        assertEquals(12345678901234L, frame.getLong("sensorNs"))
        assertEquals(2035, frame.getJSONArray("intrinsicsPx").getInt(2))
        assertFalse(frame.has("distortion"))
        assertEquals("[10,12,3010,2012]", frame.getJSONArray("cropPx").toString())
        assertEquals("preCorrectionPx", frame.getString("cropSpace"))
        assertEquals("diopter", frame.getString("focusUnit"))
        val row = optics.annotate(JSONObject().put("kind", "sensor"), result)
        assertEquals(0.0, row.getDouble("focus_diopters"), 0.0)
        assertEquals(1.25, row.getDouble("zoomRatio"), 0.0)
        assertEquals(2, row.getInt("eis"))
        assertEquals(0, row.getInt("ois"))
        assertEquals(0, row.getInt("distortionMode"))
        assertEquals("sensor", row.getString("kind"))
        assertFalse(row.has("intrinsicsPx") || row.has("distortion"))
        assertFalse(optics.json().has("frame"))
    }

    @Test fun missingOrInvalidValuesStayUnknownAndDoNotBreakJson() {
        shadowOf(cc).apply {
            set(CC.LENS_INTRINSIC_CALIBRATION, floatArrayOf(0f, 0f, 0f, 0f, 0f))
            set(CC.LENS_DISTORTION, floatArrayOf(0f, Float.NaN, 0f, 0f, 0f))
            set(CC.LENS_INFO_AVAILABLE_FOCAL_LENGTHS, floatArrayOf(Float.POSITIVE_INFINITY))
        }
        shadowOf(result).apply {
            set(R.LENS_INTRINSIC_CALIBRATION, floatArrayOf(1f, 2f))
            set(R.LENS_FOCUS_DISTANCE, Float.NaN)
            set(R.CONTROL_ZOOM_RATIO, -1f)
        }
        val optics = CameraEvidence("0", cc)
        val out = JSONObject(optics.json(result).toString())
        val missing = out.getJSONArray("missing")
        for (k in listOf("intrinsicsPx", "distortion", "focalLengthsMm", "sensorMm")) {
            assertFalse(out.has(k))
            assertTrue((0 until missing.length()).any { missing.getString(it) == k })
        }
        val frame = out.getJSONObject("frame")
        assertFalse(frame.has("intrinsicsPx") || frame.has("focusDistance") || frame.has("zoomRatio"))
        assertEquals(0, optics.annotate(JSONObject(), result).length())
    }

    @Test fun physicalCameraAndFocusScaleAreKeptSeparateFromLogicalCrop() {
        shadowOf(cc).set(CC.LENS_INFO_FOCUS_DISTANCE_CALIBRATION, CM.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_UNCALIBRATED)
        shadowOf(result).apply {
            set(R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID, "7")
            set(R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_SENSOR_CROP_REGION, Rect(1, 3, 4001, 3003))
            set(R.SCALER_CROP_REGION, Rect(0, 0, 2000, 1500))
            set(R.DISTORTION_CORRECTION_MODE, CM.DISTORTION_CORRECTION_MODE_FAST)
            set(R.LENS_FOCUS_DISTANCE, 27f)
        }
        val optics = CameraEvidence("0", cc)
        val frame = optics.json(result).getJSONObject("frame")
        assertEquals("7", frame.getString("physicalId"))
        assertEquals("[1,3,4001,3003]", frame.getJSONArray("physicalCropPx").toString())
        assertEquals("activePx", frame.getString("cropSpace"))
        assertEquals("uncalibrated", frame.getString("focusUnit"))
        val row = optics.annotate(JSONObject(), result)
        assertFalse(row.has("focus_diopters"))
        assertEquals(27.0, row.getDouble("focus_raw"), 0.0)
    }

    @Test fun maximumResolutionCannotBorrowOrdinaryModeIntrinsics() {
        shadowOf(cc).apply {
            set(CC.LENS_INTRINSIC_CALIBRATION, floatArrayOf(900f, 901f, 1000f, 750f, 0f))
            set(CC.SENSOR_INFO_PIXEL_ARRAY_SIZE_MAXIMUM_RESOLUTION, Size(8000, 6000))
        }
        shadowOf(result).set(R.SENSOR_PIXEL_MODE, CM.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION)
        val optics = CameraEvidence("0", cc)
        assertTrue(optics.json().has("intrinsicsPx"))
        val out = optics.json(result)
        assertFalse(out.has("intrinsicsPx"))
        assertEquals(8000, out.getJSONArray("pixelArrayPx").getInt(0))
    }
}
