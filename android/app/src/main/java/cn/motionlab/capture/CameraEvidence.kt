package cn.motionlab.capture

import android.graphics.Rect
import android.hardware.camera2.CameraCharacteristics as CC
import android.hardware.camera2.CameraMetadata as CM
import android.hardware.camera2.CaptureResult as R
import android.os.Build
import org.json.JSONArray
import org.json.JSONObject

/**
 * Camera2 evidence for one open camera. Characteristics describe the selected camera ID.
 * The frame is a separate result snapshot, not necessarily a sample saved by the encoder.
 * Neither is a calibration of the rotated, cropped, stabilized video.
 *
 * LENS_INTRINSIC_CALIBRATION = [fx, fy, cx, cy, skew] in pre-correction pixels,
 * origin at the top left of that rectangle, pixel centers at (x + .5, y + .5).
 * LENS_DISTORTION keeps Camera2 order [k1, k2, k3, p1, p2]. Do not use the
 * deprecated six-value radial distortion key or reorder this as OpenCV data.
 * Array rectangles retain Android's [left, top, right, bottom] exclusive bounds.
 */
internal class CameraEvidence(private val lens: String, private val cc: CC) {
    // Some vendors throw when reading an optional key. Losing one observation must
    // never cancel recording or lead to synthetic zeros in the sidecar.
    private inline fun <T> optional(read: () -> T?): T? = try {
        read()
    } catch (_: RuntimeException) {
        null
    }

    private fun <T> CC.read(key: CC.Key<T>) = optional { get(key) }
    private fun <T> R.read(key: R.Key<T>) = optional { get(key) }

    private val calibration = when (cc.read(CC.LENS_INFO_FOCUS_DISTANCE_CALIBRATION)) {
        CM.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_CALIBRATED -> "calibrated"
        CM.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_APPROXIMATE -> "approximate"
        CM.LENS_INFO_FOCUS_DISTANCE_CALIBRATION_UNCALIBRATED -> "uncalibrated"
        else -> null
    }
    private val focusUnit = when (calibration) {
        "calibrated", "approximate" -> "diopter"
        "uncalibrated" -> "uncalibrated"
        else -> "unknown"
    }

    private fun Float?.positive() = this?.takeIf { it.isFinite() && it > 0f }
    private fun R.focus() = read(R.LENS_FOCUS_DISTANCE)?.takeIf { it.isFinite() && it >= 0f }
    private fun Rect?.bounds() = this?.takeUnless { it.isEmpty }?.let {
        JSONArray(listOf(it.left, it.top, it.right, it.bottom))
    }

    private fun JSONObject.geometry(intrinsics: FloatArray?, distortion: FloatArray?) {
        if (intrinsics != null && intrinsics.size == 5 && intrinsics.all { it.isFinite() } &&
            intrinsics[0] > 0 && intrinsics[1] > 0
        ) put("intrinsicsPx", JSONArray(intrinsics.toList()))
        if (distortion != null && distortion.size == 5 && distortion.all { it.isFinite() })
            put("distortion", JSONArray(distortion.toList()))
    }

    /** One small snapshot for config and meta.json. Missing or invalid values are omitted. */
    fun json(result: R? = null): JSONObject {
        val pixelMode = if (Build.VERSION.SDK_INT >= 31) result?.read(R.SENSOR_PIXEL_MODE) else null
        val out = JSONObject().put("cameraId", lens)
            .put("intrinsicSpace", "preCorrectionPx")
            .put("sensorOrientationDeg", cc.read(CC.SENSOR_ORIENTATION))
            .put("focusCalibration", calibration)
        cc.read(CC.REQUEST_AVAILABLE_CAPABILITIES)?.let {
            val logical = CM.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA in it
            out.put("logicalMultiCamera", logical)
            if (!logical) out.put("physicalIds", JSONArray())
            else optional { cc.physicalCameraIds }?.let { ids ->
                if (ids.size in 1..32 && ids.all { id -> id.isNotBlank() && id.length <= 64 })
                    out.put("physicalIds", JSONArray(ids.sorted()))
            }
        }
        cc.read(CC.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.let { values ->
            if (values.size in 1..32 && values.all { it.isFinite() && it > 0 })
                out.put("focalLengthsMm", JSONArray(values.toList()))
        }
        cc.read(CC.SENSOR_INFO_PHYSICAL_SIZE)?.let {
            if (it.width.positive() != null && it.height.positive() != null)
                out.put("sensorMm", JSONArray(listOf(it.width, it.height)))
        }
        // A maximum-resolution sample and the ordinary sensor mode have separate
        // calibration domains. Never substitute one mode's missing values from the other.
        val pixels = if (Build.VERSION.SDK_INT >= 31 && pixelMode == CM.SENSOR_PIXEL_MODE_MAXIMUM_RESOLUTION) {
            out.put("preCorrectionPx", cc.read(CC.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE_MAXIMUM_RESOLUTION).bounds())
            out.put("activePx", cc.read(CC.SENSOR_INFO_ACTIVE_ARRAY_SIZE_MAXIMUM_RESOLUTION).bounds())
            out.geometry(cc.read(CC.LENS_INTRINSIC_CALIBRATION_MAXIMUM_RESOLUTION),
                cc.read(CC.LENS_DISTORTION_MAXIMUM_RESOLUTION))
            cc.read(CC.SENSOR_INFO_PIXEL_ARRAY_SIZE_MAXIMUM_RESOLUTION)
        } else {
            out.put("preCorrectionPx", cc.read(CC.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE).bounds())
            out.put("activePx", cc.read(CC.SENSOR_INFO_ACTIVE_ARRAY_SIZE).bounds())
            out.geometry(cc.read(CC.LENS_INTRINSIC_CALIBRATION), cc.read(CC.LENS_DISTORTION))
            cc.read(CC.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        }
        if (pixels != null && pixels.width > 0 && pixels.height > 0)
            out.put("pixelArrayPx", JSONArray(listOf(pixels.width, pixels.height)))
        val fields = listOf("focalLengthsMm", "sensorMm", "pixelArrayPx", "preCorrectionPx",
            "activePx", "intrinsicsPx", "distortion", "focusCalibration", "physicalIds")
        out.put("missing", JSONArray(fields.filterNot(out::has)))
        if (result != null) out.put("frame", snapshot(result, pixelMode))
        return out
    }

    private fun snapshot(result: R, pixelMode: Int?): JSONObject {
        val frame = modes(JSONObject(), result)
            .put("frameNumber", optional { result.frameNumber }?.takeIf { it >= 0 })
            .put("sensorNs", result.read(R.SENSOR_TIMESTAMP))
            .put("focalMm", result.read(R.LENS_FOCAL_LENGTH).positive())
            .put("aperture", result.read(R.LENS_APERTURE).positive())
            .put("physicalId", result.read(R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)?.takeIf { it.isNotBlank() })
            .put("pixelMode", pixelMode)
        frame.geometry(result.read(R.LENS_INTRINSIC_CALIBRATION), result.read(R.LENS_DISTORTION))
        result.focus()?.let { frame.put("focusDistance", it).put("focusUnit", focusUnit) }
        if (Build.VERSION.SDK_INT >= 31) frame.put("rotateAndCrop", result.read(R.SCALER_ROTATE_AND_CROP))
        if (Build.VERSION.SDK_INT >= 35) frame.put("physicalCropPx",
            result.read(R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_SENSOR_CROP_REGION).bounds())
        result.read(R.SCALER_CROP_REGION).bounds()?.let { crop ->
            // SCALER_CROP_REGION uses the post-zoom, logical camera coordinate system.
            val space = when (frame.optInt("distortionMode", -1)) {
                CM.DISTORTION_CORRECTION_MODE_OFF -> "preCorrectionPx"
                CM.DISTORTION_CORRECTION_MODE_FAST, CM.DISTORTION_CORRECTION_MODE_HIGH_QUALITY -> "activePx"
                else -> if (cc.read(CC.DISTORTION_CORRECTION_AVAILABLE_MODES)?.none {
                    it != CM.DISTORTION_CORRECTION_MODE_OFF
                } == true) "activePx" else "unknown"
            }
            frame.put("cropPx", crop).put("cropSpace", space)
        }
        return frame
    }

    private fun modes(row: JSONObject, result: R): JSONObject {
        if (Build.VERSION.SDK_INT >= 30) row.put("zoomRatio", result.read(R.CONTROL_ZOOM_RATIO).positive())
        return row.put("distortionMode", result.read(R.DISTORTION_CORRECTION_MODE))
            .put("eis", result.read(R.CONTROL_VIDEO_STABILIZATION_MODE))
            .put("ois", result.read(R.LENS_OPTICAL_STABILIZATION_MODE))
    }

    /** Add only varying scalar observations to a sensor row in frames.jsonl. */
    fun annotate(row: JSONObject, result: R): JSONObject {
        result.focus()?.let { row.put(if (focusUnit == "diopter") "focus_diopters" else "focus_raw", it) }
        return modes(row, result)
    }
}
