package cn.motionlab.capture

import android.hardware.camera2.CameraCharacteristics as CC
import android.hardware.camera2.CameraMetadata as CM
import android.hardware.camera2.CaptureRequest as Q
import android.os.Build
import android.util.Range
import org.json.JSONArray
import org.json.JSONObject

internal val controlKeys = arrayOf("iso", "exposureNs", "ev", "zoom", "awb", "lockWhiteBalance",
    "codec", "rotation", "mirror", "previewCodec")

/** Keep per-lens controls out of the repeated mode table, particularly on high-resolution cameras. */
internal fun lensControls(profiles: List<CameraProfile>): JSONObject {
    val p = profiles.first()
    val cc = p.characteristics
    val out = JSONObject()
    fun range(key: String, values: Range<*>?) {
        if (values != null) out.put(key, JSONArray(listOf(values.lower, values.upper)))
    }
    range("ev", cc[CC.CONTROL_AE_COMPENSATION_RANGE])
    cc[CC.CONTROL_AE_COMPENSATION_STEP]?.toDouble()?.takeIf { it.isFinite() }?.let { out.put("evStep", it) }
    if (CM.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in
        (cc[CC.REQUEST_AVAILABLE_CAPABILITIES] ?: intArrayOf())) {
        range("iso", cc[CC.SENSOR_INFO_SENSITIVITY_RANGE])
        range("exposureNs", cc[CC.SENSOR_INFO_EXPOSURE_TIME_RANGE])
    }
    if (Build.VERSION.SDK_INT >= 30) range("zoom", cc[CC.CONTROL_ZOOM_RATIO_RANGE])
    out.put("awb", JSONArray(cc[CC.CONTROL_AWB_AVAILABLE_MODES]?.filter { it != CM.CONTROL_AWB_MODE_OFF }.orEmpty()))
    out.put("lockWhiteBalance", cc[CC.CONTROL_AWB_LOCK_AVAILABLE] == true)
    out.put("focusPoint", p.lockFocus && Q.CONTROL_AF_MODE_AUTO in p.afModes &&
        (cc[CC.CONTROL_MAX_REGIONS_AF] ?: 0) > 0)
    out.put("codecs", JSONArray(profiles.flatMap { it.encoders.map { e -> e.codec } }.distinct()))
    return out
}

internal fun CameraProfile.accepts(config: JSONObject): Boolean {
    val cc = characteristics
    if (config.has("rotation") && config.optInt("rotation", -1) !in listOf(0, 90, 180, 270)) return false
    if (config.optString("previewCodec", "avc") !in listOf("avc", "jpeg", "hevc", "source")) return false
    if (config.has("ev") && cc[CC.CONTROL_AE_COMPENSATION_RANGE]?.contains(config.optInt("ev")) != true) return false
    if (config.has("iso") || config.has("exposureNs")) {
        if (CM.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR !in
            (cc[CC.REQUEST_AVAILABLE_CAPABILITIES] ?: intArrayOf())) return false
        val exposure = config.optLong("exposureNs")
        if (cc[CC.SENSOR_INFO_SENSITIVITY_RANGE]?.contains(config.optInt("iso")) != true ||
            cc[CC.SENSOR_INFO_EXPOSURE_TIME_RANGE]?.contains(exposure) != true ||
            exposure > 1_000_000_000L / fps || config.optBoolean("lockExposure") || config.optInt("ev") != 0)
            return false
    }
    if (config.has("zoom") && (Build.VERSION.SDK_INT < 30 ||
            cc[CC.CONTROL_ZOOM_RATIO_RANGE]?.contains(config.optDouble("zoom").toFloat()) != true)) return false
    if (config.has("awb") && (config.optInt("awb") == CM.CONTROL_AWB_MODE_OFF ||
        config.optInt("awb") !in (cc[CC.CONTROL_AWB_AVAILABLE_MODES] ?: intArrayOf()))) return false
    if (config.optBoolean("lockWhiteBalance") && (cc[CC.CONTROL_AWB_LOCK_AVAILABLE] != true ||
        config.optInt("awb", CM.CONTROL_AWB_MODE_AUTO) != CM.CONTROL_AWB_MODE_AUTO)) return false
    return true
}

internal fun CameraProfile.applyControls(builder: Q.Builder, settings: JSONObject, locked: Boolean) {
    if (settings.has("iso")) {
        builder.set(Q.CONTROL_AE_MODE, CM.CONTROL_AE_MODE_OFF)
        builder.set(Q.SENSOR_EXPOSURE_TIME, settings.getLong("exposureNs"))
        builder.set(Q.SENSOR_SENSITIVITY, settings.getInt("iso"))
        builder.set(Q.SENSOR_FRAME_DURATION, 1_000_000_000L / fps)
    } else if (settings.has("ev")) {
        builder.set(Q.CONTROL_AE_EXPOSURE_COMPENSATION, settings.getInt("ev"))
    }
    if (Build.VERSION.SDK_INT >= 30 && settings.has("zoom"))
        builder.set(Q.CONTROL_ZOOM_RATIO, settings.getDouble("zoom").toFloat())
    if (settings.has("awb")) builder.set(Q.CONTROL_AWB_MODE, settings.getInt("awb"))
    if (settings.optBoolean("lockWhiteBalance")) builder.set(Q.CONTROL_AWB_LOCK, locked)
}
