package cn.motionlab.capture

import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics as CC
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata as CM
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.util.Range
import android.util.Size
import org.json.JSONObject
import kotlin.math.abs

/** Candidates only. Preparation checks the real stream combination and cadence. */
internal data class CameraProfile(
    val lens: String,
    val name: String,
    val size: Size,
    val rate: Range<Int>,
    val encoder: String,
    val bitrate: Int,
    val characteristics: CC,
    val preview: Size?
) {
    val fps get() = rate.upper
    val afModes get() = characteristics[CC.CONTROL_AF_AVAILABLE_MODES] ?: intArrayOf()
    val lockFocus get() = CM.CONTROL_AF_MODE_AUTO in afModes ||
        CM.CONTROL_AF_MODE_CONTINUOUS_VIDEO in afModes
    val lockExposure get() = characteristics[CC.CONTROL_AE_LOCK_AVAILABLE] == true
    val stabilize get() = CM.CONTROL_VIDEO_STABILIZATION_MODE_ON in
        (characteristics[CC.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES] ?: intArrayOf())
    val realtime get() = characteristics[CC.SENSOR_INFO_TIMESTAMP_SOURCE] ==
        CM.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME

    fun describe(): JSONObject = JSONObject()
        .put("lens", lens).put("name", name)
        .put("width", size.width).put("height", size.height).put("fps", fps)
        .put("lockFocus", lockFocus).put("lockExposure", lockExposure)
        .put("stabilize", stabilize)

    fun matches(config: JSONObject): Boolean =
        config.optString("lens") == lens && config.optInt("width") == size.width &&
            config.optInt("height") == size.height && config.optInt("fps") == fps
}

internal fun cameraProfiles(manager: CameraManager): List<CameraProfile> {
    val encoders = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.mapNotNull { info ->
        if (!info.isEncoder || !info.isHardwareAccelerated) return@mapNotNull null
        val caps = runCatching { info.getCapabilitiesForType(MediaFormat.MIMETYPE_VIDEO_AVC) }
            .getOrNull() ?: return@mapNotNull null
        if (MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface !in caps.colorFormats)
            return@mapNotNull null
        info.name to (caps.videoCapabilities ?: return@mapNotNull null)
    }
    val result = mutableListOf<CameraProfile>()
    val lenses = manager.cameraIdList.mapNotNull { lens ->
        runCatching { lens to manager.getCameraCharacteristics(lens) }.getOrNull()
    }.sortedBy { it.second[CC.LENS_FACING] != CC.LENS_FACING_BACK }
    for ((lens, cc) in lenses) {
        val map = cc[CC.SCALER_STREAM_CONFIGURATION_MAP] ?: continue
        val available = map.getOutputSizes(MediaCodec::class.java)?.toList() ?: continue
        val rates = cc[CC.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES] ?: continue
        val facing = when (cc[CC.LENS_FACING]) {
            CC.LENS_FACING_BACK -> "后置"
            CC.LENS_FACING_FRONT -> "前置"
            else -> "外接"
        }
        val name = "$facing · $lens"
        val previewSizes = map.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
        // Regular sessions only. Slow-motion modes need separate timing and validation.
        for (size in listOf(Size(1920, 1080), Size(1280, 720), Size(3840, 2160))) {
            if (size !in available) continue
            val duration = map.getOutputMinFrameDuration(MediaCodec::class.java, size)
            for (fps in listOf(60, 30, 50, 25, 24)) {
                val range = rates.filter { it.upper == fps }.maxByOrNull { it.lower } ?: continue
                if (duration * fps > 1_030_000_000L) continue
                val encoder = encoders.firstOrNull { (_, caps) ->
                    caps.areSizeAndRateSupported(size.width, size.height, fps.toDouble())
                } ?: continue
                val bitrate = encoder.second.bitrateRange.clamp(
                    (size.width * size.height * fps.toDouble() * 0.165).toInt()
                        .coerceIn(5_000_000, 70_000_000))
                val preview = previewSizes.filter {
                    it.width in 320..1280 &&
                        map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, it) * fps <= 1_030_000_000L
                }.minByOrNull { abs(it.width - 640) + if (it.width * 9 == it.height * 16) 0 else 300 }
                result.add(CameraProfile(lens, name, size, range, encoder.first,
                    bitrate, cc, preview))
            }
        }
    }
    return result
}
