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

internal data class AvcEncoder(val name: String, val bitrate: Int, val codec: String = "avc")

/** Candidates only. Preparation checks the real stream combination and cadence. */
internal data class CameraProfile(
    val lens: String,
    val name: String,
    val size: Size,
    val rate: Range<Int>,
    val characteristics: CC,
    val encoders: List<AvcEncoder>,
    val previews: List<Size>
) {
    val fps get() = rate.upper
    val encoder get() = encoders.first().name
    val codec get() = encoders.first().codec
    val bitrate get() = encoders.first().bitrate
    val preview get() = previews.firstOrNull()
    val afModes get() = characteristics[CC.CONTROL_AF_AVAILABLE_MODES] ?: intArrayOf()
    val lockFocus get() = (CM.CONTROL_AF_MODE_AUTO in afModes ||
        CM.CONTROL_AF_MODE_CONTINUOUS_VIDEO in afModes) &&
        characteristics[CC.LENS_INFO_MINIMUM_FOCUS_DISTANCE] != 0f
    val lockExposure get() = characteristics[CC.CONTROL_AE_LOCK_AVAILABLE] == true
    val stabilize get() = CM.CONTROL_VIDEO_STABILIZATION_MODE_ON in
        (characteristics[CC.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES] ?: intArrayOf())
    val realtime get() = characteristics[CC.SENSOR_INFO_TIMESTAMP_SOURCE] ==
        CM.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME

    fun describe(): JSONObject = JSONObject()
        .put("lens", lens).put("name", name)
        .put("width", size.width).put("height", size.height).put("fps", fps)
        .put("fpsMin", rate.lower)
        .put("lockFocus", lockFocus).put("lockExposure", lockExposure)
        .put("stabilize", stabilize)

    fun matches(config: JSONObject): Boolean =
        config.optString("lens") == lens && config.optInt("width") == size.width &&
            config.optInt("height") == size.height && config.optInt("fps") == fps

    fun alternateEncoder() = if (encoders.size > 1) copy(encoders = encoders.drop(1)) else null

    fun forCodec(codec: String): CameraProfile? =
        encoders.filter { it.codec == codec }.takeIf { it.isNotEmpty() }?.let { copy(encoders = it) }

    fun alternatePreview(previewOnly: Boolean): CameraProfile? {
        if (previews.isEmpty() || (previewOnly && previews.size == 1)) return null
        return copy(previews = previews.drop(1))
    }
}

internal fun Size.sameAspect(other: Size) = width.toLong() * other.height == height.toLong() * other.width

// Some LEGACY cameras report zero duration. Treat that as unknown for ordinary
// modes only. An advertised high rate additionally needs a positive timing bound.
private fun permitsRate(durationNs: Long, fps: Int): Boolean =
    if (durationNs == 0L) fps <= 60 else durationNs in 1..(1_030_000_000L / fps)

private fun previewOptions(video: Size, fps: Int, streams: Map<Size, Long>): List<Size> {
    val candidates = streams.keys.filter {
        it.width in 2..1280 && it.height in 2..1280 && it.width % 2 == 0 && it.height % 2 == 0 &&
            it.width * it.height <= 1280 * 720 && permitsRate(streams.getValue(it), fps)
    }
    // Avoid tiny matched thumbnails when a usable viewfinder is available.
    val usable = candidates.filter { minOf(it.width, it.height) >= 240 }.ifEmpty { candidates }
    val cost = compareBy<Size>({ abs(maxOf(it.width, it.height) - 640) }, { it.width * it.height })
    val preferred = usable.filter { it.sameAspect(video) }.minWithOrNull(cost)
        ?: usable.minWithOrNull(cost) ?: return emptyList()
    // If the combined session is rejected or too slow, try one other low-load stream.
    val fallback = usable.filter {
        it != preferred && it.width * it.height <= preferred.width * preferred.height
    }.minWithOrNull(cost)
    return listOfNotNull(preferred, fallback)
}

/** Only ordinary Camera2 AE ranges and MediaCodec outputs enter this intersection.
 * No constrained high-speed sizes, interpolated rates or slow-motion time scaling. */
internal fun regularProfiles(
    lens: String, name: String, cc: CC,
    videos: Map<Size, Long>, rates: List<Range<Int>>, previews: Map<Size, Long>,
    encoders: (Size, Int) -> List<AvcEncoder>
): List<CameraProfile> {
    // Keep the narrowest range for each selectable ceiling, preferring fixed FPS.
    val ranges = rates.filter { it.lower > 0 && it.upper <= 16384 }
        .sortedByDescending { it.lower }.distinctBy { it.upper }
        .sortedBy { abs(it.upper - 30) }
    val sizes = videos.keys.filter { it.width in 1..16384 && it.height in 1..16384 }
        .sortedBy { abs(it.width - 1920) + abs(it.height - 1080) }
    return buildList {
        for (size in sizes) for (rate in ranges) {
            val fps = rate.upper
            if (!permitsRate(videos.getValue(size), fps)) continue
            val codecs = encoders(size, fps)
            if (codecs.isEmpty()) continue
            add(CameraProfile(lens, name, size, rate, cc, codecs, previewOptions(size, fps, previews)))
        }
    }.sortedBy { it.preview == null }
}

// The capability list travels with the initial status. Spend its byte budget round-robin
// so a camera with many combinations cannot crowd out the other lenses.
internal fun boundedProfiles(groups: List<List<CameraProfile>>, limit: Int = 40 * 1024): List<CameraProfile> {
    var remaining = limit - 2
    val kept = groups.map { mutableListOf<CameraProfile>() }
    for (i in 0 until (groups.maxOfOrNull { it.size } ?: 0)) {
        for ((index, group) in groups.withIndex()) {
            val profile = group.getOrNull(i) ?: continue
            val cost = profile.describe().toString().toByteArray().size + 1
            if (cost > remaining) continue
            remaining -= cost
            kept[index].add(profile)
        }
    }
    return kept.flatten()
}

internal fun cameraProfiles(manager: CameraManager): List<CameraProfile> {
    val hardware = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.filter {
        it.isEncoder && it.isHardwareAccelerated && !it.isAlias
    }
    val encoders = listOf("avc", "hevc").associateWith { codec ->
        hardware.mapNotNull { info ->
            val caps = runCatching { info.getCapabilitiesForType("video/$codec") }
                .getOrNull() ?: return@mapNotNull null
            if (MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface !in caps.colorFormats)
                return@mapNotNull null
            info.name to (caps.videoCapabilities ?: return@mapNotNull null)
        }
    }
    // Identical size/rate pairs on different lenses share the encoder capability query.
    val cache = mutableMapOf<Pair<Size, Int>, List<AvcEncoder>>()
    fun candidates(size: Size, fps: Int) = cache.getOrPut(size to fps) {
        val target = (size.width.toDouble() * size.height * fps * 0.165).toInt()
            .coerceIn(5_000_000, 70_000_000)
        encoders.flatMap { (codec, implementations) ->
            implementations.mapNotNull { (name, caps) ->
                runCatching {
                    if (caps.areSizeAndRateSupported(size.width, size.height, fps.toDouble()))
                        AvcEncoder(name, caps.bitrateRange.clamp(target), codec) else null
                }.getOrNull()
            }.take(2)
        }.takeIf { it.firstOrNull()?.codec == "avc" } ?: emptyList()
    }
    val lenses = manager.cameraIdList.mapNotNull { lens ->
        runCatching { lens to manager.getCameraCharacteristics(lens) }.getOrNull()
    }.sortedBy { it.second[CC.LENS_FACING] != CC.LENS_FACING_BACK }
    val groups = lenses.mapNotNull { (lens, cc) ->
        val map = cc[CC.SCALER_STREAM_CONFIGURATION_MAP] ?: return@mapNotNull null
        val rates = cc[CC.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES] ?: return@mapNotNull null
        val facing = when (cc[CC.LENS_FACING]) {
            CC.LENS_FACING_BACK -> "后置"
            CC.LENS_FACING_FRONT -> "前置"
            else -> "外接"
        }
        val videos = map.getOutputSizes(MediaCodec::class.java)?.associateWith { size ->
            runCatching { map.getOutputMinFrameDuration(MediaCodec::class.java, size) }.getOrDefault(-1L)
        } ?: return@mapNotNull null
        val previews = map.getOutputSizes(ImageFormat.YUV_420_888)?.associateWith { size ->
            runCatching { map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, size) }.getOrDefault(-1L)
        }.orEmpty()
        regularProfiles(lens, "$facing · $lens", cc, videos, rates.toList(), previews, ::candidates)
    }
    return boundedProfiles(groups)
}
