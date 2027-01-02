package cn.motionlab.capture

import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaCodecList
import android.media.MediaFormat
import android.os.Bundle
import android.os.SystemClock
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.util.concurrent.ScheduledThreadPoolExecutor
import java.util.concurrent.ScheduledFuture
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicLong
import org.json.JSONObject

internal data class MonitorFrame(val meta: JSONObject, val bytes: ByteArray,
                                 val created: Long = SystemClock.elapsedRealtime(), val stats: PreviewStats? = null)

/** ImageReader and Camera2 callbacks run on different loopers. Match only an exact, unique timestamp. */
internal class PreviewEvidence(
    private val session: Long,
    private val lens: String,
    private val realtime: Boolean,
    private val options: JSONObject
) {
    private val rows = LinkedHashMap<Long, JSONObject?>()
    private var serial = 0L
    val capture = options.optString("capture")
    val useSource = capture.isNotEmpty() && options.optString("previewCodec") == "source"

    @Synchronized fun add(sensor: Long, row: JSONObject) {
        rows[sensor] = if (rows.containsKey(sensor)) null else row
        if (rows.size > 48) rows.remove(rows.keys.first())
    }

    @Synchronized fun encoded(us: Long, rotation: Int): JSONObject {
        val sensor = rows.keys.singleOrNull { kotlin.math.abs(us * 1000L - it) < 1000L }
        return header(sensor ?: 0L, rotation).put("encoder_us", us)
    }

    @Synchronized fun header(sensor: Long, rotation: Int): JSONObject {
        val row = rows[sensor]
        val index = serial++
        return JSONObject().apply {
            row?.keys()?.forEach { key -> put(key, row.get(key)) }
            put("matched", row != null && sensor > 0)
            put("timeSource", if (realtime && row != null && sensor > 0) "sensor_realtime" else "unknown")
            put("sensor_ns", sensor.takeIf { it > 0 })
            put("frame", row?.optLong("frame") ?: index)
            put("previewIndex", index)
            put("session", session)
            put("lens", lens)
            put("focusDistance", row?.opt("focus_diopters") ?: row?.opt("focus_raw"))
            put("physicalId", row?.opt("physicalLens"))
            put("focalMm", row?.opt("focal_mm"))
            put("distortionCorrection", row?.opt("distortionMode"))
            put("rotation", rotation)
            put("mirror", options.optBoolean("mirror"))
            put("requestedPreview", options.optString("previewCodec", "avc"))
            put("capture", options.optString("capture"))
            put("recordingCodec", options.optString("codec", "avc"))
        }
    }

    fun reconcile(meta: JSONObject) {
        if (meta.optBoolean("matched")) return
        val tick = meta.optLong("sensor_ns")
        if (tick <= 0L) return
        val row = synchronized(this) { rows[tick] } ?: return
        row.keys().forEach { key -> meta.put(key, row.get(key)) }
        meta.put("matched", true).put("timeSource", if (realtime) "sensor_realtime" else "unknown")
    }
}

/** Plane padding varies between encoders. The input is the existing unrotated Camera2 NV21 copy. */
internal fun putMonitorPlane(target: ByteBuffer, rowStride: Int, pixelStride: Int, width: Int, height: Int,
                             input: ByteArray, start: Int, step: Int, scratch: ByteArray? = null) {
    val offset = target.position()
    require(width > 0 && height > 0 && rowStride >= (width - 1) * pixelStride + 1 && pixelStride > 0)
    require((height - 1) * rowStride + (width - 1) * pixelStride < target.remaining())
    if (step == 1 && pixelStride == 1 && rowStride == width) {
        target.put(input, start, width*height)
        target.position(offset)
        return
    }
    val span = (width-1)*pixelStride+1
    var src = start
    for (y in 0 until height) {
        val line = offset + y * rowStride
        if (step == 1 && pixelStride == 1) {
            target.position(line)
            target.put(input, src, width)
            src += width
        } else if (scratch != null && span <= scratch.size) {
            // The U and V buffers may overlap. Preserve every byte outside this plane.
            if (pixelStride > 1) {
                target.position(line)
                target.get(scratch, 0, span)
            }
            for (x in 0 until width) {
                scratch[x*pixelStride] = input[src]
                src += step
            }
            target.position(line)
            target.put(scratch, 0, span)
        } else {
            for (x in 0 until width) {
                target.put(line + x * pixelStride, input[src])
                src += step
            }
        }
    }
    target.position(offset)
}

private class PreviewCodec(val mime: String, private val width: Int, private val height: Int,
                           private val evidence: PreviewEvidence, recordingCodec: String?,
                           private val stats: PreviewStats) : AutoCloseable {
    private val codec: MediaCodec
    private var csd = ByteArray(0)
    private val bitrate = (width * height * 3).coerceIn(700_000, 3_000_000)
    private val scratch = ByteArray(width)
    private var number = 0L
    private var dropped = 0
    private val metadata = LinkedHashMap<Long, JSONObject>()
    private var lastKeyRequest = 0L

    init {
        val candidate = MediaCodecList(MediaCodecList.REGULAR_CODECS).codecInfos.first { info ->
            info.isEncoder && !info.isAlias && info.isHardwareAccelerated && runCatching {
                val caps = info.getCapabilitiesForType(mime)
                (recordingCodec != mime || caps.maxSupportedInstances > 1) &&
                    MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible in caps.colorFormats &&
                    caps.videoCapabilities?.areSizeAndRateSupported(width, height, 30.0) == true
            }.getOrDefault(false)
        }
        codec = MediaCodec.createByCodecName(candidate.name)
        try {
            val media = MediaFormat.createVideoFormat(mime, width, height)
            media.setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatYUV420Flexible)
            media.setInteger(MediaFormat.KEY_BIT_RATE, bitrate)
            media.setInteger(MediaFormat.KEY_FRAME_RATE, 30)
            media.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            media.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
            media.setInteger(MediaFormat.KEY_PRIORITY, 1) // the recording codec has priority
            codec.configure(media, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            codec.start()
        } catch (e: Exception) {
            codec.release()
            throw e
        }
    }

    fun offer(bytes: ByteArray, meta: JSONObject, link: Link) {
        val now = SystemClock.elapsedRealtime()
        if (link.sync && now - lastKeyRequest >= 300) {
            lastKeyRequest = now
            link.sync = false
            runCatching { codec.setParameters(Bundle().apply { putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0) }) }
        }
        drain(link)
        val index = codec.dequeueInputBuffer(0)
        if (index < 0) {
            stats.encoderSkipped.incrementAndGet()
            check(++dropped < 8)
            return
        }
        dropped = 0
        val image = checkNotNull(codec.getInputImage(index))
        image.planes.forEachIndexed { i, plane ->
            val factor = if (i == 0) 1 else 2
            val start = if (i == 0) 0 else width * height + (2 - i)
            putMonitorPlane(plane.buffer, plane.rowStride, plane.pixelStride, width/factor, height/factor,
                bytes, start, factor, scratch)
        }
        // This PTS is an internal correlation key. Only Camera2 supplies the exposure time.
        val us = SystemClock.elapsedRealtimeNanos() / 1000L
        check(metadata.size < 6)
        metadata[us] = meta
        codec.queueInputBuffer(index, 0, bytes.size, us, 0)
        drain(link)
    }

    fun drain(link: Link) {
        val info = MediaCodec.BufferInfo()
        while (true) {
            val index = codec.dequeueOutputBuffer(info, 0)
            if (index == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                val format = codec.outputFormat
                csd = listOf("csd-0", "csd-1", "csd-2").fold(ByteArray(0)) { out, name ->
                    val buffer = format.getByteBuffer(name)?.duplicate()
                    if (buffer != null) out + ByteArray(buffer.remaining()).also { buffer.get(it) } else out
                }
                continue
            }
            if (index < 0) break
            try {
                if (info.size <= 0 || info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) continue
                val meta = checkNotNull(metadata.remove(info.presentationTimeUs))
                val key = info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0
                val data = checkNotNull(codec.getOutputBuffer(index))
                data.limit(info.offset + info.size).position(info.offset)
                val bytes = ByteArray(info.size).also { data.get(it) }
                evidence.reconcile(meta)
                meta.put("previewEncodedNs", SystemClock.elapsedRealtimeNanos())
                meta.put("codec", mime.removePrefix("video/")).put("sequence", number++)
                    .put("key", key).put("previewBitrate", bitrate)
                link.offer(MonitorFrame(meta, if (key) csd + bytes else bytes, meta.getLong("previewReadNs") / 1000000, stats))
            } finally {
                codec.releaseOutputBuffer(index, false)
            }
        }
    }

    override fun close() {
        runCatching { codec.stop() }
        runCatching { codec.release() }
    }
}

/** A separate worker owns the optional encoder. It never holds an ImageReader or recorder buffer. */
internal class Monitor : AutoCloseable {
    private val worker = ScheduledThreadPoolExecutor(1) { task -> Thread(task, "monitor-codec") }
    private data class Input(val link: Link, val sample: PreviewSample, val protect: Boolean, val hot: Boolean)
    private val drops = AtomicLong()
    val skipped get() = drops.get()
    private val pending = LatestOnly<Input>(worker, { item ->
        skip(item.sample)
        item.sample.release()
    }, { item ->
        try { encode(item.link, item.sample, item.protect, item.hot) }
        catch (_: Exception) { skip(item.sample); lower() }
        finally { item.sample.release() }
    })
    private fun skip(sample: PreviewSample) {
        sample.stats.encoderSkipped.incrementAndGet()
        drops.incrementAndGet()
    }
    private var encoder: PreviewCodec? = null
    private var session = -1L
    private var fallback = ""
    private var last = 0L
    private var serial = 0L
    private var current: Link? = null

    private var polling: ScheduledFuture<*>? = null
    private fun schedule() {
        if (polling != null) return
        polling = worker.scheduleWithFixedDelay({
            val link = current
            val codec = encoder
            if (codec != null && link != null) {
                if (!link.binary || SystemClock.elapsedRealtime() - last > 500) release()
                else try { codec.drain(link) } catch (_: Exception) { lower() }
            }
        }, 8, 8, TimeUnit.MILLISECONDS)
    }

    private fun release() {
        polling?.cancel(false)
        polling = null
        encoder?.close()
        encoder = null
    }

    private fun lower() {
        fallback = "监看编码不可用，已切换为独立 JPEG"
        release()
    }

    fun reset() {
        pending.clear()
        if (!worker.isShutdown) worker.execute { release(); current = null }
    }

    fun offer(link: Link, sample: PreviewSample, protect: Boolean, hot: Boolean) {
        pending.offer(Input(link, sample.retain(), protect, hot))
    }

    private fun encode(link: Link, sample: PreviewSample, protect: Boolean, hot: Boolean) {
        val stats = sample.stats
        if (!link.binary) return skip(sample)
        if (session != stats.session || link !== current) {
            release()
            session = stats.session
            current = link
            fallback = ""
            serial = 0
            last = 0
        }
        val now = SystemClock.elapsedRealtime()
        val acquired = sample.readNs/1_000_000
        val waiting = now < link.congestedUntil
        val reduce = protect || hot
        if (now - acquired > 90 || now - last < (if (reduce) 120 else if (waiting) 55 else 0))
            return skip(sample)
        last = now
        val evidence = sample.evidence
        val w = sample.pixels.w
        val h = sample.pixels.h
        val bytes = sample.pixels.nv21
        val meta = evidence.header(sample.sensorNs, sample.view.rotation)
            .put("previewReadNs", sample.readNs).put("width", w).put("height", h).put("skipped", skipped)
        val wanted = meta.optString("requestedPreview")
        if (reduce || link.forceJpeg || wanted == "jpeg") release()
        else if (fallback.isEmpty()) {
            try {
                val primary = if (evidence.capture.isEmpty()) null else "video/" + meta.optString("recordingCodec")
                val codec = encoder ?: PreviewCodec(if (wanted == "hevc") "video/hevc" else "video/avc",
                    w, h, evidence, primary, stats).also { encoder = it; schedule() }
                if (waiting) meta.put("fallback", "监看网络繁忙，已限制发送帧率")
                codec.offer(bytes, meta, link)
                return
            } catch (_: Exception) { lower() }
        }
        val data = ByteArrayOutputStream()
        if (!YuvImage(bytes, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), 72, data))
            return skip(sample)
        evidence.reconcile(meta)
        meta.put("previewEncodedNs", SystemClock.elapsedRealtimeNanos())
        meta.put("codec", "jpeg").put("sequence", serial++).put("key", true)
            .put("fallback", when {
                hot -> "温度过高，正在限制监看"
                protect -> "正在优先保障录像"
                link.forceJpeg -> link.jpegReason
                waiting -> "监看网络繁忙，已限制发送帧率"
                else -> fallback
            })
        link.offer(MonitorFrame(meta, data.toByteArray(), acquired, stats))
    }

    override fun close() {
        pending.close()
        if (!worker.isShutdown) worker.execute { release(); current = null }
        worker.shutdown()
    }
}
