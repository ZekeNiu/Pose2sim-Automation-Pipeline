package cn.motionlab.capture

import android.media.MediaFormat
import android.os.Build
import android.os.SystemClock
import androidx.media3.common.C
import androidx.media3.common.Format
import androidx.media3.container.Mp4OrientationData
import androidx.media3.muxer.BufferInfo
import androidx.media3.muxer.Mp4Muxer
import androidx.media3.muxer.SeekableMuxerOutput
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.nio.ByteBuffer

/** A failed close leaves the partial recording and sidecars intact for export. */
@androidx.annotation.OptIn(androidx.media3.common.util.UnstableApi::class)
internal class Clip(
    val dir: File,
    val settings: JSONObject,
    val rotation: Int,
    private val times: SampleTimes,
    private val audio: Boolean,
    private val targetNs: Long,
    private val submittedNs: Long
) {
    private val videoPart = File(dir, "video.part.mp4")
    private val framesPart = File(dir, "frames.part.jsonl")
    private val metaPart = File(dir, "meta.part.json")
    val videoFile = File(dir, "video.mp4")
    val metaFile = File(dir, "meta.json")
    private val output = FileOutputStream(videoPart)
    private val frames = FileOutputStream(framesPart)
    private val journal = frames.bufferedWriter()
    // Write samples immediately. Media3 checkpoints the seek index while it fits
    // in the reserved header. Do not approximate the final duration of each GOP.
    private val muxer = Mp4Muxer.Builder(SeekableMuxerOutput.of(output))
        .setSampleBatchingEnabled(false).setAttemptStreamableOutputEnabled(true).build()
    private var videoTrack = -1
    private var audioTrack = -1
    private var audioOriginUs = 0L
    private var lastAudioUs = -1L
    private var lastSync = 0L
    private var closed = false
    var audioSamples = 0L
        private set
    var confirmed = false
        private set
    var stoppedNs = 0L
    var stopTargetNs = 0L
    var startRxNs = 0L
    var stopRxNs = 0L
    private var firstWriteNs = 0L
    private var lastWriteNs = 0L
    var damaged = false

    private fun persist(file: File, obj: JSONObject) {
        FileOutputStream(file).use {
            it.write(obj.toString().toByteArray())
            it.fd.sync()
        }
    }

    fun open(config: JSONObject, encoded: MediaFormat) {
        val csd = listOf("csd-0", "csd-1").mapNotNull { key ->
            encoded.getByteBuffer(key)?.duplicate()?.let { b ->
                ByteArray(b.remaining()).also { b.get(it) }
            }
        }
        check(csd.isNotEmpty())
        val format = Format.Builder().setSampleMimeType(encoded.getString(MediaFormat.KEY_MIME)
            ?: MediaFormat.MIMETYPE_VIDEO_AVC)
            .setWidth(encoded.getInteger(MediaFormat.KEY_WIDTH))
            .setHeight(encoded.getInteger(MediaFormat.KEY_HEIGHT))
            .setFrameRate(config.getInt("fps").toFloat()).setInitializationData(csd).build()
        muxer.addMetadataEntry(Mp4OrientationData(rotation))
        videoTrack = muxer.addTrack(format)
        if (audio) audioTrack = muxer.addTrack(Microphone.format)
        persist(metaPart, metadata(config, "录像尚未安全封装"))
    }

    private fun metadata(config: JSONObject, reason: String) = JSONObject()
        .put("v", 1).put("capture", settings.getString("capture"))
        .put("device", settings.getString("device")).put("model", Build.MODEL)
        .put("manufacturer", Build.MANUFACTURER).put("os", Build.VERSION.RELEASE)
        .put("requested", settings).put("config", config)
        .put("frames", times.count).put("audioSamples", audioSamples)
        .put("firstNs", times.firstNs).put("lastNs", times.lastNs)
        .put("timeSource", times.source).put("clock", "elapsedRealtimeNanos")
        .put("startRxNs", startRxNs).put("stopRxNs", stopRxNs)
        .put("firstWriteNs", firstWriteNs).put("lastWriteNs", lastWriteNs)
        .put("targetNs", targetNs).put("submittedNs", submittedNs).put("stopTargetNs", stopTargetNs)
        .put("stoppedNs", stoppedNs).put("reason", reason)

    fun sensor(row: JSONObject) {
        journal.appendLine(row.toString())
    }

    fun writeVideo(data: ByteBuffer, encoderUs: Long, key: Boolean) {
        damaged = true
        val pts = times.sample(encoderUs)
        if (times.count == 1L) {
            audioOriginUs = (times.firstNs.takeIf { it > 0 } ?: SystemClock.elapsedRealtimeNanos()) / 1000
        }
        val muxUs = videoMuxTimeUs(pts)
        muxer.writeSampleData(videoTrack, data, BufferInfo(muxUs, data.remaining(),
            if (key) C.BUFFER_FLAG_KEY_FRAME else 0))
        lastWriteNs = SystemClock.elapsedRealtimeNanos()
        if (firstWriteNs == 0L) firstWriteNs = lastWriteNs
        val row = JSONObject().put("kind", "sample").put("pts_us", pts)
            .put("mux_us", muxUs).put("encoder_us", encoderUs).put("key", key)
        journal.appendLine(row.toString())
        val now = SystemClock.elapsedRealtime()
        if (!confirmed || now - lastSync >= 2_000L) {
            journal.flush()
            output.fd.sync()
            frames.fd.sync()
            check(output.channel.size() > 0)
            lastSync = now
            confirmed = true
        }
        damaged = false
    }

    fun writeAudio(data: ByteBuffer, encoderUs: Long) {
        val pts = encoderUs - audioOriginUs
        if (audioTrack < 0 || times.count == 0L || pts <= lastAudioUs) return
        damaged = true
        muxer.writeSampleData(audioTrack, data, BufferInfo(pts, data.remaining(), 0))
        lastAudioUs = pts
        audioSamples++
        damaged = false
    }

    fun finish(config: JSONObject, reason: String) {
        check(!closed)
        closed = true
        try {
            muxer.close()
        } finally {
            try {
                output.close()
            } finally {
                journal.use {
                    it.flush()
                    frames.fd.sync()
                }
            }
        }
        if (damaged || times.count == 0L || videoPart.length() == 0L) {
            throw IOException("录像未完整写入")
        }
        val tmp = File(dir, ".meta.tmp")
        persist(tmp, metadata(config, reason))
        // A transfer is eligible only once the last rename has completed.
        check(videoPart.renameTo(videoFile) &&
            framesPart.renameTo(File(dir, "frames.jsonl")) && tmp.renameTo(metaFile))
        metaPart.delete() // Superseded by the finalized metadata above.
    }
}
