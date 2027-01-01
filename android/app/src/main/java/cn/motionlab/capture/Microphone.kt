package cn.motionlab.capture

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.media.MediaRecorder
import android.os.Handler
import android.os.SystemClock
import androidx.media3.common.Format
import java.nio.ByteBuffer
import java.util.ArrayDeque

/** Optional mono AAC. No blocking microphone read or file operation on the UI thread. */
@androidx.annotation.OptIn(androidx.media3.common.util.UnstableApi::class)
internal class Microphone(
    private val handler: Handler,
    private val sample: (ByteBuffer, Long) -> Unit,
    private val failed: () -> Unit
) : MediaCodec.Callback(), AutoCloseable {
    companion object {
        private const val RATE = 48000
        // AAC-LC AudioSpecificConfig, 48 kHz, one channel.
        val format: Format = Format.Builder().setSampleMimeType(MediaFormat.MIMETYPE_AUDIO_AAC)
            .setSampleRate(RATE).setChannelCount(1)
            .setInitializationData(listOf(byteArrayOf(0x11, 0x88.toByte()))).build()
    }
    private val inputs = ArrayDeque<Int>()
    private var mic: AudioRecord? = null
    private var encoder: MediaCodec? = null
    private var originUs = 0L
    private var pcmFrames = 0L
    private val pump = Runnable { feed() }

    @SuppressLint("MissingPermission") // Record permission is checked by the owner before opening.
    fun open() {
        val media = MediaFormat.createAudioFormat(MediaFormat.MIMETYPE_AUDIO_AAC, RATE, 1)
        media.setInteger(MediaFormat.KEY_AAC_PROFILE, MediaCodecInfo.CodecProfileLevel.AACObjectLC)
        media.setInteger(MediaFormat.KEY_BIT_RATE, 96_000)
        val aac = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_AUDIO_AAC)
        encoder = aac
        aac.setCallback(this, handler)
        aac.configure(media, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        val mono = AudioFormat.CHANNEL_IN_MONO
        val pcm = AudioFormat.ENCODING_PCM_16BIT
        val min = AudioRecord.getMinBufferSize(RATE, mono, pcm)
        check(min > 0)
        val input = AudioRecord(MediaRecorder.AudioSource.MIC, RATE, mono, pcm, maxOf(min * 2, RATE))
        mic = input
        check(input.state == AudioRecord.STATE_INITIALIZED)
        input.startRecording()
        check(input.recordingState == AudioRecord.RECORDSTATE_RECORDING)
        aac.start()
    }

    override fun onInputBufferAvailable(codec: MediaCodec, index: Int) {
        if (codec !== encoder) return
        inputs.addLast(index)
        if (inputs.size == 1) feed()
    }

    private fun feed() {
        val input = mic ?: return
        val codec = encoder ?: return
        val index = inputs.peekFirst() ?: return
        try {
            val bytes = checkNotNull(codec.getInputBuffer(index)).apply { clear() }
            val n = input.read(bytes, minOf(bytes.capacity(), 2048), AudioRecord.READ_NON_BLOCKING)
            check(n >= 0)
            if (n > 0) {
                if (pcmFrames == 0L) {
                    originUs = SystemClock.elapsedRealtimeNanos() / 1000 - n * 500_000L / RATE
                }
                codec.queueInputBuffer(index, 0, n, originUs + pcmFrames * 1_000_000L / RATE, 0)
                pcmFrames += n / 2
                inputs.removeFirst()
            }
            if (inputs.isNotEmpty()) handler.postDelayed(pump, if (n == 0) 8L else 1L)
        } catch (_: Exception) {
            failed()
        }
    }

    override fun onOutputBufferAvailable(codec: MediaCodec, index: Int, info: MediaCodec.BufferInfo) {
        if (codec !== encoder) return
        try {
            try {
                if (info.size > 0 && (info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG) == 0) {
                    val data = checkNotNull(codec.getOutputBuffer(index))
                    data.limit(info.offset + info.size).position(info.offset)
                    sample(data.slice(), info.presentationTimeUs)
                }
            } finally {
                codec.releaseOutputBuffer(index, false)
            }
        } catch (_: Exception) {
            failed()
        }
    }

    override fun onOutputFormatChanged(codec: MediaCodec, format: MediaFormat) = Unit
    override fun onError(codec: MediaCodec, error: MediaCodec.CodecException) {
        if (encoder === codec) failed()
    }

    override fun close() {
        handler.removeCallbacks(pump)
        inputs.clear()
        val input = mic
        mic = null
        runCatching { input?.stop() }
        runCatching { input?.release() }
        val codec = encoder
        encoder = null
        runCatching { codec?.stop() }
        runCatching { codec?.release() }
    }
}
