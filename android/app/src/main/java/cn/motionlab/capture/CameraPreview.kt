package cn.motionlab.capture

import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.media.ImageReader
import android.os.Handler
import android.os.SystemClock
import android.util.Size
import java.nio.ByteBuffer
import java.util.concurrent.Executors
import org.json.JSONObject

/** The bitmap is an independent snapshot. The NV21 bytes are borrowed only during onPreview. */
internal class CameraPreview(
    val size: Size,
    private val handler: Handler,
    private val transform: () -> FocusFrame,
    private val wanted: () -> Boolean,
    private val bitmapWanted: () -> Boolean,
    private val evidence: PreviewEvidence,
    private val onPreview: (Bitmap?, ByteArray, Int, Int, FocusFrame, JSONObject) -> Unit
) : AutoCloseable {
    private val pixels = PreviewPixels(size.width, size.height)
    private val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 4)
    val surface = reader.surface
    private val worker = Executors.newSingleThreadExecutor()
    private var nextNs = 0L
    @Volatile private var converting = false
    @Volatile private var retired = false

    init {
        reader.setOnImageAvailableListener({ source ->
            if (retired) return@setOnImageAvailableListener
            try {
                // Drain even when hidden or busy. No Image is retained across threads.
                val frame = source.acquireLatestImage() ?: return@setOnImageAvailableListener
                val sensor = frame.timestamp
                frame.use {
                    val now = SystemClock.elapsedRealtimeNanos()
                    if (converting || now < nextNs || !wanted()) return@setOnImageAvailableListener
                    // Keep the 30 Hz cadence with a little tolerance for arrival jitter.
                    nextNs = maxOf(nextNs + 33_333_333L, now + 28_000_000L)
                    frame.planes.forEachIndexed { index, plane ->
                        pixels.copyPlane(index, plane.buffer, plane.rowStride, plane.pixelStride)
                    }
                }
                converting = true
                val read = SystemClock.elapsedRealtimeNanos()
                worker.execute { publish(sensor, read) }
            } catch (_: Exception) {
                // A failed copy or closing reader must not stop the camera.
            }
        }, handler)
    }

    private fun publish(sensor: Long, read: Long) {
        try {
            if (retired) return
            val frame = transform()
            val bitmap = if (bitmapWanted()) pixels.snapshot(frame.rotation) else null
            if (retired) bitmap?.recycle()
            else onPreview(bitmap, pixels.nv21, size.width, size.height, frame,
                evidence.header(sensor, frame.rotation).put("previewReadNs", read))
        } catch (_: Exception) {
            // A retired preview consumer must never terminate a recording.
        } finally {
            converting = false
        }
    }

    override fun close() {
        retired = true
        worker.shutdown()
        reader.setOnImageAvailableListener(null, null)
        if (!handler.post { reader.close() }) reader.close()
    }
}

/** One reusable NV21 and ARGB buffer per preview stream. */
internal class PreviewPixels(private val w: Int, private val h: Int) {
    init { require(w > 0 && h > 0 && w % 2 == 0 && h % 2 == 0) }
    val nv21 = ByteArray(w * h * 3 / 2)
    private val colors = IntArray(w * h)
    private var row = ByteArray(w)

    fun copyPlane(index: Int, data: ByteBuffer, rowStride: Int, pixelStride: Int) {
        require(index in 0..2 && pixelStride > 0)
        val step = if (index == 0) 1 else 2
        val columns = w / step
        val span = (columns - 1) * pixelStride + 1
        val start = data.position()
        // The last row may end immediately after its last pixel.
        require(rowStride >= span && data.remaining() >= (h / step - 1) * rowStride + span)
        if (span > row.size) row = ByteArray(span)
        var dst = if (index == 0) 0 else w * h + (2 - index) // V before U
        for (y in 0 until h / step) {
            data.position(start + rowStride * y)
            if (step == 1 && pixelStride == 1) {
                data.get(nv21, dst, w)
                dst += w
            } else {
                data.get(row, 0, span)
                for (x in 0 until columns) {
                    nv21[dst] = row[x * pixelStride]
                    dst += step
                }
            }
        }
        data.position(start)
    }

    fun snapshot(rotation: Int): Bitmap {
        val start: Int
        val across: Int
        val down: Int
        when (rotation) {
            0 -> { start = 0; across = 1; down = w }
            90 -> { start = h - 1; across = h; down = -1 }
            180 -> { start = w * h - 1; across = -1; down = -w }
            270 -> { start = (w - 1) * h; across = -h; down = 1 }
            else -> error("Invalid camera rotation")
        }
        // Limited-range BT.601 for display only. Each adjacent pair shares chroma.
        var src = 0
        for (y in 0 until h) {
            var uv = w * h + (y / 2) * w
            var dst = start + y * down
            repeat(w / 2) {
                val v = (nv21[uv++].toInt() and 255) - 128
                val u = (nv21[uv++].toInt() and 255) - 128
                val r = 409 * v
                val g = -100 * u - 208 * v
                val b = 516 * u
                repeat(2) {
                    val light = 298 * ((nv21[src++].toInt() and 255) - 16).coerceAtLeast(0) + 128
                    colors[dst] = (255 shl 24) or (channel(light + r) shl 16) or
                        (channel(light + g) shl 8) or channel(light + b)
                    dst += across
                }
            }
        }
        val sideways = rotation == 90 || rotation == 270
        return Bitmap.createBitmap(colors, if (sideways) h else w, if (sideways) w else h, Bitmap.Config.ARGB_8888)
    }

    private fun channel(value: Int) = (value shr 8).coerceIn(0, 255)
}
