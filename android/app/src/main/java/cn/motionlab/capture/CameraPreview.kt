package cn.motionlab.capture

import android.graphics.Bitmap
import android.graphics.ImageFormat
import android.media.ImageReader
import android.os.Handler
import android.os.SystemClock
import android.util.Size
import java.nio.ByteBuffer
import java.util.concurrent.Executors

/** A frame owns one buffer until both the encoder and the local display have let go. */
internal class PreviewSample(
    val pixels: PreviewPixels, val view: FocusFrame, val sensorNs: Long, val readNs: Long,
    val evidence: PreviewEvidence, val stats: PreviewStats, private val pool: java.util.Queue<PreviewPixels>
) {
    private val clients = java.util.concurrent.atomic.AtomicInteger(1)
    fun retain(): PreviewSample { clients.incrementAndGet(); return this }
    fun release() { if (clients.decrementAndGet() == 0) pool.offer(pixels) }
}

internal class CameraPreview(
    val size: Size, fps: Int,
    private val handler: Handler,
    private val transform: () -> FocusFrame,
    private val wanted: () -> Boolean,
    private val bitmapWanted: () -> Boolean,
    private val evidence: PreviewEvidence,
    private val stats: PreviewStats,
    private val onPreview: (PreviewSample, Boolean) -> Unit,
    private val onBitmap: (Bitmap, FocusFrame, PreviewStats) -> Unit,
    private val protect: () -> Boolean
) : AutoCloseable {
    private val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 4)
    val surface = reader.surface
    private val worker = Executors.newSingleThreadExecutor { r -> Thread(r, "motionlab-viewfinder") }
    private val cadence = PreviewCadence(fps)
    // Capture, encoder and display can have 1 + 2 + 2 distinct images at once.
    private val pool = java.util.concurrent.ArrayBlockingQueue<PreviewPixels>(5)
    private var allocated = 0
    private val colors by lazy { IntArray(size.width * size.height) }
    @Volatile private var retired = false

    private val display = LatestOnly<PreviewSample>(worker, {
        stats.screenSkipped.incrementAndGet()
        it.release()
    }) { sample ->
        try {
            if (!retired && bitmapWanted()) {
                val image = sample.pixels.snapshot(sample.view.rotation, colors)
                if (!retired) onBitmap(image, sample.view, stats) else image.recycle()
            } else stats.screenSkipped.incrementAndGet()
        } catch (_: Exception) {
            stats.screenSkipped.incrementAndGet()
        } finally {
            sample.release()
        }
    }

    init {
        reader.setOnImageAvailableListener({ source ->
            if (retired) return@setOnImageAvailableListener
            var owned: PreviewPixels? = null
            try {
                // Always drain. Release the camera output before any user of a copied frame can run.
                val sample = (source.acquireLatestImage() ?: return@setOnImageAvailableListener).use { image ->
                    val now = SystemClock.elapsedRealtimeNanos()
                    stats.images.mark(now)
                    if (!wanted()) return@setOnImageAvailableListener
                    val sensor = image.timestamp
                    if (!cadence.accept(sensor, now)) {
                        stats.cadenceSkipped.incrementAndGet()
                        return@setOnImageAvailableListener
                    }
                    val pixels = pool.poll() ?: if (allocated < 5) {
                        allocated++
                        PreviewPixels(size.width, size.height)
                    } else {
                        stats.captureSkipped.incrementAndGet()
                        return@setOnImageAvailableListener
                    }
                    owned = pixels
                    image.planes.forEachIndexed { index, plane ->
                        pixels.copyPlane(index, plane.buffer, plane.rowStride, plane.pixelStride)
                    }
                    PreviewSample(pixels, transform(), sensor, now, evidence, stats, pool)
                }
                owned = null
                try {
                    if (!retired) {
                        stats.accepted.incrementAndGet()
                        if (bitmapWanted()) display.offer(sample.retain())
                        onPreview(sample, protect())
                    }
                } finally { sample.release() }
            } catch (_: Exception) {
                stats.captureSkipped.incrementAndGet()
            } finally { owned?.let(pool::offer) }
        }, handler)
    }

    override fun close() {
        retired = true
        display.close()
        worker.shutdown()
        reader.setOnImageAvailableListener(null, null)
        if (!handler.post { reader.close() }) reader.close()
    }
}

/** Pooled unrotated pixels, with one reusable colour buffer per display worker. */
internal class PreviewPixels(val w: Int, val h: Int) {
    init { require(w > 0 && h > 0 && w % 2 == 0 && h % 2 == 0) }
    val nv21 = ByteArray(w * h * 3 / 2)
    private var row = ByteArray(w)

    fun copyPlane(index: Int, data: ByteBuffer, rowStride: Int, pixelStride: Int) {
        require(index in 0..2 && pixelStride > 0)
        val step = if (index == 0) 1 else 2
        val columns = w / step
        val span = (columns - 1) * pixelStride + 1
        val start = data.position()
        if (index == 0 && pixelStride == 1 && rowStride == w) {
            require(data.remaining() >= w * h)
            data.get(nv21, 0, w * h)
            data.position(start)
            return
        }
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

    fun snapshot(rotation: Int, colors: IntArray = IntArray(w*h)): Bitmap {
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
