package cn.motionlab.capture

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import android.media.ImageReader
import android.os.Handler
import android.os.SystemClock
import android.util.Size
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors

/** Consume every buffer immediately. Copy at most five previews per second. */
internal class CameraPreview(
    val size: Size,
    private val handler: Handler,
    private val rotation: () -> Int,
    private val onPreview: (ByteArray) -> Unit
) : AutoCloseable {
    private val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, 4)
    val surface = reader.surface
    private var last = 0L
    private val jpegWorker = Executors.newSingleThreadExecutor()
    @Volatile private var converting = false
    @Volatile private var retired = false

    init {
        reader.setOnImageAvailableListener({ source ->
            if (!retired) runCatching {
                val now = SystemClock.elapsedRealtime()
                val nv21 = source.acquireLatestImage()?.use { frame ->
                    if (converting || now - last < 200) return@use null
                    last = now
                    copy(frame)
                }
                // Do not let JPEG compression or a slow consumer block the camera's
                // YUV drain. Only one preview is in flight, including display time.
                if (nv21 != null && !retired) {
                    converting = true
                    jpegWorker.execute {
                        try {
                            val bytes = ByteArrayOutputStream()
                            val yuv = YuvImage(nv21, ImageFormat.NV21, size.width, size.height, null)
                            if (yuv.compressToJpeg(Rect(0, 0, size.width, size.height), 75, bytes)) {
                                val data = orient(bytes.toByteArray(), rotation())
                                if (!retired) onPreview(data)
                            }
                        } catch (_: Exception) {
                            // A retired preview consumer must never terminate a recording.
                        } finally {
                            converting = false
                        }
                    }
                }
            }
        }, handler)
    }

    private fun copy(frame: Image): ByteArray {
        val w = size.width
        val h = size.height
        val out = ByteArray(w * h * 3 / 2)
        for ((index, plane) in frame.planes.withIndex()) {
            val width = if (index == 0) w else w / 2
            val height = if (index == 0) h else h / 2
            val stride = if (index == 0) 1 else 2
            val data = plane.buffer
            val start = data.position()
            var dst = when (index) {
                0 -> 0
                1 -> w * h + 1
                else -> w * h
            }
            for (y in 0 until height) {
                val row = start + plane.rowStride * y
                if (stride == 1 && plane.pixelStride == 1) {
                    data.position(row)
                    data.get(out, dst, width)
                    dst += width
                } else {
                    for (x in 0 until width) {
                        out[dst] = data.get(row + x * plane.pixelStride)
                        dst += stride
                    }
                }
            }
        }
        return out
    }

    private fun orient(data: ByteArray, degrees: Int): ByteArray {
        if (degrees == 0) return data
        val frame = BitmapFactory.decodeByteArray(data, 0, data.size) ?: return data
        val rotated = Bitmap.createBitmap(frame, 0, 0, frame.width, frame.height,
            Matrix().apply { setRotate(degrees.toFloat()) }, false)
        return try {
            val output = ByteArrayOutputStream()
            rotated.compress(Bitmap.CompressFormat.JPEG, 80, output)
            output.toByteArray()
        } finally {
            rotated.recycle()
            frame.recycle()
        }
    }

    override fun close() {
        retired = true
        jpegWorker.shutdown()
        reader.setOnImageAvailableListener(null, null)
        handler.post { reader.close() }
    }
}
