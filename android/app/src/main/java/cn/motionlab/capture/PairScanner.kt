package cn.motionlab.capture

import com.google.zxing.*
import com.google.zxing.common.HybridBinarizer
import com.google.zxing.qrcode.QRCodeReader
import org.json.JSONObject
import kotlin.math.abs

/** Scan the sensor luminance directly. Only ask for zoom on a small, centred candidate. */
internal class PairScanner {
    private var candidates = 0
    private var restoreAt = 0L
    private var retryAfter = 0L

    fun read(y: ByteArray, width: Int, height: Int, now: Long, zoom: (Boolean) -> Unit): Endpoint? {
        val points = mutableListOf<ResultPoint>()
        val result = runCatching {
            val source = PlanarYUVLuminanceSource(y, width, height, 0, 0, width, height, false)
            val hints = mapOf(DecodeHintType.TRY_HARDER to true,
                DecodeHintType.NEED_RESULT_POINT_CALLBACK to ResultPointCallback { points.add(it) })
            val code = QRCodeReader().decode(BinaryBitmap(HybridBinarizer(source)), hints)
            Endpoint.parse(JSONObject(code.text))
        }.getOrNull()
        when {
            result != null || (restoreAt > 0 && now >= restoreAt) -> {
                if (restoreAt > 0) zoom(false)
                restoreAt = 0
                retryAfter = now + 2500
                candidates = 0
            }
            restoreAt == 0L && now >= retryAfter -> {
                val side = minOf(width, height)
                val centred = points.filter {
                    abs(it.x - width / 2f) < side * .21f && abs(it.y - height / 2f) < side * .21f
                }
                val small = centred.size in 2..6 && centred.any { a ->
                    centred.any { b -> ResultPoint.distance(a, b) in side * .07f..side * .32f }
                }
                candidates = if (small) candidates + 1 else 0
                if (candidates >= 2) {
                    restoreAt = now + 2200
                    zoom(true)
                }
            }
        }
        return result
    }
}
