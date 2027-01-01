package cn.motionlab.capture

import android.graphics.Rect
import android.hardware.camera2.CameraMetadata as CM
import android.hardware.camera2.params.MeteringRectangle
import android.util.Size
import kotlin.math.roundToInt

/** The exact clockwise transform used to draw this particular unmirrored preview. */
internal data class FocusFrame(val session: Long, val rotation: Int) {
    fun raw(x: Float, y: Float): Pair<Float, Float> = when (rotation) {
        90 -> y to 1f - x
        180 -> 1f - x to 1f - y
        270 -> 1f - y to x
        else -> x to y
    }
}

internal data class FocusState(
    val session: Long,
    val state: String,
    val message: String,
    val canTap: Boolean,
    val canAuto: Boolean,
    private val raw: Pair<Float, Float>? = null
) {
    fun point(frame: FocusFrame): Pair<Float, Float>? {
        val (x, y) = raw ?: return null
        if (frame.session != session) return null
        return frame.copy(rotation = (360 - frame.rotation) % 360).raw(x, y)
    }
}

/** A remembered point identifies a part of the active array, never a confirmed focus distance. */
internal data class FocusTarget(val lens: String, val physical: String?, val x: Float, val y: Float)
internal data class FocusArea(val raw: Pair<Float, Float>, val region: MeteringRectangle)

/** Both streams may be further center-cropped from the same Camera2 crop region. */
internal class FocusMap(
    private val bounds: Rect, crop: Rect?, preview: Size, video: Size
) {
    private val used = Rect(bounds).apply { if (crop != null) require(intersect(crop)) }
    private val view = centerCrop(preview)
    private val common = centerCrop(video).apply { require(intersect(view)) }

    private fun centerCrop(size: Size): Rect {
        val scale = minOf(used.width().toFloat() / size.width, used.height().toFloat() / size.height)
        val w = (size.width * scale).roundToInt()
        val h = (size.height * scale).roundToInt()
        require(w > 1 && h > 1)
        val l = used.left + (used.width() - w) / 2
        val t = used.top + (used.height() - h) / 2
        return Rect(l, t, l + w, t + h)
    }

    fun target(lens: String, physical: String?, raw: Pair<Float, Float>): FocusTarget {
        val (x, y) = raw
        require(x in 0f..1f && y in 0f..1f)
        return FocusTarget(lens, physical, (view.left + x * (view.width() - 1)) / bounds.width(),
            (view.top + y * (view.height() - 1)) / bounds.height())
    }

    fun area(point: FocusTarget): FocusArea? {
        val x = (point.x * bounds.width()).roundToInt()
        val y = (point.y * bounds.height()).roundToInt()
        if (!common.contains(x, y)) return null
        val side = maxOf(1, minOf(common.width(), common.height()) / 7)
        val left = (x - side / 2).coerceIn(common.left, common.right - side)
        val top = (y - side / 2).coerceIn(common.top, common.bottom - side)
        val raw = (x - view.left).toFloat() / (view.width() - 1) to
            (y - view.top).toFloat() / (view.height() - 1)
        return FocusArea(raw, MeteringRectangle(left, top, side, side, MeteringRectangle.METERING_WEIGHT_MAX))
    }
}

/** Ignore old results even if the previous trigger also reported a locked lens. */
internal class FocusRun {
    var generation = 0
        private set
    var state = "auto"
        private set
    var area: FocusArea? = null
        private set
    var source = "auto"
        private set
    private var hold = false
    private var first = Long.MAX_VALUE
    val confirmed get() = state == "locked" || state == "focused"
    val engaged get() = state == "seeking" || confirmed

    fun ready(requireFocus: Boolean, requireExposure: Boolean, exposureLocked: Boolean) =
        state != "seeking" && (!requireFocus || confirmed) && (!requireExposure || exposureLocked)

    fun begin(target: FocusArea?, lock: Boolean) {
        generation++
        area = target
        source = if (target == null) "desktop" else "phone"
        state = "seeking"
        first = Long.MAX_VALUE
        hold = lock
    }

    fun reset(failed: Boolean = false) {
        generation++
        state = if (failed) "failed" else "auto"
        area = null
        source = "auto"
    }

    fun observe(tag: Any?, frame: Long, trigger: Int?, af: Int?): Boolean {
        if (!engaged || tag != generation) return false
        if (trigger == CM.CONTROL_AF_TRIGGER_START) first = frame
        if (frame < first) return false
        val previous = state
        state = when {
            af == CM.CONTROL_AF_STATE_FOCUSED_LOCKED -> if (hold) "locked" else "focused"
            af == CM.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED || confirmed -> "failed"
            else -> "seeking"
        }
        return previous != state
    }
}
