package cn.motionlab.capture

import android.content.Context
import android.graphics.*
import android.view.MotionEvent
import android.widget.ImageView

/** All input and feedback coordinates are relative to the displayed, rotated bitmap. */
internal class FocusImage(context: Context) : ImageView(context) {
    var onPoint: ((FocusFrame, Float, Float, Boolean) -> Unit)? = null
    var current: FocusFrame? = null
        private set
    private var focus: FocusState? = null
    private var touch: Pair<Float, Float>? = null
    private var downFrame: FocusFrame? = null
    private val density = resources.displayMetrics.density
    private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE }
    private val bounds = RectF()
    private var enabledForFocus = false
    private var awaitingDraw: PreviewStats? = null

    init {
        scaleType = ScaleType.FIT_CENTER
        setOnClickListener { choose(false) }
        setOnLongClickListener { choose(true) }
        controls(null, false)
    }

    fun showFrame(bitmap: Bitmap, view: FocusFrame, stats: PreviewStats? = null) {
        awaitingDraw?.screenSkipped?.incrementAndGet()
        awaitingDraw = stats
        if (view != current) {
            cancelLongPress()
            touch = null
            current = view
            updateInput()
        }
        setImageBitmap(bitmap)
    }

    fun clearFrame() {
        awaitingDraw?.screenSkipped?.incrementAndGet()
        awaitingDraw = null
        cancelLongPress()
        current = null
        touch = null
        updateInput()
        setImageDrawable(null)
    }

    fun controls(status: FocusState?, editable: Boolean) {
        focus = status
        enabledForFocus = editable
        updateInput()
        invalidate()
    }

    private fun updateInput() {
        val allowed = enabledForFocus && focus?.canTap == true && current?.session == focus?.session
        if (!allowed) cancelLongPress()
        isClickable = allowed
        isLongClickable = allowed
        contentDescription = if (allowed) "取景画面，轻点对焦，长按锁定" else "手机取景画面"
    }

    private fun picture(): RectF? {
        val picture = drawable ?: return null
        bounds.set(picture.bounds)
        imageMatrix.mapRect(bounds)
        return bounds.takeUnless { it.isEmpty }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (!isClickable) return false
        if (event.actionMasked == MotionEvent.ACTION_DOWN) {
            val area = picture() ?: return false
            if (!area.contains(event.x, event.y)) return false
            touch = (event.x - area.left) / area.width() to (event.y - area.top) / area.height()
            downFrame = current
        }
        if (event.actionMasked == MotionEvent.ACTION_CANCEL || event.pointerCount > 1) {
            touch = null
            cancelLongPress()
        }
        return super.onTouchEvent(event)
    }

    private fun choose(hold: Boolean): Boolean {
        val view = current ?: return false
        if (!isClickable || downFrame != view) return false
        val (x, y) = touch ?: return false
        touch = null
        onPoint?.invoke(view, x, y, hold)
        return true
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        awaitingDraw?.screen?.mark()
        awaitingDraw = null
        if (!enabledForFocus) return
        val state = focus ?: return
        val (u, v) = state.point(current ?: return) ?: return
        val rect = picture() ?: return
        val x = rect.left + u * rect.width()
        val y = rect.top + v * rect.height()
        val radius = minOf(25f * density, rect.width() / 9, rect.height() / 9)
        ring.strokeWidth = 3.5f * density
        ring.color = 0x88000000.toInt()
        canvas.drawCircle(x, y, radius, ring)
        ring.strokeWidth = 2f * density
        ring.color = when (state.state) {
            "failed" -> 0xffffa875.toInt()
            "focused", "locked" -> 0xff89edbe.toInt()
            else -> Color.WHITE
        }
        canvas.drawCircle(x, y, radius, ring)
        if (state.state == "locked") canvas.drawCircle(x, y, radius - 4 * density, ring)
    }
}
