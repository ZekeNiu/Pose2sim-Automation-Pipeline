package cn.motionlab.capture

import android.animation.ValueAnimator
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.*
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.os.Build
import android.text.TextUtils
import android.view.*
import android.widget.*
import org.json.JSONObject
import kotlin.math.min

internal data class PhoneStatus(
    val identity: String,
    val data: JSONObject,
    val connection: String,
    val transfer: String,
    val freeBytes: Long,
    val active: Boolean,
    val scanning: Boolean,
    val connected: Boolean,
    val identifying: Boolean,
    val dimmed: Boolean,
    val paused: Boolean = false,
    val hidden: Boolean = false,
    val opening: Boolean = false,
    val focus: FocusState? = null,
    val resumedPreview: Boolean = false,
    val previewFailed: Boolean = false,
    val joinNetwork: String? = null,
    val usbTest: Boolean = false
)

/** The preview and scrollable details share the space above a fixed primary action. */
internal class PhoneView(context: Context) : LinearLayout(context) {
    private val ink = Color.rgb(37, 37, 34)
    private val muted = Color.rgb(95, 95, 88)
    private val paper = Color.rgb(238, 238, 235)
    private val recording = Color.rgb(183, 56, 45)
    private val ochre = Color.rgb(138, 77, 24)
    private val live = Color.rgb(39, 107, 81)
    private val mid = Color.rgb(212, 212, 206)
    private fun dp(n: Int) = (n * resources.displayMetrics.density).toInt()
    private fun shape(fill: Int, radius: Int, edge: Int = fill) = GradientDrawable().apply {
        setColor(fill)
        cornerRadius = dp(radius).toFloat()
        if (edge != fill) setStroke(dp(1), edge)
    }
    private fun label(size: Int, color: Int = ink, weight: Int = 400) = TextView(context).apply {
        setTextColor(color)
        textSize = size.toFloat()
        typeface = Typeface.create(Typeface.DEFAULT, weight, false)
        includeFontPadding = false
        setLineSpacing(dp(2).toFloat(), 1f)
    }
    private fun button(label: String, dark: Boolean = false) = Button(context).apply {
        text = label
        textSize = 16f
        letterSpacing = 0f
        typeface = Typeface.create(Typeface.DEFAULT, 550, false)
        setTextColor(if (dark) Color.WHITE else ink)
        isAllCaps = false
        setPadding(dp(10), 0, dp(10), 0)
        stateListAnimator = null
        background = RippleDrawable(ColorStateList.valueOf(if (dark) 0x36FFFFFF else 0x18000000),
            shape(if (dark) ink else Color.WHITE, 11, if (dark) ink else mid), null)
    }

    internal val menu = button("•••").apply {
        contentDescription = "更多操作"
        background = RippleDrawable(ColorStateList.valueOf(0x18000000), null, shape(ink, 12))
    }
    internal val main = button("", true)
    internal val image = FocusImage(context)
    private fun overlayButton() = button("", true).apply {
        textSize = 14f
        background = RippleDrawable(ColorStateList.valueOf(0x33FFFFFF), shape(0xC421211F.toInt(), 11), null)
        visibility = GONE
    }
    internal val cameraAction = overlayButton()
    internal val autoFocus = overlayButton()
    internal var onCameraAction: ((String) -> Unit)? = null
    private val cover = label(16, Color.WHITE, 550).apply {
        gravity = Gravity.CENTER
        setPadding(dp(18), dp(16), dp(18), dp(16))
    }
    private val name = label(14, muted)
    private val preview = FrameLayout(context)
    private val previewText = label(14, Color.WHITE)
    private val framing = Framing(context)
    private val title = label(18, ink, 650)
    private val led = View(context)
    private val detail = label(14, muted)
    private val footer = label(14, muted)
    private val indicator = label(14, ink, 500)
    private val holder = LinearLayout(context)
    private val panel = LinearLayout(context)
    private val scroll = ScrollView(context)
    private var key = ""
    private var horizontal: Boolean? = null
    private var expanded = false

    init {
        orientation = VERTICAL
        setBackgroundColor(paper)
        val top = LinearLayout(context).apply { gravity = Gravity.CENTER_VERTICAL }
        top.addView(label(20, ink, 700).apply { setText(R.string.brand); letterSpacing = -0.035f })
        top.addView(name.apply {
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.START
            gravity = Gravity.END
        }, LayoutParams(0, -2, 1f).apply { marginStart = dp(12) })
        top.addView(menu, LayoutParams(dp(48), dp(48)))
        addView(top, LayoutParams(-1, dp(48)))
        addView(holder, LayoutParams(-1, 0, 1f))
        preview.apply {
            background = shape(Color.rgb(36, 36, 34), 16)
            clipToOutline = true
            addView(image, FrameLayout.LayoutParams(-1, -1))
            addView(framing, FrameLayout.LayoutParams(-1, -1))
            addView(cover, FrameLayout.LayoutParams(-1, -1))
            for ((control, side) in listOf(cameraAction to Gravity.END, autoFocus to Gravity.START)) {
                addView(control, FrameLayout.LayoutParams(-2, dp(48), Gravity.TOP or side).apply {
                    setMargins(dp(10), dp(10), dp(10), dp(10))
                })
            }
            cameraAction.setOnClickListener { (cameraAction.tag as? String)?.let { onCameraAction?.invoke(it) } }
            addView(previewText.apply {
                background = shape(0xAC161614.toInt(), 8)
                setPadding(dp(10), dp(6), dp(10), dp(6))
            }, FrameLayout.LayoutParams(-2, -2, Gravity.BOTTOM or Gravity.START).apply {
                setMargins(dp(12), dp(8), dp(12), dp(12))
            })
        }
        holder.addView(preview)
        val info = LinearLayout(context).apply { orientation = VERTICAL }
        val heading = LinearLayout(context).apply { gravity = Gravity.CENTER_VERTICAL }
        heading.addView(led, LayoutParams(dp(10), dp(10)).apply { marginEnd = dp(9) })
        heading.addView(title)
        info.addView(heading, LayoutParams(-1, -2))
        for (item in listOf(detail, indicator, footer)) {
            info.addView(item, LayoutParams(-1, -2).apply { topMargin = dp(4) })
        }
        scroll.addView(info)
        scroll.isVerticalScrollBarEnabled = true
        panel.apply {
            orientation = VERTICAL
            background = shape(Color.WHITE, 16)
            setPadding(dp(12), dp(10), dp(12), dp(10))
            addView(scroll, LayoutParams(-1, 0, 1f))
            addView(main, LayoutParams(-1, dp(48)).apply { topMargin = dp(8) })
        }
        holder.addView(panel)
        if (Build.VERSION.SDK_INT >= 30) {
            setOnApplyWindowInsetsListener { _, inset ->
                val safe = inset.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.displayCutout())
                outside(safe.left, safe.top, safe.right, safe.bottom)
                inset
            }
        }
        outside(0, 0, 0, 0)
    }

    private fun outside(left: Int, top: Int, right: Int, bottom: Int) {
        setPadding(left + dp(10), top, right + dp(10), bottom + dp(10))
    }

    override fun onMeasure(widthMeasureSpec: Int, heightMeasureSpec: Int) {
        val w = MeasureSpec.getSize(widthMeasureSpec) - paddingLeft - paddingRight
        val h = MeasureSpec.getSize(heightMeasureSpec) - paddingTop - paddingBottom - dp(48)
        val wide = w > h && w > dp(490)
        val large = resources.configuration.fontScale > 1.15f
        val reserve = if (wide) {
            (w * .245f).toInt().coerceIn(dp(if (large) 220 else 184), dp(258))
        } else {
            val target = if (expanded) 170 else 124
            min(dp(target + if (large) 42 else 0), (h * .48f).toInt().coerceAtLeast(dp(120)))
        }
        val current = panel.layoutParams as LayoutParams
        if (wide != horizontal || (if (wide) current.width else current.height) != reserve) {
            horizontal = wide
            holder.orientation = if (wide) HORIZONTAL else VERTICAL
            (preview.layoutParams as LayoutParams).apply {
                width = if (wide) 0 else LayoutParams.MATCH_PARENT
                height = if (wide) LayoutParams.MATCH_PARENT else 0
                weight = 1f
            }
            current.width = if (wide) reserve else LayoutParams.MATCH_PARENT
            current.height = if (wide) LayoutParams.MATCH_PARENT else reserve
            current.marginStart = if (wide) dp(10) else 0
            current.topMargin = if (wide) 0 else dp(10)
            panel.layoutParams = current
        }
        super.onMeasure(widthMeasureSpec, heightMeasureSpec)
    }

    private fun TextView.show(value: String) {
        if (text.toString() != value) text = value
        visibility = if (value.isBlank()) GONE else VISIBLE
    }

    fun display(ui: PhoneStatus) {
        val data = ui.data
        val state = data.optString("state", "idle")
        val running = state in filming
        val joining = ui.joinNetwork != null
        val lost = !ui.connected && !ui.scanning && ui.active && !joining
        val issue = data.optString("message")
        val config = data.optJSONObject("config")
        val spec = if (config != null && config.optInt("width") > 0)
            "${config.getInt("width")} × ${config.optInt("height")}   ·   ${config.optInt("fps")} 帧/秒" +
                (if (config.optBoolean("audio")) "   ·   录音" else "") else ""
        val lowSpace = ui.active && ui.freeBytes in 0 until 1_000_000_000L
        val changed = "$state / $lost / ${ui.active} / ${ui.scanning} / ${ui.identifying} / ${ui.paused} / $joining"
        name.show((if (ui.usbTest) "USB 测试  " else "设备  ") + ui.identity.substringAfterLast(" · "))
        val adjust = if (ui.dimmed) "恢复" else "调暗"
        menu.show(if (running) adjust else "•••")
        menu.contentDescription = if (running) "${adjust}亮度" else "更多操作"
        menu.textSize = if (running) 13f else 16f
        menu.setPadding(dp(4), 0, dp(4), 0)
        val noPreview = (state == "ready" || running) && config?.optInt("previewWidth", -1) == 0
        val inUse = running || state == "preparing" || state == "ready"
        val failedTake = state == "error" && ui.resumedPreview
        val showing = ui.active && !noPreview && (state != "error" || failedTake) && !ui.paused && !ui.hidden
        if (!showing) image.clearFrame()
        val editable = showing && !ui.opening && !ui.scanning && !joining && !running && state != "preparing"
        val focus = ui.focus?.takeIf { editable }
        image.controls(focus, editable)
        autoFocus.show(if (focus?.canAuto == true) "恢复自动" else "")
        val action = when {
            !ui.active || ui.scanning || joining || noPreview -> null
            inUse || ui.hidden -> if (ui.hidden) "show" to "显示画面" else "hide" to "隐藏画面"
            ui.paused -> "resume" to "恢复相机"
            else -> "pause" to "暂停相机"
        }
        cameraAction.tag = action?.first
        cameraAction.show(action?.second.orEmpty())
        cover.show(when {
            ui.previewFailed -> "取景失败，请检查相机后恢复"
            ui.paused -> "相机已暂停"
            ui.hidden -> if (running) "本机画面已隐藏" else "已隐藏取景画面"
            ui.opening -> "正在打开相机…"
            else -> ""
        })
        framing.visibility = if (ui.scanning) VISIBLE else GONE
        previewText.show(when {
            ui.identifying -> ui.identity
            ui.paused || ui.opening -> ""
            state == "error" && !failedTake -> "取景已停止"
            ui.scanning || joining -> ""
            !ui.active -> "相机已关闭"
            noPreview -> "当前规格无实时预览"
            running && !ui.connected -> "连接中断  ·  本机录像"
            state == "recording" -> {
                val first = data.optLong("firstNs")
                val last = data.optLong("lastNs")
                val seconds = if (first > 0 && last >= first) (last - first) / 1_000_000_000L else null
                val elapsed = seconds?.let { "%02d:%02d   ·   ".format(it / 60, it % 60) }.orEmpty()
                "${elapsed}已写入 ${data.optLong("frames")} 帧"
            }
            ui.hidden -> ""
            focus != null && focus.state != "auto" -> focus.message
            state == "idle" && ui.connected -> "尚未录像"
            state == "idle" -> "等待电脑连接"
            spec.isNotEmpty() && state != "saved" -> spec
            else -> "手机取景"
        })
        val titleText = when {
            ui.identifying -> ui.identity
            failedTake -> "上次采集异常"
            state == "error" -> "采集异常"
            joining -> "加入采集网络"
            ui.scanning -> "扫码连接电脑"
            !ui.active -> "尚未连接"
            running || state == "saved" -> labels.getValue(state)
            lost -> "等待连接"
            state == "idle" -> "已连接电脑"
            else -> labels[state] ?: "请核对手机"
        }
        if (key != changed) {
            led.background = shape(when {
                state == "error" || running -> recording
                lost -> ochre
                ui.connected -> live
                else -> muted
            }, 6)
            if (key.isNotEmpty() && isAttachedToWindow && ValueAnimator.areAnimatorsEnabled()) {
                title.animate().cancel()
                title.alpha = .55f
                title.animate().alpha(1f).setDuration(150).start()
            }
            scroll.scrollTo(0, 0)
            key = changed
        }
        title.show(titleText)
        detail.show(when {
            state == "error" -> issue.ifBlank { ui.connection }
            joining -> "在系统提示中确认加入「${ui.joinNetwork}」。"
            ui.scanning -> "对准电脑「添加手机」中的二维码"
            !ui.active -> if (ui.connection == "尚未连接") "连接电脑后即可扫码配对。" else ui.connection
            lost -> ui.connection
            ui.paused -> "可在本机或电脑上恢复相机"
            state == "ready" && focus?.state == "seeking" -> "正在对焦，请稍候。"
            state == "ready" && config?.optBoolean("lockFocus") == true && config.optBoolean("lockExposure") ->
                "对焦和曝光已锁定"
            state == "ready" -> "等待电脑开始录像"
            state == "saved" -> ui.transfer.ifBlank { "正在核对原片，保留手机副本" }
            state == "recording" -> spec
            state == "starting" -> "正在等待第一帧写入。"
            state == "stopping" -> "请保持应用在前台。"
            state == "preparing" -> "正在试录并核实录像参数。"
            focus?.canTap == true -> "轻点对焦，长按锁定"
            else -> "在电脑上分配机位并设置录像参数"
        })
        detail.setTextColor(if (lost || state == "error") ochre else muted)
        indicator.show(when {
            state != "error" && issue.isNotBlank() -> issue
            state == "error" && ui.connected -> "请在电脑上调整后重新准备。"
            state == "recording" && lost -> "可在手机上结束录像，重连后回传原片。"
            state == "recording" && ui.hidden -> "仍在本机录像，电脑预览不受影响。"
            running -> ""
            ui.paused && ui.transfer.isNotBlank() -> ui.transfer
            ui.active && !ui.scanning && !lost && !joining && state != "saved" && ui.transfer.isNotBlank() -> ui.transfer
            else -> ""
        })
        indicator.setTextColor(if (issue.isNotBlank()) ochre else muted)
        footer.show(if (lowSpace) "可用空间仅 %.2f GB，请检查容量".format(ui.freeBytes / 1e9) else "")
        footer.setTextColor(ochre)
        val needsSpace = lowSpace || lost || joining || state == "error" || indicator.visibility == VISIBLE || detail.text.length > 26
        if (needsSpace != expanded) {
            expanded = needsSpace
            requestLayout()
        }
        main.text = when {
            state == "stopping" -> "正在保存原片…"
            running -> "结束本机录像"
            joining -> "加入并配对"
            ui.scanning -> "取消扫码"
            !ui.active -> "连接电脑"
            lost && inUse -> "取消准备并断开"
            lost -> "重新扫码"
            state == "ready" || state == "preparing" -> if (ui.dimmed) "恢复亮度" else "调暗屏幕"
            else -> "手机原片"
        }
        main.isEnabled = state != "stopping"
        main.alpha = if (main.isEnabled) 1f else .6f
    }

    private class Framing(context: Context) : View(context) {
        private val brush = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE
            strokeWidth = 3f * resources.displayMetrics.density
            style = Paint.Style.STROKE
            strokeCap = Paint.Cap.ROUND
        }
        override fun onDraw(canvas: Canvas) {
            val side = min(width, height) * .72f
            val d = side / 2
            canvas.translate(width / 2f, height / 2f)
            repeat(4) {
                canvas.drawLine(-d, -d, -.72f * d, -d, brush)
                canvas.drawLine(-d, -d, -d, -.72f * d, brush)
                canvas.rotate(90f)
            }
        }
    }
}
