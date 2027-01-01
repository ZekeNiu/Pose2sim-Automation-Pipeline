package cn.motionlab.capture

import android.graphics.*
import android.view.View
import android.view.WindowInsets
import org.junit.Test
import org.junit.Assert.*
import org.robolectric.RuntimeEnvironment
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import org.junit.runner.RunWith
import java.io.File

/** Render the production controls on the Android native graphics stack. No hardware is accessed. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "zh-rCN-w412dp-h892dp-xhdpi")
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class ScreenTest {
    @Test fun stopIsReachableWithInsetsAndEnlargedText() {
        RuntimeEnvironment.setFontScale(1.4f)
        val view = PhoneView(RuntimeEnvironment.getApplication())
        val data = message("status").put("state", "recording").put("frames", 743)
            .put("config", org.json.JSONObject().put("previewWidth", 0))
        view.image.setImageBitmap(fixture(true))
        view.display(PhoneStatus("REDMI Note 12 Turbo · A032", data, "连接中断，正在重连，本机继续录像",
            "", 42_000_000_000L, true, false, false, false, false))
        assertNull("No stale image while filming without preview", view.image.drawable)
        val safe = Insets.of(74, 52, 12, 52)
        view.dispatchApplyWindowInsets(WindowInsets.Builder().setInsets(WindowInsets.Type.systemBars(), safe).build())
        view.measure(View.MeasureSpec.makeMeasureSpec(1280, View.MeasureSpec.EXACTLY),
            View.MeasureSpec.makeMeasureSpec(640, View.MeasureSpec.EXACTLY))
        view.layout(0, 0, 1280, 640)
        val bounds = Rect()
        view.main.getDrawingRect(bounds)
        view.offsetDescendantRectToMyCoords(view.main, bounds)
        assertTrue(view.paddingLeft >= safe.left && view.paddingTop >= safe.top)
        assertTrue(bounds.bottom <= view.height - safe.bottom && bounds.right <= view.width - safe.right)
        assertEquals("结束本机录像", view.main.text.toString())
        assertEquals(1, view.main.lineCount)
        assertTrue(view.main.isEnabled && view.main.height >= 96)
    }

    private fun fixture(wide: Boolean): Bitmap {
        val image = Bitmap.createBitmap(if (wide) 640 else 360, if (wide) 360 else 640, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(image)
        canvas.drawColor(Color.rgb(216, 214, 204))
        val brush = Paint(Paint.ANTI_ALIAS_FLAG)
        val x = image.width * .5f
        val y = image.height * .7f
        brush.color = Color.rgb(191, 182, 162)
        canvas.drawRect(0f, y, image.width.toFloat(), image.height.toFloat(), brush)
        brush.color = Color.rgb(41, 47, 70)
        brush.strokeCap = Paint.Cap.ROUND
        brush.strokeWidth = 14f
        canvas.drawCircle(x, y-138f, 20f, brush)
        canvas.drawLine(x, y-106f, x, y-39f, brush)
        for (k in listOf(-1, 1)) {
            canvas.drawLine(x, y-98f, x+45f*k, y-61f, brush)
            canvas.drawLine(x, y-39f, x+35f*k, y+21f, brush)
        }
        return image
    }
    @Test fun responsiveStates() {
        val context = RuntimeEnvironment.getApplication()
        val view = PhoneView(context)
        val folder = File("build/phone-ui").apply { mkdirs() }
        val sizes = listOf(412 to 892, 892 to 412, 320 to 568, 640 to 320)
        for ((w, h) in sizes) {
            val picture = fixture(w > h)
            val modes = listOf("scan", "idle", "paused", "locked", "ready", "recording", "hidden", "lost", "saved",
                "error", "recovered", "unavailable", "joining", "lowSpace", "lostReady", "idleHidden", "dimmed")
            for (mode in modes) {
                view.image.showFrame(picture, FocusFrame(7, 0))
                val scan = mode == "scan"
                val lost = mode == "lost" || mode == "lostReady"
                val state = when (mode) {
                    "scan", "locked", "paused", "joining", "lowSpace", "idleHidden" -> "idle"
                    "hidden", "lost", "dimmed" -> "recording"
                    "recovered" -> "error"
                    "lostReady" -> "ready"
                    "unavailable" -> "saved"
                    else -> mode
                }
                val focus = if (mode == "locked") FocusState(7, "locked", "对焦已锁定", true, true, .55f to .42f)
                    else FocusState(7, "auto", "自动对焦", true, false)
                val data = message("status").put("state", state).put("frames", 743)
                    .put("config", org.json.JSONObject().put("width", 1920).put("height", 1080).put("fps", 60)
                        .put("lockFocus", state == "ready").put("lockExposure", state == "ready"))
                    .put("message", if (mode == "error") "手机空间不足，请备份已有原片后腾出空间" else "")
                view.display(PhoneStatus("REDMI Turbo 4 Pro · A032", data,
                    if (lost) "连接中断，正在重连，本机继续录像" else "已连接",
                    if (mode == "saved") "原片回传  67%" else "", if (mode == "lowSpace") 500_000_000L else 42_000_000_000L,
                    true, scan, !scan && !lost && mode != "joining", false, mode == "dimmed", mode in listOf("paused", "unavailable"),
                    mode in listOf("hidden", "idleHidden"), focus = focus, resumedPreview = mode == "recovered", previewFailed = mode == "unavailable",
                    joinNetwork = if (mode == "joining") "MotionLab-ABCDE0" else null))
                view.measure(View.MeasureSpec.makeMeasureSpec(2*w, View.MeasureSpec.EXACTLY),
                    View.MeasureSpec.makeMeasureSpec(2*h, View.MeasureSpec.EXACTLY))
                view.layout(0, 0, 2*w, 2*h)
                val bounds = Rect()
                view.main.getDrawingRect(bounds)
                view.offsetDescendantRectToMyCoords(view.main, bounds)
                assertTrue("main $w × $h $bounds", bounds.bottom <= 2*h && bounds.top >= 0 &&
                    bounds.width() >= 260 && bounds.height() >= 96)
                assertTrue(view.image.width > 0 && view.image.height > 0)
                assertEquals(mode == "locked", view.autoFocus.visibility == View.VISIBLE)
                assertEquals(mode in listOf("idle", "locked", "saved", "ready", "recovered", "lowSpace", "lostReady"), view.image.isClickable)
                if (mode == "lostReady") assertEquals("取消准备并断开", view.main.text.toString())
                if (mode == "joining") assertEquals("加入并配对", view.main.text.toString())
                if (mode in listOf("idle", "ready", "recording")) {
                    if (w > h) assertTrue("wide viewfinder", view.image.width >= w * 2 * .64)
                    else assertTrue("portrait viewfinder", view.image.height >= h * 2 * .63)
                }
                if (mode == "unavailable") {
                    assertNull(view.image.drawable)
                    assertEquals("恢复相机", view.cameraAction.text.toString())
                }
                assertEquals(!scan && mode != "joining", view.cameraAction.visibility == View.VISIBLE)
                if (mode == "paused" || mode == "hidden") assertNull(view.image.drawable)
                if (mode == "paused") assertEquals("恢复相机", view.cameraAction.text.toString())
                if (mode == "hidden" || mode == "idleHidden") assertEquals("显示画面", view.cameraAction.text.toString())
                if (mode == "dimmed") assertEquals("恢复", view.menu.text.toString())
                if (mode == "ready" || mode == "recording") assertEquals("隐藏画面", view.cameraAction.text.toString())
                if (mode == "locked") assertTrue(view.autoFocus.right < view.cameraAction.left)
                if (state == "recording") {
                    assertEquals("结束本机录像", view.main.text.toString())
                    assertTrue(view.main.isEnabled)
                }
                val bmp = Bitmap.createBitmap(2*w, 2*h, Bitmap.Config.ARGB_8888)
                view.draw(Canvas(bmp))
                File(folder, "$mode-$w.png").outputStream().use { bmp.compress(Bitmap.CompressFormat.PNG, 100, it) }
                bmp.recycle()
            }
            view.image.clearFrame()
            picture.recycle()
        }
    }
}
