package cn.motionlab.capture

import android.graphics.Bitmap
import android.graphics.Canvas
import android.view.View
import java.nio.ByteBuffer
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executor
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class PreviewFlowTest {
    @Test fun callbackJitterCannotHalveThePreviewRate() {
        val thirty = PreviewCadence(30)
        val sixty = PreviewCadence(60)
        val slow = PreviewCadence(60)
        var accepted = 0
        var previousNext = 0L
        var oldCount = 0
        for (i in 0 until 1800) {
            val tick = 1_000_000_000L + i*1_000_000_000L/30
            val jitter = if (i % 2 == 0) 6_000_000L else 0L
            val arrival = tick + jitter
            if (arrival >= previousNext) {
                previousNext = maxOf(previousNext + 33_333_333L, arrival + 28_000_000L)
                oldCount++
            }
            assertTrue(thirty.accept(tick, arrival))
            assertTrue(slow.accept(tick, arrival))
            val fastTick = 1_000_000_000L + i*1_000_000_000L/60
            if (sixty.accept(fastTick, fastTick + jitter)) accepted++
        }
        assertEquals(900, oldCount)
        assertEquals(900, accepted)
    }

    @Test fun resetAndLongPauseDoNotReplayOldFrames() {
        val cadence = PreviewCadence(60)
        assertTrue(cadence.accept(400_000_000, 410_000_000))
        assertFalse(cadence.accept(400_000_000, 420_000_000))
        assertTrue(cadence.accept(100_000_000, 430_000_000))
        assertTrue(cadence.accept(1_100_000_000, 1_130_000_000))
        assertFalse(cadence.accept(1_116_666_667, 1_150_000_000))
        assertTrue(cadence.accept(0, 1_160_000_000))
        assertFalse(cadence.accept(0, 1_171_000_000))
        assertTrue(cadence.accept(1_150_000_000, 1_180_000_000))
    }

    @Test fun saturatedDisplayDoesNotDelayEncoderOrRecycleItsPixels() {
        val pool = ArrayBlockingQueue<PreviewPixels>(3)
        val displayTasks = ArrayDeque<Runnable>()
        var shown = -1
        val display = LatestOnly<PreviewSample>(Executor { displayTasks.addLast(it) },
            { it.release() }, { shown = it.pixels.nv21[0].toInt(); it.release() })
        val encoded = mutableListOf<Int>()
        val encoder = LatestOnly<PreviewSample>(Executor { it.run() },
            { it.release() }, { encoded.add(it.pixels.nv21[0].toInt()); it.release() })
        val evidence = PreviewEvidence(8, "lens", true, JSONObject())
        val stats = PreviewStats(8)
        repeat(3) { i ->
            val pixels = PreviewPixels(2,2)
            pixels.nv21[0] = i.toByte()
            val sample = PreviewSample(pixels, FocusFrame(8, 90), 123+i.toLong(), 224L, evidence, stats, pool)
            display.offer(sample.retain())
            encoder.offer(sample.retain())
            sample.release()
        }
        assertEquals(listOf(0,1,2), encoded)
        assertEquals(1, displayTasks.size)
        assertEquals(2, pool.size)
        displayTasks.removeFirst().run()
        assertEquals(2, shown)
        assertEquals(3, pool.size)
        display.close()
        encoder.close()
    }

    @Test fun statsDistinguishCaptureFromNewFramesActuallyDrawn() {
        val stats = PreviewStats(31)
        repeat(31) { stats.sensor.mark(1_000_000_000L + it*1_000_000_000L/30) }
        repeat(16) { stats.sent.mark(1_000_000_000L + it*1_000_000_000L/15) }
        val out = stats.describe(2_010_000_000L)
        assertEquals(30.0, out.getDouble("cameraHz"), .01)
        assertEquals(15.0, out.getDouble("sendHz"), .01)
        assertEquals(66.666667, out.getDouble("sendGapP95Ms"), .001)
        assertEquals(0.0, stats.describe(3_000_000_000L).getDouble("sendHz"), .001)
        val view = FocusImage(RuntimeEnvironment.getApplication())
        val spec = View.MeasureSpec.makeMeasureSpec(50, View.MeasureSpec.EXACTLY)
        view.measure(spec,spec)
        view.layout(0,0,50,50)
        val picture = Bitmap.createBitmap(16,16,Bitmap.Config.ARGB_8888)
        val canvas = Canvas(Bitmap.createBitmap(50,50,Bitmap.Config.ARGB_8888))
        repeat(2) { view.showFrame(picture, FocusFrame(31,90), stats) }
        repeat(3) { view.draw(canvas) }
        assertEquals(1, stats.describe().getInt("screenShown"))
        assertEquals(1, stats.describe().getInt("screenSkipped"))
    }

    @Test fun coalescedChromaRowsPreserveAliasedBytesAndPadding() {
        val input = byteArrayOf(77, 11, 78, 12, 79, 13, 80, 14)
        val out = ByteBuffer.allocateDirect(12)
        val scratch = ByteArray(4)
        putMonitorPlane(out, 6, 2, 2, 2, input, 1, 2, scratch)
        out.position(1)
        putMonitorPlane(out, 6, 2, 2, 2, input, 0, 2, scratch)
        val bytes = ByteArray(12)
        out.position(0)
        out.get(bytes)
        assertArrayEquals(byteArrayOf(11,77,12,78,0,0,13,79,14,80,0,0), bytes)
    }
}
