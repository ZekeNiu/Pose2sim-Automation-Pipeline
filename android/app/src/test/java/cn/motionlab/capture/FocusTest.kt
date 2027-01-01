package cn.motionlab.capture

import android.graphics.Rect
import android.hardware.camera2.CameraMetadata as CM
import android.util.Size
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class FocusTest {
    private val sensor = Rect(0, 0, 4000, 3000)
    private val video = Size(1920, 1080)
    private val start = CM.CONTROL_AF_TRIGGER_START
    private val good = CM.CONTROL_AF_STATE_FOCUSED_LOCKED
    private val bad = CM.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED

    @Test fun displayedPointIsInvertedForTheActualFrameOnly() {
        val corners = listOf(0f to 0f, 0f to 1f, 1f to 1f, 1f to 0f)
        for (i in 0..3) {
            val frame = FocusFrame(4, 90 * i)
            assertEquals(corners[i], frame.raw(0f, 0f))
            val raw = frame.raw(.25f, .75f)
            val status = FocusState(4, "seeking", "", true, true, raw)
            assertEquals(.25f to .75f, status.point(frame))
            assertEquals(raw, status.point(FocusFrame(4, 0)))
            assertNull(status.point(FocusFrame(3, frame.rotation)))
        }
    }

    @Test fun widescreenRegionIsInsideBothOutputsEvenAtEdges() {
        val map = FocusMap(sensor, null, Size(640, 360), video)
        val tl = map.area(map.target("0", null, 0f to 0f))!!.region
        val br = map.area(map.target("0", null, 1f to 1f))!!.region
        assertEquals(0, tl.rect.left)
        assertEquals(375, tl.rect.top)
        assertEquals(4000, br.rect.right)
        assertEquals(2625, br.rect.bottom)
        assertTrue(tl.meteringWeight > 0)
        assertThrows(IllegalArgumentException::class.java) { map.target("0", null, 1.1f to 0f) }
    }

    @Test fun previewOnlyStripsAreRejectedAndRememberedPointsAreRemapped() {
        val map = FocusMap(sensor, Rect(400, 100, 3600, 2500), Size(640, 480), video)
        assertNull(map.area(map.target("0", null, .5f to .05f)))
        assertNull(map.area(map.target("0", null, .5f to .95f)))
        val target = map.target("0", "2", .25f to .5f)
        assertTrue(map.area(target)!!.region.rect.contains(1200, 1300))
        val next = FocusMap(sensor, null, Size(640, 360), video).area(target)!!
        assertTrue(next.region.rect.contains(1200, 1300))
        assertEquals(.30f, next.raw.first, .001f)
        assertEquals(.411f, next.raw.second, .001f)
        assertNull(FocusMap(sensor, Rect(1600, 1000, 2400, 2000), video, video).area(target))
    }

    @Test fun oldAndPassiveResultsCannotConfirmANewTrigger() {
        val af = FocusRun()
        af.begin(null, true)
        val old = af.generation
        assertTrue(af.observe(old, 1, start, good))
        assertTrue(af.confirmed)
        af.begin(null, true)
        val current = af.generation
        assertFalse(af.observe(old, 2, start, good))
        assertFalse(af.observe(current, 3, null, good))
        assertFalse(af.observe(current, 4, start, CM.CONTROL_AF_STATE_PASSIVE_FOCUSED))
        assertFalse(af.observe(current, 3, null, good))
        assertFalse(af.observe(current, 5, null, null))
        assertFalse(af.confirmed)
        assertTrue(af.observe(current, 6, null, good))
        assertEquals("locked", af.state)
        assertTrue(af.observe(current, 7, null, CM.CONTROL_AF_STATE_ACTIVE_SCAN))
        assertFalse(af.confirmed)
        assertEquals("failed", af.state)
    }

    @Test fun aFailedLockNeverPassesTheStartCheck() {
        val af = FocusRun()
        af.begin(null, true)
        assertFalse(af.ready(false, false, false))
        assertTrue(af.observe(af.generation, 10, start, bad))
        assertFalse(af.ready(true, false, true))
        af.begin(null, true)
        af.observe(af.generation, 12, start, good)
        assertFalse(af.ready(true, true, false))
        assertTrue(af.ready(true, true, true))
        af.reset()
        assertFalse(af.ready(true, false, true))
        assertTrue(af.ready(false, false, false))
    }

    @Test fun aTransientTapCanReturnToAutoOrBeReplacedByALongPress() {
        val map = FocusMap(sensor, null, video, video)
        val point = map.area(map.target("0", null, .35f to .65f))!!
        val af = FocusRun()
        af.begin(point, false)
        val token = af.generation
        af.observe(token, 2, start, good)
        assertEquals("focused", af.state)
        assertEquals("phone", af.source)
        af.reset()
        assertNull(af.area)
        assertFalse(af.observe(token, 3, start, good))
        assertEquals("auto", af.state)
        af.begin(point, true)
        af.observe(af.generation, 4, start, good)
        assertEquals("locked", af.state)
    }
}
