package cn.motionlab.capture

import android.hardware.camera2.CameraCharacteristics as CC
import android.hardware.camera2.CameraMetadata as CM
import android.util.Range
import android.util.Size
import org.json.JSONArray
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowCameraCharacteristics

/** Synthetic ordinary-session metadata. These are candidates, not achieved frame rates. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class CameraProfilesTest {
    private val cc = ShadowCameraCharacteristics.newCameraCharacteristics()
    private val fhd = Size(1920, 1080)
    private val hd = Size(1280, 720)
    private val vga = Size(640, 480)
    private val codecs = listOf(AvcEncoder("first", 8_000_000), AvcEncoder("second", 7_000_000))
    private fun profiles(
        videos: Map<Size, Long> = mapOf(fhd to 16_666_667L),
        rates: List<Range<Int>> = listOf(Range(30, 30)),
        previews: Map<Size, Long> = mapOf(hd to 16_666_667L, vga to 16_666_667L)
    ) = regularProfiles("lens-a", "后置 · lens-a", cc, videos, rates, previews) { _, _ -> codecs }

    @Test fun intersectRegularCameraAndCodecReportsWithoutPresetSizesOrRates() {
        val extra = Size(2560, 1440)
        val rates = listOf(Range(15, 48), Range(48, 48), Range(15, 30), Range(15, 72), Range(0, 57))
        val modes = regularProfiles("lens", "外接", cc, mapOf(extra to 20_833_333L, hd to 13_888_889L),
            rates, emptyMap()) { size, fps -> if (size == hd && fps == 48) emptyList() else codecs }
        assertEquals(setOf(extra to 30, extra to 48, hd to 30, hd to 72),
            modes.map { it.size to it.fps }.toSet())
        assertEquals(4, modes.size)
        assertEquals(48, modes.single { it.fps == 48 }.describe().getInt("fpsMin"))
        assertEquals(15, modes.first { it.fps == 30 }.describe().getInt("fpsMin"))
        assertTrue(modes.all { it.matches(it.describe()) })
        assertTrue(profiles(rates = emptyList()).isEmpty())
    }

    @Test fun noFastModesFromUnknownTimingOrInsufficientStreamDuration() {
        val rates = listOf(30, 60, 90, 120).map { Range(it, it) }
        fun fps(ns: Long) = profiles(mapOf(fhd to ns), rates).map { it.fps }
        assertEquals(listOf(30, 60), fps(0))
        assertEquals(listOf(30), fps(33_333_334))
        assertTrue(fps(Long.MAX_VALUE).isEmpty())
        assertTrue(fps(-1).isEmpty())
        // No constrained high-speed table can add a regular rate.
        assertEquals(listOf(30), profiles(mapOf(fhd to 8_333_333L)).map { it.fps })
    }

    @Test fun matchingPreviewIsPreferredAndNeitherCadenceNorAspectIsInvented() {
        assertEquals(hd, profiles().single().preview)
        val qhd = Size(960, 540)
        val streams = mapOf(vga to 16_666_667L, hd to 33_333_334L, qhd to 33_333_334L,
            Size(641, 361) to 0L, Size(320, 180) to 0L)
        val modes = profiles(rates = listOf(Range(30, 30), Range(60, 60)), previews = streams)
        assertEquals(qhd, modes.single { it.fps == 30 }.preview)
        val fast = modes.single { it.fps == 60 }
        assertEquals(vga, fast.preview)
        assertFalse(fast.preview!!.sameAspect(fast.size))
        val fourThirds = profiles(mapOf(Size(1440, 1080) to 33_333_333L)).single()
        assertEquals(vga, fourThirds.preview)
        assertTrue(fourThirds.preview!!.sameAspect(fourThirds.size))
        assertNull(profiles(previews = mapOf(vga to 50_000_000L)).single().preview)
    }

    @Test fun retriesAreFiniteAndKeepTheRequestedVideoMode() {
        val original = profiles().single()
        val fallback = original.alternatePreview(true)!!
        assertEquals(vga, fallback.preview)
        assertNull(fallback.alternatePreview(true))
        val recordingOnly = fallback.alternatePreview(false)!!
        assertNull(recordingOnly.preview)
        assertNull(recordingOnly.alternatePreview(false))
        val other = recordingOnly.alternateEncoder()!!
        assertEquals("second", other.encoder)
        assertEquals(7_000_000, other.bitrate)
        assertNull(other.alternateEncoder())
        assertNull(other.preview)
        assertTrue(other.matches(original.describe()))
        assertEquals("first", original.encoder)
        assertEquals(hd, original.preview)
    }

    @Test fun fixedFocusLensAndLargeReportsKeepTruthfulAndBalancedCapabilities() {
        shadowOf(cc).apply {
            set(CC.CONTROL_AF_AVAILABLE_MODES, intArrayOf(CM.CONTROL_AF_MODE_AUTO))
            set(CC.LENS_INFO_MINIMUM_FOCUS_DISTANCE, 0f)
        }
        val profile = profiles().single()
        assertFalse(profile.describe().getBoolean("lockFocus"))
        val groups = (0..2).map { lens ->
            List(200) { i -> profile.copy(lens = "$lens", name = "外接 · $lens", size = Size(640 + i * 2, 480)) }
        }
        val result = boundedProfiles(groups)
        assertTrue(result.size < groups.flatten().size)
        val counts = result.groupingBy { it.lens }.eachCount().values
        assertEquals(3, counts.size)
        assertTrue(counts.max() - counts.min() <= 1)
        assertTrue(JSONArray(result.map { it.describe() }).toString().toByteArray().size <= 40 * 1024)
    }
}
