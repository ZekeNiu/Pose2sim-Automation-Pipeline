package cn.motionlab.capture

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class SampleTimesTest {
    @Test fun queuedKeyframesBeforeTargetAreSkippedAndRetriesAreBounded() {
        val times = SampleTimes(true)
        var requests = 0
        fun accept(us: Long, key: Boolean) = times.acceptVideo(us, key, 100_000_000L) { requests++ }
        for (us in listOf(10_000L, 20_000L, 30_000L, 90_000L, 100_000L, 116_667L)) times.sensor(us * 1000L)
        assertEquals(false, accept(10_000, true))
        assertEquals(0, requests)
        assertEquals(false, accept(20_000, true))
        assertEquals(false, accept(30_000, true))
        assertEquals(3, times.earlyKeys)
        assertEquals(30_000_000L, times.lastEarlyNs)
        assertEquals(false, accept(90_000, false))
        assertEquals(0, requests)
        assertEquals(false, accept(100_000, false))
        assertEquals(1, requests)
        assertEquals(100_000_000L, times.retryAtSensorNs)
        assertEquals(false, accept(116_667, false))
        assertEquals(1, requests)
        times.sensor(133_333_000L)
        assertEquals(true, accept(133_333, true))
        assertEquals(0L, times.sample(133_333))
        assertEquals(true, accept(150_000, false))
        assertEquals(true, SampleTimes(false).acceptVideo(10_000, true, 100_000_000L) { error("unknown clock") })
    }

    @Test fun timestampQuantizationDoesNotAccumulateDrift() {
        var sum = 0L
        var prev = 0L
        var raw = 0L
        for (i in 0..120_000) {
            raw += if (i % 5 == 0) 16_923L else 16_651L
            val mux = videoMuxTimeUs(raw)
            sum += ((mux - prev) * 9L + 50L) / 100L
            assertEquals((raw * 9L + 50L) / 100L, sum)
            prev = mux
        }
    }

    @Test fun afterAndBefore() {
        val times = SampleTimes(true)
        times.sensor(1_201_300_700L)
        assertEquals(0L, times.sample(1_201_301L))
        assertEquals(16_667L, times.sample(1_217_968L))
        assertEquals(0L, times.lastNs)
        assertEquals("unknown", times.source)
        times.sensor(1_217_968_730L)
        assertEquals("sensor_realtime", times.source)
        assertEquals(1_201_300_700L, times.firstNs)
        assertEquals(1_217_968_730L, times.lastNs)
        assertEquals(60.0, times.frameRate, 0.01)
    }

    @Test fun unknownTimeBaseCannotBecomeRealtime() {
        val times = SampleTimes(false)
        times.sensor(90_000_000L)
        times.sample(90_000L)
        assertEquals(0L, times.firstNs)
        assertEquals(0L, times.lastNs)
        assertEquals("unknown", times.source)
    }

    @Test fun ambiguousOrUnrelatedSensorIsNotInferred() {
        val times = SampleTimes(true)
        times.sensor(90_000_001L)
        times.sensor(90_000_002L)
        times.sample(90_000L)
        times.sensor(99_998_000L)
        times.sample(100_000L)
        assertEquals(0L, times.firstNs)
        assertEquals(0L, times.lastNs)
        assertEquals("unknown", times.source)
    }

    @Test fun longVariableRateRecordingIsNotTruncatedOrRenumbered() {
        val times = SampleTimes(true)
        val first = 7_100_000_000_000L
        var current = first
        for (n in 0..12_000) {
            times.sensor(current * 1000L)
            if (n > 2) times.sensor(current * 1000L - 8_000_000L)
            assertEquals(current - first, times.sample(current))
            current += if (n % 2 == 0) 16_667L else 33_333L
        }
        assertEquals(12_001L, times.count)
        assertEquals(40.0, times.frameRate, 0.00001)
        assertEquals(first * 1000L, times.firstNs)
        assertEquals((first + 300_000_000L) * 1000L, times.lastNs)
    }

    @Test fun badTimestampsCannotCorruptEarlierEvidence() {
        val times = SampleTimes(true)
        times.sensor(40_000_000L)
        times.sample(40_000L)
        assertThrows(IllegalArgumentException::class.java) { times.sample(40_000L) }
        assertThrows(IllegalArgumentException::class.java) { times.sample(30_000L) }
        assertEquals(1L, times.count)
        assertEquals(40_000_000L, times.firstNs)
    }
}
