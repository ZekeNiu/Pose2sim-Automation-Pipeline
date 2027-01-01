package cn.motionlab.capture

import kotlin.math.abs

// Media3 1.9.3 converts each *duration* to 90 kHz separately. Rounding
// absolute positions first prevents these duration errors from adding up.
internal fun videoMuxTimeUs(relativeUs: Long): Long {
    val ticks = (relativeUs * 9L + 50L) / 100L
    return (ticks * 100L + 4L) / 9L
}

/**
 * Camera2 reports first-row exposure in ns, MediaCodec echoes surface PTS in µs.
 * A PTS with no unique capture-result match has no inferred exposure time.
 */
internal class SampleTimes(private val realtime: Boolean) {
    private val recent = ArrayDeque<Long>()
    private var firstUs: Long? = null
    private var lastUs: Long? = null
    var firstNs = 0L
        private set
    var lastNs = 0L
        private set
    var count = 0L
        private set
    var earlyKeys = 0
        private set
    var lastEarlyNs = 0L
        private set
    var retryAtSensorNs = 0L
        private set
    val frameRate get() = if (count > 1) (count - 1) * 1_000_000.0 /
        (checkNotNull(lastUs) - checkNotNull(firstUs)) else 0.0
    val source get() = if (firstNs > 0 && lastNs > 0) "sensor_realtime" else "unknown"

    fun sensor(ns: Long) {
        if (!realtime || ns <= 0) return
        if (recent.size == 240) recent.removeFirst()
        recent.addLast(ns)
        // A camera capture result may arrive after the corresponding encoded frame.
        if (firstUs != null && abs(checkNotNull(firstUs) * 1000L - ns) < 1000L) firstNs = match(firstUs!!)
        if (lastUs != null && abs(checkNotNull(lastUs) * 1000L - ns) < 1000L) lastNs = match(lastUs!!)
    }

    fun match(us: Long): Long =
        recent.singleOrNull { abs(us * 1000L - it) < 1000L } ?: 0L

    // A sync-frame request can reach a queued input that predates the target.
    // Wait until the encoder has actually passed the target before asking once
    // more. An immediate retry can just select another queued pre-target frame.
    fun acceptVideo(us: Long, key: Boolean, targetNs: Long, requestAgain: () -> Unit): Boolean {
        if (count > 0L) return true
        if (!key && (earlyKeys == 0 || retryAtSensorNs != 0L)) return false
        val tick = match(us)
        if (!key) {
            if (tick > 0L && tick >= targetNs) {
                retryAtSensorNs = tick
                requestAgain()
            }
            return false
        }
        if (tick == 0L || tick >= targetNs) return true
        lastEarlyNs = tick
        earlyKeys++
        return false
    }

    fun sample(us: Long): Long {
        require(us >= 0 && (lastUs == null || us > checkNotNull(lastUs))) { "录像时间戳没有递增" }
        if (firstUs == null) {
            firstUs = us
            firstNs = match(us)
        }
        lastUs = us
        lastNs = match(us)
        count++
        return us - checkNotNull(firstUs)
    }
}
