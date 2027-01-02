package cn.motionlab.capture

import android.os.SystemClock
import org.json.JSONObject
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

/** Rate-limit only high-rate inputs. Callback scheduling jitter must not halve an ordinary 30 Hz feed. */
internal class PreviewCadence(private val fps: Int) {
    private var lastNs = 0L
    private var nextNs = 0L
    private var hardwareTime = false

    fun accept(sensorNs: Long, arrivalNs: Long): Boolean {
        val hardware = sensorNs > 0L
        val tick = if (hardware) sensorNs else arrivalNs
        val delta = tick - lastNs
        val reset = lastNs == 0L || hardware != hardwareTime || delta < 0L || delta > 250_000_000L
        if (!reset && hardware && delta == 0L) return false
        lastNs = tick
        hardwareTime = hardware
        if (fps <= 30) return true
        val period = 33_333_333L
        // Keep phase through jitter. Do not make up dropped frames, or suppress slower variable exposures.
        if (reset || delta >= 31_000_000L) nextNs = tick
        if (tick + 2_000_000L < nextNs) return false
        nextNs = maxOf(nextNs + period, tick + period / 2)
        return true
    }
}

/** One pending item, one consumer. Replacement is safe only for independent raw images. */
internal class LatestOnly<T : Any>(
    private val worker: Executor,
    private val discard: (T) -> Unit,
    private val consume: (T) -> Unit
) {
    private val latest = AtomicReference<T?>()
    private var running = false
    private var closed = false

    @Synchronized fun offer(item: T) {
        if (closed) { discard(item); return }
        latest.getAndSet(item)?.let(discard)
        if (!running) dispatch()
    }

    private fun dispatch() {
        running = true
        try {
            worker.execute {
                try { latest.getAndSet(null)?.let(consume) }
                finally {
                    synchronized(this) {
                        running = false
                        if (!closed && latest.get() != null) dispatch()
                    }
                }
            }
        } catch (_: java.util.concurrent.RejectedExecutionException) {
            running = false
            clear()
        }
    }

    @Synchronized fun clear() { latest.getAndSet(null)?.let(discard) }
    @Synchronized fun close() { closed = true; clear() }
}

/** No imagery, addresses or identifying information. Times on a stage are always from the same clock. */
internal class FrameRate {
    private val times = LongArray(128)
    private var head = 0
    private var size = 0
    private var count = 0L

    @Synchronized fun mark(now: Long = SystemClock.elapsedRealtimeNanos()) {
        times[head] = now
        head = (head+1) % times.size
        if (size < times.size) size++
        count++
    }

    @Synchronized fun describe(out: JSONObject, total: String, stem: String, now: Long) {
        val first = (head + times.size - size) % times.size
        val recent = (0 until size).map { times[(first + it) % times.size] }.filter { now-it in 0..2_000_000_000L }
        val span = if (recent.size > 1) recent.last() - recent.first() else 0
        val gaps = recent.zipWithNext { a, b -> (b-a)/1e6 }.sorted()
        out.put(total, count)
            .put(stem+"Hz", if (span > 0 && now-recent.last() < 500_000_000L)
                (recent.size-1)*1e9/span else 0.0)
            .put(stem+"GapP95Ms", gaps.getOrNull((gaps.size*95+99)/100 - 1))
            .put(stem+"GapMaxMs", gaps.lastOrNull())
    }
}

internal class PreviewStats(val session: Long) {
    val sensor = FrameRate()
    val images = FrameRate()
    val sent = FrameRate()
    val screen = FrameRate()
    val accepted = AtomicLong()
    val cadenceSkipped = AtomicLong()
    val captureSkipped = AtomicLong()
    val screenSkipped = AtomicLong()
    val encoderSkipped = AtomicLong()
    val encoded = AtomicLong()
    val networkSkipped = AtomicLong()
    @Volatile var codec = ""
    @Volatile var reason = ""

    fun describe(now: Long = SystemClock.elapsedRealtimeNanos()) = JSONObject().apply {
        put("session", session)
        put("sampleNs", now)
        sensor.describe(this, "cameraResults", "camera", now)
        images.describe(this, "images", "input", now)
        sent.describe(this, "sent", "send", now)
        screen.describe(this, "screenShown", "screen", now)
        put("accepted", accepted.get())
        put("cadenceSkipped", cadenceSkipped.get())
        put("captureSkipped", captureSkipped.get())
        put("screenSkipped", screenSkipped.get())
        put("encoderSkipped", encoderSkipped.get())
        put("encoded", encoded.get())
        put("networkSkipped", networkSkipped.get())
        put("codec", codec)
        put("reason", reason)
    }
}
