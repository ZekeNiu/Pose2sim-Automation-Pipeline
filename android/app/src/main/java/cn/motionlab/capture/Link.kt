package cn.motionlab.capture

import android.content.Context
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.os.Build
import android.os.SystemClock
import org.json.JSONObject
import java.io.Closeable
import java.net.InetAddress
import java.net.Socket
import java.util.concurrent.atomic.AtomicReference
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import javax.net.ssl.SSLException
import kotlin.concurrent.thread

/** Independent control and file channels. Only an authenticated peer can send camera commands. */
internal class Link(private val context: Context,
                    private val identity: Identity,
                    private val recordings: Recordings,
                    private val status: () -> JSONObject,
                    private val canTransfer: () -> Boolean,
                    private val onConnected: (Endpoint?, String) -> Unit,
                    private val onCommand: (JSONObject) -> Unit,
                    private val onProgress: (String) -> Unit,
                    private val usb: Endpoint? = null) : Closeable {
    val usbTest get() = usb != null
    val requestedNetwork get() = join != null
    @Volatile var returning = false
        private set
    @Volatile private var running = true
    @Volatile private var join: WifiJoin? = null
    @Volatile private var control: Wire? = null
    @Volatile private var upload: Wire? = null
    @Volatile private var video: Wire? = null
    @Volatile private var videoWriting = 0L
    @Volatile var forceJpeg = false
        private set
    @Volatile var jpegReason = ""
        private set
    @Volatile private var needKey = true
    @Volatile var sync = true
    @Volatile var congestedUntil = 0L
        private set
    @Volatile var videoSkips = 0L
        private set
    @Volatile var videoSent = 0L
        private set
    private val packets = ArrayBlockingQueue<MonitorFrame>(3)
    @Volatile private var current: Endpoint? = null
    @Volatile private var enabled = false
    @Volatile private var update = true
    @Volatile private var heartbeat = 0L
    private val preview = AtomicReference<ByteArray?>(null)
    private val retries = java.util.concurrent.ConcurrentHashMap<String, Long>()
    private val model = Build.MODEL.take(75)
    private val os = "Android ${Build.VERSION.RELEASE}"

    // A Wi-Fi link without Internet may not be Android's default route.
    @Suppress("DEPRECATION")
    private fun wifi(host: String? = null): Network? {
        join?.let { return it.requireNetwork() }
        val cm = context.getSystemService(ConnectivityManager::class.java)
        val destination = host?.let { InetAddress.getByName(it) }
        return cm.allNetworks.firstOrNull { net ->
            cm.getNetworkCapabilities(net)?.hasTransport(NetworkCapabilities.TRANSPORT_WIFI) == true &&
                (destination == null || cm.getLinkProperties(net)?.routes?.any {
                    !it.isDefaultRoute && it.matches(destination)
                } == true)
        }
    }

    private fun connect(socket: Socket, host: String, port: Int) {
        if (usb != null) {
            socket.connect(usbAddress(usb), 3000)
            return
        }
        wifi(host)?.bindSocket(socket)
        directConnect(socket, host, port)
    }

    fun run(peer: Endpoint) {
        if (usb != null) require(peer == usb && peer.paired && peer.wifi == null)
        if (peer.wifi != null) {
            val request = WifiJoin(context, { available ->
                if (!available) closeChannels()
                if (running) onConnected(null, if (available) "已加入采集网络，正在连接电脑"
                    else "采集网络中断，正在等待恢复，请检查热点")
            }, { notice ->
                if (running) onConnected(null, notice)
                close()
            })
            join = request
            onConnected(null, "请在系统提示中确认加入采集网络")
            request.start(peer.wifi)
            if (!running) return
        }
        // Only the system's network request needs the Wi-Fi credentials.
        start(peer.copy(wifi = null))
    }

    private fun start(peer: Endpoint) {
        thread(name = "phone-control") {
            var endpoint = peer
            while (running) {
                if (join?.available == false) {
                    Thread.sleep(250)
                    continue
                }
                var discover = false
                try {
                    Wire(endpoint, ::connect).use { wire ->
                        if (!running) return@use
                        control = wire
                        val welcome = wire.login(endpoint, identity.device, model, os, false)
                        if (!running) return@use
                        synchronized(identity) {
                            if (!running) return@use
                            if (usb != null) {
                                if (welcome != usb || identity.load() != usb)
                                    throw PeerError("电脑配对已改变，USB 测试已停止")
                            } else if (identity.load() != welcome) identity.save(welcome)
                        }
                        endpoint = welcome
                        heartbeat = SystemClock.elapsedRealtime()
                        current = welcome
                        enabled = false
                        forceJpeg = false
                        sync = true
                        update = true
                        onConnected(welcome, if (usbTest) "USB 测试已连接" else "已连接  ${welcome.host}")
                        while (running) {
                            val obj = wire.read()
                            val t1 = SystemClock.elapsedRealtimeNanos()
                            heartbeat = t1 / 1_000_000L
                            when (obj.getString("type")) {
                                "ping" -> wire.send(message("pong").put("t0", obj.getLong("t0"))
                                    .put("t1", t1).put("t2", SystemClock.elapsedRealtimeNanos()))
                                "preview" -> {
                                    enabled = obj.optBoolean("enabled")
                                    if (!enabled) clearPreview()
                                }
                                "syncPreview" -> {
                                    if (obj.optBoolean("jpeg")) useJpeg("电脑解码异常，已切换为 JPEG")
                                    sync = true
                                }
                                "retry" -> retry(obj.optString("capture"), welcome.pin)
                                else -> onCommand(obj.put("_receivedNs", t1))
                            }
                        }
                    }
                } catch (e: PeerError) {
                    if (running) onConnected(null, e.notice.ifBlank { "连接被拒绝，请重新扫码" })
                    close()
                    break
                } catch (_: SSLException) {
                    if (running) onConnected(null, if (usbTest) "USB 测试无法确认电脑身份，请检查原配对"
                        else "无法验证电脑身份，正在查找已配对的电脑")
                    discover = true
                } catch (_: Exception) {
                    if (running && join?.available != false)
                        onConnected(null, if (usbTest) "USB 测试连接中断，请检查数据线和端口转发"
                            else if (endpoint.paired) "连接中断，正在重连" else "无法连接，请检查局域网和电脑防火墙")
                    discover = true
                } finally {
                    current = null
                    control = null
                    enabled = false
                    clearPreview()
                    runCatching { video?.close() }
                    runCatching { upload?.close() }
                }
                if (running) {
                    if (!usbTest && discover && join?.available != false)
                        endpoint = endpoint.discover { wifi()?.bindSocket(it) } ?: endpoint
                    Thread.sleep(1_200)
                }
            }
        }
        // Old controllers still receive a throttled JPEG. New peers never write media on control.
        thread(name = "phone-watch") {
            while (running) {
                Thread.sleep(1_000)
                val wire = control
                if (wire != null && current != null && SystemClock.elapsedRealtime() - heartbeat > 8_000)
                    runCatching { wire.close() }
                val started = videoWriting
                if (started > 0 && SystemClock.elapsedRealtime() - started > 900)
                    runCatching { video?.close() }
            }
        }
        thread(name = "phone-status") {
            var last = 0L
            var lastPreview = 0L
            var announced: Wire? = null
            while (running) {
                val wire = control
                if (wire != null && current != null) {
                    try {
                        val t = SystemClock.elapsedRealtime()
                        if (update || t - last >= 1_000) {
                            update = false
                            // The desktop retains capabilities until the next connection.
                            // Never put a full mode table ahead of each clock reply.
                            val packet = status()
                            if (announced === wire) {
                                packet.remove("caps")
                                packet.remove("controls")
                            }
                            wire.send(packet)
                            announced = wire
                            last = t
                        }
                        if (enabled && wire.mediaSession == null && t - lastPreview >= 200) {
                            preview.getAndSet(null)?.let { bytes ->
                                wire.send(message("preview").put("jpeg", bytes.base64()))
                                lastPreview = t
                            }
                        }
                    } catch (_: Exception) { runCatching { wire.close() } }
                }
                Thread.sleep(50)
            }
        }
        thread(name = "phone-preview") {
            while (running) {
                val owner = current
                val session = control?.mediaSession
                if (!enabled || session == null || owner == null) {
                    Thread.sleep(80)
                    continue
                }
                try {
                    Wire(owner, ::connect).use { wire ->
                        video = wire
                        wire.login(owner, identity.device, model, os, false, session)
                        discardQueue()
                        needKey = true
                        sync = true
                        while (running && enabled && current == owner && control?.mediaSession == session) {
                            val packet = packets.poll(150, TimeUnit.MILLISECONDS) ?: continue
                            val now = SystemClock.elapsedRealtime()
                            if (now - packet.created > 110) {
                                packet.stats?.networkSkipped?.incrementAndGet()
                                congested(now)
                                continue
                            }
                            videoWriting = now
                            packet.meta.put("previewSentNs", SystemClock.elapsedRealtimeNanos())
                            wire.sendFrame(packet)
                            packet.stats?.sent?.mark()
                            videoSent++
                            videoWriting = 0L
                            if (SystemClock.elapsedRealtime() - now > 85)
                                congestedUntil = now + 2500
                        }
                    }
                } catch (_: Exception) {
                    if (running && enabled) {
                        congested(SystemClock.elapsedRealtime())
                        Thread.sleep(300)
                    }
                } finally {
                    videoWriting = 0L
                    video = null
                }
            }
        }
        thread(name = "phone-return") {
            while (running) {
                Thread.sleep(700)
                val owner = current ?: continue
                if (!canTransfer()) continue
                val pending = recordings.all().firstOrNull { dir ->
                    !recordings.received(dir) && (retries[dir.name] ?: 0) < SystemClock.elapsedRealtime() &&
                        recordings.owned(dir, owner.pin) && recordings.complete(dir)
                } ?: continue
                try {
                    returning = true
                    onProgress("正在核对原片")
                    recordings.manifest(pending)
                    if (!running || current != owner || !canTransfer()) continue
                    Wire(owner, ::connect).use { wire ->
                        upload = wire
                        wire.login(owner, identity.device, model, os, true)
                        recordings.transfer(pending, owner, wire, {
                            running && current == owner && canTransfer()
                        }) { percent ->
                            onProgress(if (percent == 100) "电脑正在核验原片" else "原片回传  $percent%")
                        }
                    }
                    onProgress("电脑已接收，手机原片保留")
                } catch (e: Exception) {
                    retries[pending.name] = SystemClock.elapsedRealtime() + 12_000
                    onProgress(when {
                        !canTransfer() -> "录制结束后继续回传"
                        e is PeerError -> e.notice
                        else -> "回传暂停，将自动重试"
                    })
                } finally {
                    upload = null
                    returning = false
                }
            }
        }
    }

    fun retry(id: String, pin: String) {
        recordings.retry(id, pin)
        retries.remove(id)
    }

    fun changed() { update = true }
    val wantsPreview get() = running && enabled && current != null
    val binary get() = wantsPreview && control?.mediaSession != null
    fun useJpeg(reason: String) { jpegReason = reason; forceJpeg = true }
    private fun discardQueue() {
        while (true) {
            val frame = packets.poll() ?: break
            frame.stats?.networkSkipped?.incrementAndGet()
            videoSkips++
        }
    }

    fun clearPreview() {
        preview.set(null)
        discardQueue()
        needKey = true
        sync = true
    }

    fun newCamera() {
        clearPreview()
        forceJpeg = false
        jpegReason = ""
        congestedUntil = 0
    }

    private fun congested(now: Long) {
        videoSkips++
        discardQueue()
        needKey = true
        congestedUntil = now + 2500
        sync = true
    }

    fun offer(packet: MonitorFrame) {
        val key = packet.meta.optBoolean("key")
        packet.stats?.let {
            it.encoded.incrementAndGet()
            it.codec = packet.meta.optString("codec")
            it.reason = packet.meta.optString("fallback")
        }
        if (!binary || video == null || (needKey && !key)) {
            packet.stats?.networkSkipped?.incrementAndGet()
            videoSkips++
            return
        }
        if (key) {
            if (packets.isNotEmpty()) discardQueue()
            needKey = false
        }
        if (!packets.offer(packet)) {
            packet.stats?.networkSkipped?.incrementAndGet()
            congested(SystemClock.elapsedRealtime())
        }
    }
    fun frame(data: ByteArray) { if (enabled && data.size < 250_000) preview.set(data) }

    override fun close() {
        running = false
        join?.close()
        closeChannels()
    }

    private fun closeChannels() {
        val oldControl = control
        val oldUpload = upload
        val oldVideo = video
        current = null
        enabled = false
        clearPreview()
        thread(name = "phone-disconnect") {
            runCatching { oldControl?.close() }
            runCatching { oldUpload?.close() }
            runCatching { oldVideo?.close() }
        }
    }
}
