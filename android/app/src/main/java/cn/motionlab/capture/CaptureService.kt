package cn.motionlab.capture

import android.Manifest
import android.app.*
import android.content.Intent
import android.content.pm.PackageManager.PERMISSION_GRANTED
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.os.*
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

internal val filming = setOf("starting", "recording", "stopping")
private val inFlight = filming + setOf("preparing", "ready")
internal val labels = mapOf(
    "preparing" to "准备中", "ready" to "准备就绪", "starting" to "正在开始",
    "recording" to "录像中", "stopping" to "正在保存", "saved" to "原片已保存",
    "idle" to "待机", "error" to "请检查"
)

class CaptureService : Service() {
    inner class LocalBinder : Binder() { val service get() = this@CaptureService }
    private val main = Handler(Looper.getMainLooper())
    private val images = Executors.newSingleThreadExecutor()
    private val decoding = AtomicBoolean()
    private val drawing = AtomicBoolean()
    private val monitor = Monitor()
    private val power by lazy { getSystemService(PowerManager::class.java) }
    @Volatile private var thermal = PowerManager.THERMAL_STATUS_NONE
    @Volatile private var controls = JSONObject()
    @Volatile private var viewConfig: JSONObject? = null
    @Volatile private var response = ""
    @Volatile internal var dim = false
        private set
    internal val mirror get() = (if (state in inFlight) current.optJSONObject("config")
        else viewConfig)?.optBoolean("mirror") == true
    @Volatile private var lastImage = 0L
    @Volatile private var scanner: PairScanner? = null
    private var invitation: Endpoint? = null
    private val expireInvitation = Runnable { declineWifi("配对码已超时，请刷新后重新扫码") }
    internal val joinNetwork get() = invitation?.wifi?.ssid
    private val identity by lazy { Identity(this) }
    internal val library by lazy { Recordings(File(filesDir, "captures"), identity.device) }
    private var recorder: Recorder? = null
    @Volatile private var link: Link? = null
    @Volatile private var caps = JSONArray()
    @Volatile private var current = JSONObject().put("state", "idle").put("capture", "")
    @Volatile private var peer: Endpoint? = null
    private val scanning get() = scanner != null
    @Volatile private var generation = 0
    private var previewOpen = false
    private var closing = false
    private val battery by lazy { getSystemService(BatteryManager::class.java) }
    private var lastNotice = ""
    private val notifications by lazy { getSystemService(NotificationManager::class.java) }
    private var foreground = false

    internal var refresh: (() -> Unit)? = null
    @Volatile internal var frame: ((Bitmap, FocusFrame, PreviewStats) -> Unit)? = null
    @Volatile internal var focusState: FocusState? = null
        private set
    @Volatile internal var paused = false
        private set
    @Volatile internal var cameraOpening = false
        private set
    @Volatile internal var previewFailed = false
        private set
    internal val resumedPreview get() = previewOpen && !paused && !cameraOpening
    @Volatile internal var hidden = false
        private set
    internal val canFocus get() = active && !paused && !cameraOpening && !hidden && !scanning &&
        (state in setOf("idle", "ready", "saved") || (state == "error" && resumedPreview))
    internal var identify: (() -> Unit)? = null
    internal var note = "尚未连接"
        private set
    internal var transfer = ""
        private set
    internal val scan get() = scanning
    internal val paired get() = peer != null
    internal val usbTest get() = link?.usbTest == true
    internal val remembered get() = identity.remembered
    internal val active get() = foreground
    internal val status get() = current
    internal val state get() = current.optString("state", "idle")
    private val id get() = current.optString("capture")
    internal val mic get() = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PERMISSION_GRANTED

    override fun onBind(intent: Intent?) = LocalBinder()

    internal fun usbIssue(): String? {
        if (!usbAvailable(state, scanning, invitation != null || link?.requestedNetwork == true,
                closing || cameraOpening || paused || link?.returning == true))
            return "请在待机、未回传且未使用临时网络请求时开启 USB 测试"
        val endpoint = identity.load() ?: return "请先正常连接并配对电脑"
        if (identity.previous(endpoint.pin)?.optString("state") in inFlight)
            return "请先正常打开应用，核对上次采集状态"
        return null
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PERMISSION_GRANTED) {
            stopSelf()
            return START_NOT_STICKY
        }
        val action = intent?.action
        val usb = action == UsbTestActivity.ACTION
        if (usb && usbIssue() != null) {
            if (!foreground) stopSelf(startId)
            return START_NOT_STICKY
        }
        notifications.createNotificationChannel(NotificationChannel("capture", "现场采集", NotificationManager.IMPORTANCE_LOW))
        val mask = if (Build.VERSION.SDK_INT >= 30) ServiceInfo.FOREGROUND_SERVICE_TYPE_CAMERA or
            (if (mic) ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE else 0) else 0
        try {
            startForeground(11, notice("正在连接"), mask)
            foreground = true
        } catch (_: SecurityException) {
            note = "请在前台打开应用并允许使用相机"
            refresh?.invoke()
            stopSelf()
            return START_NOT_STICKY
        }
        try {
            if (recorder == null) initialize()
            if (state !in inFlight && invitation == null) {
                if (action == "scan") beginScan()
                else if (usb && !usbTest) {
                    val controller = checkNotNull(identity.load())
                    detach()
                    restore(controller)
                    attach(controller, true)
                    preview()
                }
                else if (link == null && !scanning) {
                    val controller = identity.load()
                    if (controller != null) {
                        restore(controller)
                        attach(controller)
                        preview()
                    } else beginScan()
                }
            }
            changed()
        } catch (_: Exception) {
            note = "无法启用采集，请检查相机权限、可用录像规格和剩余空间"
            shutdown()
        }
        return START_NOT_STICKY
    }

    private fun notice(text: String): Notification {
        val show = PendingIntent.getActivity(this, 1, Intent(this, MainActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, "capture").setSmallIcon(R.drawable.ic_capture)
            .setContentTitle(getString(R.string.brand)).setContentText(text)
            .setContentIntent(show).setOngoing(true).build()
    }

    private fun changed() {
        val line = if (paused) "相机已暂停  ·  $note" else "${labels[state]}  ·  $note"
        if (foreground && lastNotice != line) {
            lastNotice = line
            if (checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == PERMISSION_GRANTED || Build.VERSION.SDK_INT < 33)
                notifications.notify(11, notice(line))
        }
        link?.changed()
        refresh?.invoke()
    }

    private fun initialize() {
        val gen = ++generation
        val camera = Recorder(this,
            { data ->
                val copy = JSONObject(data.toString())
                main.post { if (generation == gen) consume(copy) }
            },
            { !paused && ((!hidden && frame != null) || link?.wantsPreview == true) },
            { (!hidden && frame != null) || (link?.wantsPreview == true && link?.binary != true) },
            { sample, protect ->
                if (generation == gen && !paused && recorder?.previewStats === sample.stats)
                    process(sample, gen, protect)
            },
            { bitmap, view, stats ->
                if (generation == gen && !paused && recorder?.previewStats === stats)
                    display(bitmap, view, stats, gen)
            },
            { _, _, _ -> main.post { if (generation == gen) changed() } },
            { focus -> main.post {
                if (generation == gen && !paused) {
                    focusState = focus
                    changed()
                }
            } },
            { if (generation == gen) link else null }
        )
        recorder = camera
        caps = camera.capabilities().getJSONArray("caps")
        controls = camera.controls()
        require(caps.length() > 0)
    }

    private fun restore(controller: Endpoint) {
        val previous = identity.previous(controller.pin) ?: return
        val old = previous.optString("capture")
        if (old.isEmpty()) return
        val directory = library.find(old)
        // A confirmed return belongs to a previous visit. Do not show its recording
        // settings or a perpetual "正在核对原片" in the freshly connected viewfinder.
        if (previous.optString("state") == "saved" && directory != null && library.received(directory)) return
        if (previous.optString("state") in inFlight) {
            if (directory != null && library.complete(directory)) {
                previous.put("state", "saved").put("message", "录制曾中断，请核对原片")
            } else {
                previous.put("state", "error").put("message", "采集中断，请在手机原片中核对已保留的内容")
            }
        }
        current = previous
    }

    private fun preview() {
        if (paused || previewOpen || current.optString("state") in inFlight) return
        val first = (0 until caps.length()).map { caps.getJSONObject(it) }
            .firstOrNull { it.getInt("fps") == 30 && it.getString("lens") == caps.getJSONObject(0).getString("lens") }
            ?: caps.getJSONObject(0)
        previewOpen = true
        previewFailed = false
        cameraOpening = true
        recorder?.prepare(JSONObject(first.toString()).put("device", identity.device).put("capture", "")
            .put("audio", false).put("stabilize", false).put("lockFocus", false).put("lockExposure", false))
    }

    private fun display(bitmap: Bitmap, view: FocusFrame, stats: PreviewStats, gen: Int) {
        if (!hidden && frame != null && drawing.compareAndSet(false, true)) {
            main.post {
                try {
                    if (gen == generation && !paused && !hidden && recorder?.previewStats === stats)
                        frame?.invoke(bitmap, view, stats)
                }
                finally { drawing.set(false) }
            }
        } else stats.screenSkipped.incrementAndGet()
        // Only older controllers receive a rotated JPEG through the control socket.
        val remote = link ?: return
        if (scanner != null || !remote.wantsPreview || remote.binary || images.isShutdown) return
        val now = SystemClock.elapsedRealtime()
        if (now - lastImage < 200 || !decoding.compareAndSet(false, true)) return
        lastImage = now
        images.execute {
            try {
                val bytes = ByteArrayOutputStream()
                if (remote === link && !remote.binary && remote.wantsPreview && !paused &&
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 75, bytes)) remote.frame(bytes.toByteArray())
            } catch (_: Exception) {
                stats.encoderSkipped.incrementAndGet()
            } finally { decoding.set(false) }
        }
    }

    private fun process(sample: PreviewSample, gen: Int, protect: Boolean) {
        val scan = scanner
        if (scan == null) {
            val remote = link?.takeIf { it.binary } ?: return
            if (sample.evidence.capture != (if (state in inFlight) id else "")) return
            if (sample.evidence.useSource && !remote.forceJpeg) return
            monitor.offer(remote, sample, protect, thermal >= PowerManager.THERMAL_STATUS_SEVERE)
            return
        }
        val now = SystemClock.elapsedRealtime()
        if (now - lastImage < 110 || images.isShutdown || !decoding.compareAndSet(false, true)) return
        lastImage = now
        val width = sample.pixels.w
        val height = sample.pixels.h
        val luma = sample.pixels.nv21.copyOf(width * height)
        images.execute {
            try {
                val destination = scan.read(luma, width, height, now) { enlarge ->
                    main.post { if (scanner === scan && gen == generation) recorder?.scanZoom(enlarge) }
                } ?: return@execute
                main.post {
                    if (gen == generation && scanner === scan) {
                        scanner = null
                        recorder?.scanZoom(false)
                        if (destination.wifi == null) {
                            restore(destination)
                            attach(destination)
                        } else {
                            invitation = destination
                            note = "等待确认加入采集网络"
                            changed()
                            // Only keep a pending offer in memory, never in saved app state.
                            main.postDelayed(expireInvitation, 120_000)
                        }
                    }
                }
            } catch (_: Exception) {
                // A single bad preview must not interrupt local recording.
            } finally { decoding.set(false) }
        }
    }

    private fun beginScan() {
        if (state in inFlight) return
        detach()
        paused = false
        hidden = false
        current = JSONObject().put("state", "idle").put("capture", "")
        scanner = PairScanner()
        note = "对准电脑上「添加手机」的配对码"
        preview()
        changed()
    }

    internal fun acceptWifi() {
        val destination = invitation ?: return
        if (!active || state in inFlight || !WifiJoin.permitted(this)) return
        main.removeCallbacks(expireInvitation)
        invitation = null
        restore(destination)
        attach(destination)
    }

    internal fun declineWifi(message: String) {
        if (invitation == null) return
        main.removeCallbacks(expireInvitation)
        invitation = null
        note = message
        changed()
    }

    private fun consume(data: JSONObject) {
        val incoming = data.optString("capture")
        if (incoming.isEmpty()) {
            if (paused || !previewOpen) return
            viewConfig = data.optJSONObject("config")
            val wasOpening = cameraOpening
            cameraOpening = false
            if (data.optString("state") == "error") {
                previewOpen = false
                if (!scanning) {
                    previewFailed = true
                    paused = true
                    focusState = null
                    link?.clearPreview()
                    changed()
                    return
                }
            }
            if (id.isNotEmpty()) {
                // Keep the last take's saved/error event separate from its replacement viewfinder.
                if (wasOpening) changed()
                return
            }
        }
        if (incoming != id || (state == "error" && incoming.isNotEmpty() && data.optString("state") == "idle")) return
        val old = state
        val next = data.getString("state")
        if (incoming.isEmpty() && next != "idle" && next != "error") return
        for (key in listOf("prepareRxNs", "startRxNs", "stopRxNs")) {
            current.optLong(key).takeIf { it > 0L }?.let { data.put(key, it) }
        }
        val oldConfig = current.optJSONObject("config")
        val newConfig = data.optJSONObject("config")
        val lockChanged = oldConfig?.optBoolean("lockFocus") != newConfig?.optBoolean("lockFocus") ||
            oldConfig?.optBoolean("lockExposure") != newConfig?.optBoolean("lockExposure")
        current = data
        if (next !in inFlight) hidden = false
        if (next == "error" || next == "saved") previewOpen = false
        if (next == "error" && scanning) note = "无法取景，请检查相机权限或重试"
        if (incoming.isNotEmpty() && (next != old || next == "saved" || next == "error")) {
            val owner = peer ?: identity.load()
            if (owner != null) identity.remember(current, owner.pin)
        }
        if (next != old || next == "idle" || lockChanged) changed() else refresh?.invoke()
        if (closing && next !in filming) shutdown()
        else if (next == "saved" && peer != null) preview()
    }

    private fun statusPacket(): JSONObject {
        val out = JSONObject(current.toString())
        thermal = power.currentThermalStatus
        return out.put("type", "status").put("caps", caps)
            .put("appVersion", BuildConfig.VERSION_NAME).put("versionCode", BuildConfig.VERSION_CODE)
            .put("previewProtocol", 2).put("previewStats", recorder?.previewStats?.describe())
            .put("usbTest", usbTest).put("transport", if (usbTest) "usb_test" else "lan")
            .put("remote", true).put("controls", controls).put("commandResult", response)
            .put("hidden", hidden).put("dim", dim).put("thermal", thermal)
            .put("viewConfig", viewConfig).put("focusMessage", focusState?.message)
            .put("previewSent", link?.videoSent).put("previewNetworkSkips", link?.videoSkips)
            .put("previewEncoderSkips", monitor.skipped)
            .put("paused", paused).put("cameraOpening", cameraOpening)
            .put("previewFailed", previewFailed)
            .put("focusState", focusState?.state)
            .put("audioPermission", mic).put("free", filesDir.usableSpace)
            .put("battery", battery.getIntProperty(BatteryManager.BATTERY_PROPERTY_CAPACITY))
    }

    private fun attach(to: Endpoint, usb: Boolean = false) {
        note = if (usb) "正在连接 USB 测试" else "正在连接  ${to.host}"
        lateinit var session: Link
        fun received(block: () -> Unit) {
            main.post { if (link === session) block() }
        }
        session = Link(this, identity, library, ::statusPacket, { state !in inFlight },
            { target, text -> received {
                peer = target
                note = text
                if (target == null && state == "recording") note += "，本机继续录像"
                if (target != null && state == "saved" && !previewOpen) preview()
                changed()
            } },
            { obj -> received { control(obj) } },
            { text -> received { transfer = text; refresh?.invoke() } }, if (usb) to else null)
        link = session
        session.run(to)
        changed()
    }

    private fun control(obj: JSONObject) {
        val cmd = obj.optString("type")
        val requested = obj.optString("capture")
        if (cmd == "disconnect") {
            if (state !in filming) disconnect()
            return
        }
        if (cmd == "identify") { identify?.invoke(); return }
        if (cmd == "camera" || cmd == "focus") {
            response = runCatching { remote(cmd, obj) }.getOrDefault("未能应用，请检查手机和所选参数")
            changed()
            return
        }
        if (cmd == "resumeCamera") {
            if (paired && paused && !scanning && state !in inFlight) resumeCamera()
            return
        }
        if (!requested.matches(idPattern)) return
        val owner = peer ?: return
        val at = obj.optLong("atNs")
        val received = obj.optLong("_receivedNs", SystemClock.elapsedRealtimeNanos())
        try {
            when (cmd) {
                "prepare" -> {
                    if (paused || cameraOpening || state in filming || (state in inFlight && id == requested) || library.find(requested) != null) {
                        link?.changed()
                        return
                    }
                    current = JSONObject().put("state", "preparing").put("capture", requested).put("prepareRxNs", received)
                    identity.remember(current, owner.pin)
                    previewOpen = false
                    viewConfig = null
                    monitor.reset()
                    link?.newCamera()
                    focusState = null
                    val settings = obj.getJSONObject("config")
                    settings.put("capture", requested).put("device", identity.device)
                    recorder?.prepare(settings)
                }
                "start" -> {
                    if (requested != id || state != "ready") { link?.changed(); return }
                    val now = SystemClock.elapsedRealtimeNanos()
                    require(at == 0L || at in (now - 2_000_000_000L)..(now + 30_000_000_000L))
                    val folder = library.start(id, owner.pin)
                    current = JSONObject(current.toString()).put("state", "starting").put("startRxNs", received)
                    identity.remember(current, owner.pin)
                    recorder?.start(id, folder, at, receivedNs = received)
                }
                "stop" -> {
                    if (requested != id) return
                    if (state == "recording" || state == "starting") {
                        if (current.optLong("stopRxNs") > 0L) return
                        current = JSONObject(current.toString()).put("stopRxNs", received)
                        recorder?.stop(id, at, receivedNs = received)
                    } else if (state == "preparing" || state == "ready") {
                        recorder?.cancel(id)
                        consume(JSONObject().put("capture", requested).put("state", "error")
                            .put("message", "收到停录指令时尚未开录，请检查连接后重新拍摄"))
                    }
                }
                "cancel" -> if (requested == id && state in setOf("preparing", "ready")) cancelPrepare()
            }
            changed()
        } catch (_: Exception) {
            if (state in filming) {
                recorder?.stop(id, 0L, "操作异常，正在保存已有录像")
            } else {
                recorder?.cancel(requested)
                consume(JSONObject().put("capture", requested).put("state", "error")
                    .put("message", "未能开始，请检查手机存储空间、拍摄参数和连接后重试"))
            }
        }
    }

    private fun remote(cmd: String, obj: JSONObject): String {
        if (!active || !paired || scanning) return "请先连接手机"
        if (cmd == "focus") {
            val stateNow = focusState ?: return "相机尚未就绪"
            val frame = FocusFrame(obj.getLong("session"), obj.getInt("rotation"))
            if (frame.session != stateNow.session || paused || cameraOpening || state in filming || state == "preparing")
                return "取景已改变或正在录像，请重新核对画面"
            if (obj.optBoolean("auto")) {
                if (!stateNow.canAuto) return "当前无法恢复自动对焦"
                recorder?.autoFocus(frame)
            } else {
                if (!stateNow.canTap) return "当前镜头不支持点按对焦"
                val x = obj.getDouble("x").toFloat()
                val y = obj.getDouble("y").toFloat()
                require(x in 0f..1f && y in 0f..1f)
                recorder?.focus(frame, x, y, obj.optBoolean("lock"),
                    obj.optString("crop").takeIf { it.isNotBlank() && it != "null" },
                    obj.optString("lens").takeIf { it.isNotBlank() && it != "null" }, obj.optBoolean("source"))
            }
            return "已请求对焦，请核对镜头回报"
        }
        val options = obj.getJSONObject("options")
        if (options.has("dim")) dim = options.getBoolean("dim")
        if (options.has("hidden") && !paused) hideLocal(options.getBoolean("hidden"))
        if (options.has("pause")) {
            if (state in inFlight) return "准备或录像中无法暂停相机"
            if (options.getBoolean("pause")) pauseCamera() else resumeCamera()
        }
        if (options.has("lens")) {
            if (state in inFlight || paused || cameraOpening) return "请在待机取景时调整参数"
            if (recorder?.canPreview(options) != true) return "该组合无法取景，请确认镜头、帧率和曝光设置"
            cameraOpening = true
            previewOpen = true
            focusState = null
            link?.newCamera()
            monitor.reset()
            recorder?.prepare(options.put("capture", "").put("device", identity.device).put("audio", false))
            return "正在应用取景参数，请核对设备回报"
        }
        return "已收到相机操作，请核对手机状态"
    }

    private fun cancelPrepare() {
        recorder?.cancel(id)
        hidden = false
        current = JSONObject().put("state", "idle").put("capture", "")
        peer?.let { identity.remember(current, it.pin) }
        previewOpen = false
        preview()
    }

    internal fun stopLocally() {
        if (state == "recording" || state == "starting")
            recorder?.stop(id, 0L, "手机端手动停止")
    }

    internal fun focus(view: FocusFrame, x: Float, y: Float, lock: Boolean) {
        val focus = focusState ?: return
        if (canFocus && focus.session == view.session && focus.canTap)
            recorder?.focus(view, x, y, lock)
    }

    internal fun autoFocus(view: FocusFrame) {
        val focus = focusState ?: return
        if (canFocus && focus.session == view.session && focus.canAuto)
            recorder?.autoFocus(view)
    }

    // A tap from the old screen must never release the camera of an incoming take.
    internal fun pauseCamera() {
        if (!active || scanning || paused || state in inFlight) return
        paused = true
        hidden = false
        previewOpen = false
        cameraOpening = false
        focusState = null
        link?.clearPreview()
        recorder?.pausePreview()
        changed()
    }

    internal fun resumeCamera() {
        if (!active || scanning || !paused || state in inFlight) return
        paused = false
        preview()
        changed()
    }

    internal fun hideLocal(hide: Boolean) {
        if (!active || paused || scanning) return
        hidden = hide
        changed()
    }

    internal fun brightness() {
        dim = !dim
        changed()
    }

    internal fun retry(id: String) {
        peer?.let {
            if (library.find(id)?.let { dir -> library.owned(dir, it.pin) } != true) {
                transfer = "请连接拍摄这段录像时使用的电脑，或导出到文件夹"
                changed()
                return
            }
            link?.retry(id, it.pin)
            transfer = "等待回传"
            changed()
        }
    }

    internal fun disconnect(forget: Boolean = false) {
        if (state in filming) return
        note = if (forget) "已取消配对" else "已断开"
        shutdown()
        if (forget) identity.forget()
    }

    private fun detach() {
        main.removeCallbacks(expireInvitation)
        invitation = null
        if (state in setOf("preparing", "ready")) {
            recorder?.cancel(id)
            val idle = JSONObject().put("state", "idle").put("capture", "")
            (peer ?: identity.load())?.let { identity.remember(idle, it.pin) }
        }
        val old = link
        monitor.reset()
        link = null
        old?.close()
        peer = null
        transfer = ""
    }

    private fun shutdown() {
        if (state in filming) {
            closing = true
            stopLocally()
            return
        }
        detach()
        generation++
        recorder?.close()
        recorder = null
        previewOpen = false
        cameraOpening = false
        paused = false
        previewFailed = false
        hidden = false
        dim = false
        focusState = null
        current = JSONObject().put("state", "idle").put("capture", "")
        scanner = null
        foreground = false
        lastNotice = ""
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
        refresh?.invoke()
    }

    override fun onTaskRemoved(rootIntent: Intent?) {
        if (state !in filming) shutdown()
    }

    override fun onDestroy() {
        if (foreground) {
            detach()
            recorder?.close()
        }
        images.shutdown()
        monitor.close()
        super.onDestroy()
    }
}
