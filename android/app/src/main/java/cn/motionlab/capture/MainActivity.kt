package cn.motionlab.capture

import android.Manifest
import android.app.Activity
import android.app.AlertDialog
import android.content.*
import android.content.pm.PackageManager.PERMISSION_GRANTED
import android.os.*
import android.view.*
import android.widget.*
import java.io.File
import java.text.SimpleDateFormat
import java.util.*
import kotlin.concurrent.thread

class MainActivity : Activity(), ServiceConnection {
    private var service: CaptureService? = null
    private lateinit var phone: PhoneView
    private var pendingExport: String? = null
    private var overlay: AlertDialog? = null
    private var launched = false
    private var usbRequested = false
    private var pendingScan = false
    private var visible = false
    private var identifyUntil = 0L
    private val handler = Handler(Looper.getMainLooper())
    private val periodic = object : Runnable {
        override fun run() {
            render()
            handler.postDelayed(this, 1_000)
        }
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_LONG).show()

    override fun onCreate(saved: Bundle?) {
        super.onCreate(saved)
        usbRequested = saved == null && UsbTestActivity.consume(intent)
        pendingExport = saved?.getString("export")
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        if (Build.VERSION.SDK_INT >= 30) {
            window.setDecorFitsSystemWindows(false)
        }
        phone = PhoneView(this)
        phone.main.setOnClickListener {
            val s = service ?: return@setOnClickListener
            when {
                s.state in filming -> s.stopLocally()
                s.joinNetwork != null -> {
                    if (WifiJoin.permitted(this)) s.acceptWifi()
                    else requestPermissions(WifiJoin.permissions(), 23)
                }
                s.scan -> s.disconnect()
                !s.active -> launch(false)
                !s.paired && s.state in setOf("ready", "preparing") -> s.disconnect()
                !s.paired -> launch(true)
                s.state in setOf("ready", "preparing") -> brightness()
                else -> library()
            }
        }
        phone.image.onPoint = { view, x, y, lock -> service?.focus(view, x, y, lock) }
        phone.autoFocus.setOnClickListener { phone.image.current?.let { service?.autoFocus(it) } }
        phone.onCameraAction = { action ->
            when (action) {
                "pause" -> service?.pauseCamera()
                "resume" -> service?.resumeCamera()
                "hide" -> service?.hideLocal(true)
                "show" -> service?.hideLocal(false)
            }
        }
        phone.menu.setOnClickListener { menu() }
        setContentView(phone)
        // PhoneWindow.getInsetsController() needs the decor installed by setContentView.
        if (Build.VERSION.SDK_INT >= 30) {
            val lightBars = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or
                WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
            window.insetsController?.setSystemBarsAppearance(lightBars, lightBars)
        }
        bindService(Intent(this, CaptureService::class.java), this, Context.BIND_AUTO_CREATE)
    }

    private fun brightness() {
        service?.brightness()
    }

    private fun menu() {
        val s = service ?: return
        if (s.state in filming) { brightness(); return }
        val actions = linkedMapOf<String, () -> Unit>()
        val preparing = s.state == "ready" || s.state == "preparing"
        if (!preparing || !s.paired)
            actions[if (window.attributes.screenBrightness == 0.15f) "恢复亮度" else "调暗屏幕"] = ::brightness
        if (!s.paired || preparing) actions["手机原片"] = ::library
        if (!preparing && !s.scan) actions["重新扫码"] = {
            s.declineWifi("已取消加入网络")
            launch(true)
        }
        if (!s.mic && !preparing)
            actions["允许电脑开启录音"] = { requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 22) }
        if (s.active && !s.scan) actions["断开连接"] = { s.disconnect() }
        if (s.remembered) actions["取消与这台电脑的配对"] = {
            overlay = AlertDialog.Builder(this).setTitle("取消配对？")
                .setMessage("手机原片保留，下次连接需要重新扫码。")
                .setNegativeButton("保留配对", null)
                .setPositiveButton("取消配对") { _, _ -> s.disconnect(forget = true) }.show()
        }
        val entries = actions.keys.toTypedArray()
        val info = TextView(this).apply {
            val d = resources.displayMetrics.density
            setPadding((24*d).toInt(), (20*d).toInt(), (22*d).toInt(), (12*d).toInt())
            text = "${getString(R.string.brand)}   ${BuildConfig.VERSION_NAME}\n${Build.MODEL} · ${s.library.device.take(4).uppercase()}    可用 %.1f GB".format(filesDir.usableSpace/1e9)
            textSize = 16f
        }
        overlay = AlertDialog.Builder(this).setCustomTitle(info)
            .setItems(entries) { _, i ->
                if (s.state !in filming) actions[entries[i]]?.invoke()
            }.setNegativeButton("关闭", null).show()
    }

    private fun render() {
        val s = service ?: return
        val desired = if (s.dim) 0.15f else -1f
        if (window.attributes.screenBrightness != desired)
            window.attributes = window.attributes.apply { screenBrightness = desired }
        phone.image.scaleX = if (s.mirror) -1f else 1f
        if (s.state in filming && overlay?.isShowing == true) overlay?.dismiss()
        phone.display(PhoneStatus("${Build.MODEL} · ${s.library.device.take(4).uppercase()}",
            s.status, s.note, s.transfer, filesDir.usableSpace, s.active, s.scan, s.paired,
            SystemClock.elapsedRealtime() < identifyUntil, window.attributes.screenBrightness == 0.15f,
            s.paused, s.hidden, s.cameraOpening, s.focusState, s.resumedPreview, s.previewFailed, s.joinNetwork, s.usbTest))
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        if (UsbTestActivity.consume(intent)) {
            usbRequested = true
            service?.let { requestUsb(it) }
        }
    }

    private fun requestUsb(s: CaptureService) {
        usbRequested = false
        val issue = s.usbIssue()
        if (issue != null) return toast(issue)
        if (checkSelfPermission(Manifest.permission.CAMERA) != PERMISSION_GRANTED)
            return toast("请先正常打开 MotionLab 并授权相机")
        try {
            startForegroundService(Intent(this, CaptureService::class.java).setAction(UsbTestActivity.ACTION))
        } catch (_: RuntimeException) {
            toast("无法启动 USB 测试，请保持应用在前台")
        }
    }

    private fun launch(scan: Boolean) {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PERMISSION_GRANTED) {
            pendingScan = scan
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 21)
            return
        }
        startForegroundService(Intent(this, CaptureService::class.java)
            .setAction(if (scan) "scan" else "connect"))
    }

    override fun onRequestPermissionsResult(request: Int, permissions: Array<out String>, grants: IntArray) {
        super.onRequestPermissionsResult(request, permissions, grants)
        if (request == 23) {
            if (WifiJoin.permitted(this)) service?.acceptWifi()
            else service?.declineWifi("未获得联网权限。可手动连接同一网络，改扫普通配对码。")
            return
        }
        if (grants.firstOrNull() != PERMISSION_GRANTED) {
            if (request == 21) toast("请允许使用相机，然后点「连接电脑」重试。")
            else if (request == 22) toast("未授权麦克风，仍可录制无声视频。")
            return
        }
        if (request == 21) launch(pendingScan)
        if (request == 22 && service?.active == true) launch(false)
    }

    override fun onServiceConnected(name: ComponentName, binder: IBinder) {
        val s = (binder as CaptureService.LocalBinder).service
        service = s
        s.refresh = ::render
        if (visible) s.frame = phone.image::showFrame
        s.identify = {
            identifyUntil = SystemClock.elapsedRealtime() + 3_000
            render()
            handler.postDelayed(::render, 3_000)
        }
        render()
        if (usbRequested) requestUsb(s)
        else if (!launched && !s.active && pendingExport == null) launch(false)
        launched = true
    }

    override fun onServiceDisconnected(name: ComponentName) { service = null }

    override fun onStart() {
        super.onStart()
        visible = true
        service?.frame = phone.image::showFrame
    }

    override fun onStop() {
        visible = false
        service?.frame = null
        super.onStop()
    }

    override fun onResume() {
        super.onResume()
        handler.post(periodic)
    }
    override fun onPause() {
        handler.removeCallbacks(periodic)
        super.onPause()
    }

    override fun onDestroy() {
        overlay?.dismiss()
        handler.removeCallbacksAndMessages(null)
        service?.apply { refresh = null; frame = null; identify = null }
        unbindService(this)
        super.onDestroy()
    }

    private fun library() {
        val s = service ?: return
        val rows = s.library.all()
        if (rows.isEmpty()) { toast("手机上还没有采集记录"); return }
        val date = SimpleDateFormat("MM-dd HH:mm:ss", Locale.CHINA)
        val entries = rows.map { dir ->
            val state = when {
                !s.library.complete(dir) -> "未完整保存"
                s.library.received(dir) -> "电脑已接收"
                else -> "待回传"
            }
            "${date.format(Date(File(dir, ".owner").lastModified()))}  ${dir.name.take(6)}  $state"
        }
        overlay = AlertDialog.Builder(this).setTitle("手机原片").setItems(entries.toTypedArray()) { _, i ->
            val dir = rows[i]
            val actions = mutableListOf("导出到文件夹")
            if (s.library.complete(dir) && s.paired) actions.add("重新回传")
            if (s.library.received(dir)) actions.add("删除手机副本")
            overlay = AlertDialog.Builder(this).setTitle(entries[i]).setItems(actions.toTypedArray()) { _, n ->
                when (actions[n]) {
                    "重新回传" -> s.retry(dir.name)
                    "删除手机副本" -> remove(dir)
                    else -> {
                        pendingExport = dir.name
                        startActivityForResult(Intent(Intent.ACTION_OPEN_DOCUMENT_TREE), 31)
                    }
                }
            }.show()
        }.setNegativeButton("关闭", null).show()
    }

    private fun remove(dir: File) {
        val s = service ?: return
        if (s.active) { toast("请先断开电脑连接，再清理已回传的手机副本。"); return }
        overlay = AlertDialog.Builder(this).setTitle("删除这份手机副本？")
            .setMessage("电脑已接收。请先确认项目中的原片可以播放。删除手机副本后无法恢复。")
            .setNegativeButton("取消", null).setPositiveButton("删除") { _, _ ->
                if (!s.active && s.library.received(dir) && s.library.find(dir.name) == dir) {
                    val permitted = items + listOf(".owner", ".received", "manifest.json")
                    val files = dir.listFiles().orEmpty()
                    val safe = files.all { it.name in permitted && it.isFile }
                    val ok = safe && files.all { it.delete() } && dir.delete()
                    toast(if (ok) "手机副本已删除" else "文件发生变动，未能完成清理。")
                }
            }.show()
    }

    override fun onSaveInstanceState(out: Bundle) {
        out.putString("export", pendingExport)
        super.onSaveInstanceState(out)
    }

    @Deprecated("System document picker")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != 31) return
        val name = pendingExport ?: return
        pendingExport = null
        val tree = data?.data ?: return
        val s = service ?: return
        val dir = s.library.find(name) ?: return
        if (s.state in filming || resultCode != RESULT_OK) return
        thread(name = "phone-export") {
            val ok = runCatching { export(contentResolver, tree, s.library, dir) }.isSuccess
            runOnUiThread { toast(if (ok) "已导出到以采集编号命名的文件夹" else "导出未完成，手机原片仍保留。") }
        }
    }
}
