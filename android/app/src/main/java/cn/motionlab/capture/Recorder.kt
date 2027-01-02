package cn.motionlab.capture

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Rect
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics as CC
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata as CM
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CaptureRequest as Q
import android.hardware.camera2.CaptureResult as R
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaFormat
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.os.PowerManager
import android.os.SystemClock
import android.util.Size
import android.view.OrientationEventListener
import android.view.Surface
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicLong

/**
 * All mutable recorder state is owned by one looper. No Activity surface, network
 * connection, preview consumer or phone display is necessary to finish a take.
 */
internal class Recorder(
    private val context: Context,
    private val onState: (JSONObject) -> Unit,
    private val previewWanted: () -> Boolean,
    private val bitmapWanted: () -> Boolean,
    private val onPreview: (PreviewSample, Boolean) -> Unit,
    private val onBitmap: (Bitmap, FocusFrame, PreviewStats) -> Unit,
    private val onFile: (String, File, File) -> Unit,
    private val onFocus: (FocusState) -> Unit,
    private val sourceLink: () -> Link?
) : AutoCloseable {
    private companion object { val sessions = AtomicLong() }
    private val manager = checkNotNull(context.getSystemService(CameraManager::class.java))
    private val power = checkNotNull(context.getSystemService(PowerManager::class.java))
    private val profiles by lazy { cameraProfiles(manager) }
    private val worker = HandlerThread("motionlab-camera").apply { start() }
    private val handler = Handler(worker.looper)
    private val previewWorker = HandlerThread("motionlab-preview").apply { start() }
    private val executor = Executor { command -> handler.post(command) }
    private var active: Take? = null
    @Volatile var previewStats: PreviewStats? = null
        private set
    private var heldPoint: FocusTarget? = null
    private var closing = false
    @Volatile private var deviceOrientation = 0
    private val orientation = object : OrientationEventListener(context) {
        override fun onOrientationChanged(angle: Int) {
            if (angle >= 0 && (angle + 25) % 90 <= 50)
                deviceOrientation = ((angle + 45) / 90 * 90) % 360
        }
    }.apply { if (canDetectOrientation()) enable() }

    fun capabilities() = JSONObject().put("caps", JSONArray(profiles.map { it.describe() }))
    fun controls() = JSONObject().apply {
        for ((lens, modes) in profiles.groupBy { it.lens }) {
            runCatching { lensControls(modes) }.getOrNull()?.let { put(lens, it) }
        }
    }

    private fun selected(config: JSONObject) = runCatching {
        profiles.firstOrNull { it.matches(config) }?.forCodec(config.optString("codec", "avc"))
            ?.takeIf { it.accepts(config) }
    }.getOrNull()

    fun canPreview(settings: JSONObject) = selected(settings)?.preview != null

    fun prepare(settings: JSONObject) {
        // Do not keep the transport object or any credentials in the media sidecar.
        val keys = arrayOf("capture", "device", "width", "height", "lens", "fps",
            "lockFocus", "lockExposure", "audio", "stabilize") + controlKeys
        val config = JSONObject(settings, keys)
        handler.post {
            if (closing || active?.busy == true) return@post
            val capture = config.optString("capture")
            val selected = selected(config)
            // The service normally selects a 30 fps viewfinder. If that mode cannot
            // preview, use a previewable mode on this lens for idle/scanning only.
            val profile = if (capture.isEmpty() && selected != null && selected.preview == null && controlKeys.none(config::has))
                profiles.firstOrNull { it.lens == selected.lens && it.preview != null }?.forCodec("avc") ?: selected
            else selected
            active?.release()
            if (profile == null) {
                onState(JSONObject().put("state", "error").put("capture", capture)
                    .put("message", "无法使用所选镜头和录像规格，请重新选择。"))
                return@post
            }
            active = Take(profile, config)
            active!!.open()
        }
    }

    fun start(take: String, dir: File, atNs: Long = 0L, receivedNs: Long = 0L) {
        handler.post { active?.takeIf { it.id == take && take.isNotEmpty() }?.start(dir, atNs, receivedNs) }
    }

    fun stop(take: String, atNs: Long = 0L, reason: String = "", receivedNs: Long = 0L) {
        handler.post { active?.takeIf { it.id == take && take.isNotEmpty() }?.stop(atNs, reason, receivedNs) }
    }

    fun cancel(take: String) {
        handler.post {
            active?.takeIf { it.id == take && !it.busy }?.apply {
                release()
                publish("idle")
            }
        }
    }

    fun scanZoom(enlarge: Boolean) {
        handler.post { active?.setScanZoom(enlarge) }
    }

    fun pausePreview() {
        handler.post { active?.takeIf { it.id.isEmpty() }?.release() }
    }

    fun focus(frame: FocusFrame, x: Float, y: Float, lock: Boolean, crop: String? = null, lens: String? = null,
              fromVideo: Boolean = false) {
        handler.post { active?.focusAt(frame, x, y, lock, crop, lens, fromVideo) }
    }

    fun autoFocus(frame: FocusFrame) {
        handler.post { active?.returnToAuto(frame) }
    }

    override fun close() {
        handler.post {
            if (closing) return@post
            closing = true
            if (active?.busy == true) active?.stop(0, "手机采集服务结束")
            else {
                active?.release()
                quit()
            }
        }
    }

    private fun quit() {
        orientation.disable()
        worker.quitSafely()
        previewWorker.quitSafely()
    }

    private inner class Take(
        val profile: CameraProfile,
        val requested: JSONObject,
        @Volatile private var protect: Boolean = false
    ) {
        val id = requested.optString("capture")
        private var state = "preparing"
        val busy get() = state in listOf("starting", "recording", "stopping")
        private val previewOnly = id.isEmpty()
        private var camera: CameraDevice? = null
        private var session: CameraCaptureSession? = null
        private var codec: MediaCodec? = null
        private var input: Surface? = null
        private var preview: CameraPreview? = null
        private var format: MediaFormat? = null
        private var clip: Clip? = null
        private var microphone: Microphone? = null
        private var audioFailed = false
        private var stopReason = ""
        private var submittedNs = 0L
        private var startTargetNs = 0L
        private var startRxNs = 0L
        private var stopRxNs = 0L
        private var firstProbeUs = 0L
        private var lastOutputMs = 0L
        private var probeCount = 0
        private var probeRate = 0.0
        private var sawKey = false
        private var applied = false
        private val optics = CameraEvidence(profile.lens, profile.characteristics)
        private val serial = sessions.incrementAndGet()
        private val stats = PreviewStats(serial)
        private val evidence = PreviewEvidence(serial, profile.lens, profile.realtime, requested)
        private val share = requested.optString("previewCodec") == "source" && !previewOnly
        private var sequence = 0L
        private val wantWB = requested.optBoolean("lockWhiteBalance")
        private var lostWB = false
        private val af = FocusRun()
        private val modes = profile.afModes
        private val continuous = when {
            previewOnly && Q.CONTROL_AF_MODE_CONTINUOUS_PICTURE in modes -> Q.CONTROL_AF_MODE_CONTINUOUS_PICTURE
            Q.CONTROL_AF_MODE_CONTINUOUS_VIDEO in modes -> Q.CONTROL_AF_MODE_CONTINUOUS_VIDEO
            Q.CONTROL_AF_MODE_CONTINUOUS_PICTURE in modes -> Q.CONTROL_AF_MODE_CONTINUOUS_PICTURE
            else -> null
        }
        private val supportsPoint = profile.lockFocus && continuous != null && Q.CONTROL_AF_MODE_AUTO in modes &&
            (profile.characteristics[CC.CONTROL_MAX_REGIONS_AF] ?: 0) > 0
        private val editable get() = state == "idle" || state == "ready"
        private var focusMessage = ""
        private var pendingAuto = false
        private var focusTimer: Runnable? = null
        private var lostFocus = false
        private var lostExposure = false
        private var physicalAtFocus: String? = null
        private var lastResult: TotalCaptureResult? = null
        private val times = SampleTimes(profile.realtime)
        private val recentSensors = ArrayDeque<JSONObject>()
        private val wantAudio = requested.optBoolean("audio")
        private val wantFocus = requested.optBoolean("lockFocus")
        private val wantAE = requested.optBoolean("lockExposure")
        private val wantStabilization = requested.optBoolean("stabilize")
        private var audioOk = wantAudio && context.checkSelfPermission(
            Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        private var failedCaptures = 0
        private val exposureLocked get() = lastResult?.let {
            it[R.CONTROL_AE_LOCK] == true && it[R.CONTROL_AE_MODE] != R.CONTROL_AE_MODE_OFF &&
                (it[R.CONTROL_AE_STATE] ?: R.CONTROL_AE_STATE_LOCKED) == R.CONTROL_AE_STATE_LOCKED
        } == true
        private val whiteLocked get() = lastResult?.get(R.CONTROL_AWB_LOCK) == true
        private val locksReady get() = !pendingAuto && af.ready(wantFocus, wantAE, exposureLocked) && (!wantWB || whiteLocked)

        private fun rotation(): Int {
            if (requested.has("rotation")) return requested.getInt("rotation")
            val cc = profile.characteristics
            val sensor = cc[CC.SENSOR_ORIENTATION] ?: 0
            val sign = if (cc[CC.LENS_FACING] == CC.LENS_FACING_FRONT) -1 else 1
            return (sensor + sign * deviceOrientation + 360) % 360
        }

        private fun actual(): JSONObject {
            val result = lastResult
            val p = preview
            val encoded = format?.let { Size(it.getInteger(MediaFormat.KEY_WIDTH), it.getInteger(MediaFormat.KEY_HEIGHT)) }
                ?: profile.size
            return profile.describe()
                .put("width", encoded.width)
                .put("height", encoded.height)
                .put("rotation", clip?.rotation ?: rotation())
                .put("measuredFps", if (times.count > 1) times.frameRate else probeRate)
                .put("lockFocus", af.confirmed).put("focusState", if (pendingAuto) "seeking" else af.state)
                .put("focusSource", af.source)
                .put("focusRegion", af.area?.region?.rect?.flattenToString()).put("focusLockLost", lostFocus)
                .put("lockExposure", exposureLocked).put("exposureLockLost", lostExposure)
                .put("stabilize", result?.get(R.CONTROL_VIDEO_STABILIZATION_MODE) ==
                    R.CONTROL_VIDEO_STABILIZATION_MODE_ON)
                .put("opticalStabilization", result?.get(R.LENS_OPTICAL_STABILIZATION_MODE))
                .put("exposureNs", result?.get(R.SENSOR_EXPOSURE_TIME))
                .put("ev", result?.get(R.CONTROL_AE_EXPOSURE_COMPENSATION))
                .put("awb", result?.get(R.CONTROL_AWB_MODE))
                .put("lockWhiteBalance", whiteLocked).put("whiteBalanceLockLost", lostWB)
                .put("zoom", if (Build.VERSION.SDK_INT >= 30) result?.get(R.CONTROL_ZOOM_RATIO) else null)
                .put("codec", profile.codec).put("mirror", requested.optBoolean("mirror"))
                .put("iso", result?.get(R.SENSOR_SENSITIVITY))
                .put("focalLength", result?.get(R.LENS_FOCAL_LENGTH))
                .put("physicalLens", result?.get(R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID))
                .put("audio", audioOk && !audioFailed)
                .put("previewWidth", p?.size?.width ?: 0).put("previewHeight", p?.size?.height ?: 0)
                .put("previewAspectMatches", p?.size?.sameAspect(encoded))
                .put("previewGeometry", if (p == null) "none" else "shared_request_unverified_crop")
                .put("failedCaptures", failedCaptures)
                .put("earlyKeyframes", times.earlyKeys).put("lastEarlyKeyNs", times.lastEarlyNs)
                .put("keyRetrySensorNs", times.retryAtSensorNs)
                .put("sensorTimeSource", if (profile.realtime) "realtime" else "unknown")
                .put("sensorBounds", profile.characteristics[CC.SENSOR_INFO_ACTIVE_ARRAY_SIZE]?.flattenToString())
                .put("encoder", profile.encoder).put("targetBitrate", profile.bitrate)
                .put("optics", optics.json(lastResult))
        }

        fun publish(newState: String, reason: String = "") {
            val changed = state != newState
            state = newState
            if (changed) showFocus()
            val config = actual()
            val warnings = buildList {
                if (reason.isNotBlank()) add(reason)
                if (newState in listOf("ready", "starting", "recording", "saved")) {
                    if (wantAudio && !config.getBoolean("audio")) add("未能录音，视频仍保留")
                    if (lostExposure) add("录制期间曝光锁定曾中断")
                    else if (wantAE && !config.getBoolean("lockExposure")) add("未确认曝光锁定")
                    if (lostFocus) add("录制期间对焦锁定曾中断")
                    else if (wantFocus && !af.confirmed) add("未确认对焦锁定")
                    if (lostWB) add("录制期间白平衡锁定曾中断")
                    else if (wantWB && !whiteLocked) add("未确认白平衡锁定")
                    if (wantStabilization && !config.getBoolean("stabilize")) add("未确认电子防抖")
                    if (preview == null && newState != "saved") add("当前规格仅录制，无实时预览")
                }
            }
            onState(JSONObject().put("state", state).put("capture", id)
                .put("config", config).put("message", warnings.joinToString("。"))
                .put("startRxNs", startRxNs).put("stopRxNs", stopRxNs)
                .put("frames", times.count).put("firstNs", times.firstNs).put("lastNs", times.lastNs))
        }

        private fun safely(work: () -> Unit) {
            if (active !== this) return
            try {
                work()
            } catch (e: Exception) {
                val message = when (e) {
                    is SecurityException -> "请允许采集端使用相机，并保持在前台"
                    is CameraAccessException -> "相机不可用，请关闭其他相机应用后再试"
                    is IOException -> "写入失败，请检查手机存储空间"
                    else -> "未能完成拍摄，请检查镜头、帧率和可用存储空间"
                }
                fail(message)
            }
        }

        private fun later(ms: Long, action: () -> Unit) {
            handler.postDelayed({ safely(action) }, ms)
        }

        private fun fail(message: String) {
            if (active !== this) return
            if (clip != null) {
                stopReason = message
                finish()
            } else {
                publish("error", message)
                release()
            }
        }

        // A retry owns a fresh set of callbacks. Old callbacks and timeouts cannot
        // release the replacement. Neither ready nor filming may renegotiate streams.
        private fun retry(next: CameraProfile?, message: String) {
            if (active !== this) return
            if (!closing && state == "preparing" && next != null) {
                release()
                active = Take(next, requested, protect)
                active!!.open()
            } else fail(message)
        }

        private fun retryPreview(message: String) =
            retry(profile.alternatePreview(previewOnly), message)

        private fun preferRecording(message: String) {
            if (!previewOnly && !protect && !share && state == "preparing") {
                protect = true
                retry(profile, message)
            } else retryPreview(message)
        }

        @SuppressLint("MissingPermission")
        fun open() = safely {
            previewStats = stats
            if (!previewOnly) publish("preparing")
            manager.openCamera(profile.lens, executor, object : CameraDevice.StateCallback() {
                override fun onOpened(device: CameraDevice) {
                    if (active !== this@Take) device.close() else safely { configure(device) }
                }
                override fun onDisconnected(device: CameraDevice) {
                    device.close()
                    fail("相机已断开，请在手机检查相机状态")
                }
                override fun onError(device: CameraDevice, error: Int) {
                    device.close()
                    fail("相机启动或运行失败（$error），请关闭其他相机应用后重试")
                }
            })
            if (!previewOnly) later(8_000) {
                if (state == "preparing") preferRecording("未获得稳定录像画面，请尝试较低帧率")
            }
        }

        private fun configure(device: CameraDevice) {
            camera = device
            val outputs = mutableListOf<OutputConfiguration>()
            if (!previewOnly) {
                try {
                    outputs.add(configureEncoder())
                } catch (error: Exception) {
                    if (error !is IOException && error !is IllegalArgumentException &&
                        error !is IllegalStateException) throw error
                    return retry(profile.alternateEncoder(), "无法启用录像编码器，请降低分辨率或帧率")
                }
            }
            val size = profile.preview
            if (size != null) {
                try {
                    val stream = CameraPreview(size, profile.fps, Handler(previewWorker.looper),
                        { FocusFrame(serial, rotation()) }, previewWanted, bitmapWanted, evidence,
                        stats, onPreview, onBitmap) { protect }
                    preview = stream
                    outputs.add(OutputConfiguration(stream.surface))
                } catch (_: RuntimeException) {
                    return retryPreview("当前镜头无法预览，请尝试其他录像规格")
                }
            } else if (previewOnly) {
                fail("当前镜头无法预览，请尝试其他镜头")
                return
            }
            val setup = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs,
                executor, object : CameraCaptureSession.StateCallback() {
                    override fun onConfigured(configured: CameraCaptureSession) {
                        if (active !== this@Take) configured.close() else safely {
                            session = configured
                            try {
                                repeatingId = configured.setRepeatingRequest(request(), results, handler)
                            } catch (_: IllegalArgumentException) {
                                return@safely retryPreview("无法同时使用所选录像参数，请调整后重试")
                            }
                            if (previewOnly) publish("idle")
                        }
                    }
                    override fun onConfigureFailed(configured: CameraCaptureSession) {
                        configured.close()
                        if (active === this@Take) retryPreview("镜头不支持所选录像规格，请调整后重试")
                    }
                })
            try {
                setup.sessionParameters = request()
                device.createCaptureSession(setup)
            } catch (_: IllegalArgumentException) {
                retryPreview("无法组合所选镜头与帧率，请调整录像规格")
            }
        }

        private fun configureEncoder(): OutputConfiguration {
            val encoder = MediaCodec.createByCodecName(profile.encoder)
            codec = encoder
            val media = MediaFormat.createVideoFormat("video/${profile.codec}",
                profile.size.width, profile.size.height)
            media.setInteger(MediaFormat.KEY_COLOR_FORMAT,
                MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            media.setInteger(MediaFormat.KEY_BIT_RATE, profile.bitrate)
            media.setInteger(MediaFormat.KEY_FRAME_RATE, profile.fps)
            media.setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
            media.setInteger(MediaFormat.KEY_MAX_B_FRAMES, 0)
            encoder.setCallback(videoCallback, handler)
            encoder.configure(media, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
            val surface = encoder.createInputSurface()
            input = surface
            val output = OutputConfiguration(surface)
            if (Build.VERSION.SDK_INT >= 33) {
                output.timestampBase = OutputConfiguration.TIMESTAMP_BASE_SENSOR
            }
            encoder.start()
            return output
        }

        // Scan requests are confined to a preview-only session. Preparing a take creates
        // a fresh session with the device's normal field of view.
        fun setScanZoom(enlarge: Boolean) {
            if (!previewOnly || Build.VERSION.SDK_INT < 30) return
            val current = session ?: return
            runCatching {
                val range = profile.characteristics[CC.CONTROL_ZOOM_RATIO_RANGE] ?: return
                if (range.upper <= 1f || !range.contains(1f)) return
                val zoom = if (enlarge) minOf(2f, range.upper) else 1f
                repeatingId = current.setRepeatingRequest(request(zoom = zoom), results, handler)
            }.onFailure {
                if (!enlarge) {
                    // Restore the unmodified preview if the device rejects an explicit ratio.
                    safely { repeatingId = current.setRepeatingRequest(request(), results, handler) }
                }
            }
        }

        private fun focusMap(fromVideo: Boolean = false): FocusMap? = runCatching {
            val result = lastResult ?: return null
            val cc = profile.characteristics
            if (Build.VERSION.SDK_INT >= 30 && (result[R.CONTROL_ZOOM_RATIO] ?: 1f) !=
                requested.optDouble("zoom", 1.0).toFloat()) return null
            if (Build.VERSION.SDK_INT >= 31 && (result[R.SCALER_ROTATE_AND_CROP] ?: 0) !=
                R.SCALER_ROTATE_AND_CROP_NONE) return null
            val rawSpace = cc[CC.DISTORTION_CORRECTION_AVAILABLE_MODES]?.any {
                it != CM.DISTORTION_CORRECTION_MODE_OFF
            } == true && result[R.DISTORTION_CORRECTION_MODE] == R.DISTORTION_CORRECTION_MODE_OFF
            val array = if (rawSpace) cc[CC.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE]
                else cc[CC.SENSOR_INFO_ACTIVE_ARRAY_SIZE]
            val bounds = array?.let { Rect(0, 0, it.width(), it.height()) } ?: return null
            val viewSize = if (fromVideo) profile.size else preview?.size ?: profile.size
            FocusMap(bounds, result[R.SCALER_CROP_REGION], viewSize, profile.size)
        }.getOrNull()

        private fun showFocus(hint: String = focusMessage) {
            if (active !== this) return
            val point = supportsPoint && preview != null
            val status = when {
                !point && af.state == "auto" -> "unsupported"
                pendingAuto -> "seeking"
                else -> af.state
            }
            val text = hint.ifBlank {
                when (status) {
                    "seeking" -> "正在对焦"
                    "locked" -> "对焦已锁定"
                    "focused" -> "已对焦"
                    "failed" -> "未能合焦，请重新点按"
                    "unsupported" -> if (profile.characteristics[CC.LENS_INFO_MINIMUM_FOCUS_DISTANCE] == 0f)
                        "固定焦点镜头" else "当前镜头不支持点按对焦"
                    else -> "自动对焦"
                }
            }
            runCatching {
                onFocus(FocusState(serial, status, text, editable && point && lastResult != null,
                    editable && af.engaged && continuous != null, af.area?.raw))
            }
        }

        private fun focusChanged() {
            showFocus()
            if (state == "ready" || state == "recording") publish(state)
        }

        fun focusAt(frame: FocusFrame, x: Float, y: Float, lock: Boolean, crop: String?, lens: String?,
                    fromVideo: Boolean) {
            if (serial != frame.session || !editable || !supportsPoint || preview == null) return
            if (x !in 0f..1f || y !in 0f..1f) return
            val map = focusMap(fromVideo) ?: return showFocus("取景正在调整，请稍后再点")
            val physical = lastResult?.get(R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
            if ((lens != null && physical != lens) || (crop != null &&
                    crop != lastResult?.get(R.SCALER_CROP_REGION)?.flattenToString()))
                return showFocus("焦段或取景范围已改变，请重新点按")
            val target = map.target(profile.lens, physical, frame.raw(x, y))
            val area = (if (fromVideo) focusMap() else map)?.area(target)
                ?: return showFocus("该位置超出录像范围，请靠近画面中央")
            heldPoint = if (lock) target else null
            beginFocus(area, lock || wantFocus)
        }

        fun returnToAuto(frame: FocusFrame) {
            if (serial == frame.session && editable && continuous != null) resetFocus()
        }

        private fun cancelFocusTimer() {
            focusTimer?.let { handler.removeCallbacks(it) }
            focusTimer = null
        }

        private fun afterFocus(ms: Long, action: () -> Unit) {
            cancelFocusTimer()
            val token = af.generation
            val timer = Runnable {
                if (active === this && token == af.generation && !busy) action()
            }
            focusTimer = timer
            handler.postDelayed(timer, ms)
        }

        // A touch operation must not tear down the session, change AE or replace outputs.
        private fun resetFocus(error: String = "") {
            cancelFocusTimer()
            heldPoint = null
            val current = session ?: return
            runCatching { current.capture(request(Q.CONTROL_AF_TRIGGER_CANCEL), results, handler) }
            af.reset(error.isNotEmpty())
            focusMessage = error
            pendingAuto = error.isEmpty()
            runCatching {
                repeatingId = current.setRepeatingRequest(request(), results, handler)
            }.onFailure {
                pendingAuto = false
                af.reset(true)
                focusMessage = "未能恢复自动对焦，请重新准备"
            }
            if (pendingAuto) afterFocus(2000) {
                pendingAuto = false
                af.reset(true)
                focusMessage = "未确认自动对焦，请重新准备"
                focusChanged()
            }
            focusChanged()
        }

        private fun beginFocus(area: FocusArea?, hold: Boolean) {
            val current = session ?: return
            if (af.engaged) runCatching {
                current.capture(request(Q.CONTROL_AF_TRIGGER_CANCEL), results, handler)
            }
            pendingAuto = false
            focusMessage = ""
            physicalAtFocus = lastResult?.get(R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
            af.begin(area, hold)
            try {
                repeatingId = current.setRepeatingRequest(request(), results, handler)
                current.capture(request(Q.CONTROL_AF_TRIGGER_START), results, handler)
            } catch (_: Exception) {
                return resetFocus("镜头未接受对焦请求，请重试")
            }
            afterFocus(2500) { resetFocus("对焦超时，请改善照明后重试") }
            focusChanged()
        }

        private fun prepareFocus() {
            val target = heldPoint
            if (target != null) {
                val physical = lastResult?.get(R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
                val area = if (supportsPoint && target.lens == profile.lens && physical == target.physical)
                    focusMap()?.area(target) else null
                if (area != null) return beginFocus(area, true)
                heldPoint = null
                return resetFocus("镜头或取景已改变，请重新长按锁定")
            }
            if (wantFocus && profile.lockFocus) beginFocus(null, true)
            else showFocus()
        }

        private fun focusResult(request: Q, result: TotalCaptureResult) {
            if (request.tag != af.generation) return
            val value = result[R.CONTROL_AF_STATE]
            if (pendingAuto && result[R.CONTROL_AF_MODE] == continuous &&
                value != R.CONTROL_AF_STATE_FOCUSED_LOCKED && value != R.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED) {
                cancelFocusTimer()
                pendingAuto = false
                if (wantFocus) focusMessage = if (supportsPoint) "已恢复自动对焦，长按重新锁定后再开录"
                    else "已恢复自动对焦，请在电脑重新准备"
                focusChanged()
            }
            if (!af.engaged) return
            val physical = result[R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID]
            val changedLens = physicalAtFocus != null && physical != null && physicalAtFocus != physical
            val observed = if (changedLens) R.CONTROL_AF_STATE_NOT_FOCUSED_LOCKED else value
            if (!af.observe(request.tag, result.frameNumber, request[Q.CONTROL_AF_TRIGGER], observed)) return
            cancelFocusTimer()
            when (af.state) {
                "failed" -> {
                    if (!busy) return resetFocus(if (changedLens) "镜头已切换，请重新长按锁定" else "未确认合焦，请重试")
                    lostFocus = true
                    focusMessage = "录像中对焦锁定中断"
                }
                "focused" -> afterFocus(3000) { if (editable) resetFocus() }
            }
            focusChanged()
        }

        private fun request(trigger: Int = Q.CONTROL_AF_TRIGGER_IDLE, zoom: Float? = null): Q {
            val builder = checkNotNull(camera).createCaptureRequest(
                if (previewOnly) CameraDevice.TEMPLATE_PREVIEW else CameraDevice.TEMPLATE_RECORD)
            input?.let { builder.addTarget(it) }
            preview?.let { builder.addTarget(it.surface) }
            val cc = profile.characteristics
            profile.applyControls(builder, requested, applied)
            if (previewOnly && zoom != null && Build.VERSION.SDK_INT >= 30) builder.set(Q.CONTROL_ZOOM_RATIO, zoom)
            builder.set(Q.CONTROL_AE_TARGET_FPS_RANGE, profile.rate)
            if (profile.lockExposure) builder.set(Q.CONTROL_AE_LOCK, applied && wantAE)
            val mode = if (af.engaged && Q.CONTROL_AF_MODE_AUTO in modes) Q.CONTROL_AF_MODE_AUTO else continuous
            if (mode != null) builder.set(Q.CONTROL_AF_MODE, mode)
            builder.setTag(af.generation)
            af.area?.let { builder.set(Q.CONTROL_AF_REGIONS, arrayOf(it.region)) }
            if (trigger != Q.CONTROL_AF_TRIGGER_IDLE) builder.set(Q.CONTROL_AF_TRIGGER, trigger)
            if (profile.stabilize) builder.set(Q.CONTROL_VIDEO_STABILIZATION_MODE,
                if (wantStabilization) Q.CONTROL_VIDEO_STABILIZATION_MODE_ON
                else Q.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
            if (CM.LENS_OPTICAL_STABILIZATION_MODE_OFF in
                (cc[CC.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION] ?: intArrayOf())) {
                builder.set(Q.LENS_OPTICAL_STABILIZATION_MODE, CM.LENS_OPTICAL_STABILIZATION_MODE_OFF)
            }
            return builder.build()
        }

        private val results = object : CameraCaptureSession.CaptureCallback() {
            override fun onCaptureCompleted(
                session: CameraCaptureSession, request: Q, result: TotalCaptureResult
            ) = safely {
                val first = lastResult == null
                stats.sensor.mark()
                val wasLocked = exposureLocked
                val wasWhiteLocked = whiteLocked
                lastResult = result
                if (previewOnly && first) {
                    if (wantAE || wantWB) later(450) {
                        applied = true
                        repeatingId = session.setRepeatingRequest(request(), this, handler)
                    }
                    prepareFocus()
                    publish("idle")
                }
                focusResult(request, result)
                if (wantWB && wasWhiteLocked != whiteLocked) {
                    if (busy && !whiteLocked) lostWB = true
                    if (editable || state == "recording") publish(state)
                }
                if (wantAE && wasLocked != exposureLocked) {
                    if (busy && !exposureLocked) lostExposure = true
                    if (editable || state == "recording") publish(state)
                }
                val ns = result[R.SENSOR_TIMESTAMP] ?: return@safely
                val row = JSONObject().put("kind", "sensor")
                    .put("frame", result.frameNumber).put("sensor_ns", ns)
                    .put("exposure_ns", result[R.SENSOR_EXPOSURE_TIME])
                    .put("duration_ns", result[R.SENSOR_FRAME_DURATION])
                    .put("rolling_ns", result[R.SENSOR_ROLLING_SHUTTER_SKEW])
                    .put("iso", result[R.SENSOR_SENSITIVITY])
                    .put("focal_mm", result[R.LENS_FOCAL_LENGTH])
                    .put("af", result[R.CONTROL_AF_STATE])
                    .put("af_mode", result[R.CONTROL_AF_MODE])
                    .put("ae_lock", result[R.CONTROL_AE_LOCK])
                    .put("ae_state", result[R.CONTROL_AE_STATE])
                    .put("ev", result[R.CONTROL_AE_EXPOSURE_COMPENSATION])
                    .put("awb", result[R.CONTROL_AWB_MODE])
                    .put("awb_lock", result[R.CONTROL_AWB_LOCK])
                    .put("crop", result[R.SCALER_CROP_REGION]?.flattenToString())
                    .put("physicalLens", result[R.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID])
                optics.annotate(row, result)
                evidence.add(ns, row)
                if (previewOnly) return@safely
                times.sensor(ns)
                val file = clip
                if (file != null) file.sensor(row)
                else {
                    if (recentSensors.size >= 30) recentSensors.removeFirst()
                    recentSensors.addLast(row)
                }
            }

            override fun onCaptureFailed(
                session: CameraCaptureSession, request: Q, failure: CaptureFailure
            ) {
                if (active === this@Take) failedCaptures++
            }

            override fun onCaptureSequenceCompleted(
                session: CameraCaptureSession, sequenceId: Int, frameNumber: Long
            ) {
                if (state == "stopping" && sequenceId == repeatingId)
                    safely { codec?.signalEndOfInputStream() }
            }
        }

        // Optional non-blocking copy, only after any local write. Monitor problems must
        // never change the recording codec's bitrate, keyframe timing or format.
        private fun shareSample(codec: MediaCodec, index: Int, info: MediaCodec.BufferInfo,
                                key: Boolean, link: Link): ByteArray? {
            if (info.size !in 1..1_040_000 || profile.size.width.toLong()*profile.size.height > 4096L*2160 ||
                SystemClock.elapsedRealtime() < link.congestedUntil) {
                link.useJpeg("原片码流超出当前监看容量")
                return null
            }
            val stream = format ?: return null
            val prefix = if (key) listOf("csd-0", "csd-1", "csd-2").mapNotNull {
                stream.getByteBuffer(it)?.duplicate()
            } else emptyList()
            val bytes = java.nio.ByteBuffer.allocate(info.size + prefix.sumOf { it.remaining() })
            prefix.forEach { bytes.put(it) }
            val encoded = checkNotNull(codec.getOutputBuffer(index)).duplicate()
            encoded.limit(info.offset + info.size).position(info.offset)
            bytes.put(encoded)
            return bytes.array()
        }

        private var repeatingId = -1
        private val videoCallback = object : MediaCodec.Callback() {
            override fun onInputBufferAvailable(codec: MediaCodec, index: Int) = Unit
            override fun onError(codec: MediaCodec, error: MediaCodec.CodecException) {
                if (state == "preparing" && !share && !protect)
                    return preferRecording("手机无法同时编码录像和监看画面")
                retry(profile.alternateEncoder(), "手机录像编码中断，请检查设备温度并尝试较低帧率")
            }
            override fun onOutputFormatChanged(codec: MediaCodec, media: MediaFormat) {
                if (active === this@Take) format = media
            }
            override fun onOutputBufferAvailable(
                codec: MediaCodec, index: Int, info: MediaCodec.BufferInfo
            ) = safely {
                val key = info.flags and MediaCodec.BUFFER_FLAG_KEY_FRAME != 0
                val eos = info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0
                val sample = info.size > 0 && info.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG == 0
                val link = if (share) sourceLink()?.takeIf { it.binary && !it.forceJpeg } else null
                var copy: ByteArray? = null
                val us = info.presentationTimeUs
                try {
                    if (sample) {
                        lastOutputMs = SystemClock.elapsedRealtime()
                        val file = clip
                        if (file != null && times.acceptVideo(info.presentationTimeUs, key, startTargetNs) {
                                if (state == "starting") requestKeyframe()
                            }) {
                            val data = checkNotNull(codec.getOutputBuffer(index))
                            data.limit(info.offset + info.size).position(info.offset)
                            file.writeVideo(data.slice(), info.presentationTimeUs, key)
                            if (file.confirmed && state == "starting") publish("recording")
                        }
                        if (link != null) copy = runCatching { shareSample(codec, index, info, key, link) }
                            .onFailure { link.useJpeg("无法复用原片编码") }.getOrNull()
                    }
                } finally {
                    codec.releaseOutputBuffer(index, false)
                }
                // Do not retain a MediaCodec buffer during metadata association or queue management.
                if (link != null && copy != null) runCatching {
                    val meta = evidence.encoded(us, clip?.rotation ?: rotation())
                        .put("width", profile.size.width).put("height", profile.size.height)
                        .put("codec", profile.codec).put("key", key).put("sequence", sequence++)
                        .put("source", true).put("previewEncodedNs", SystemClock.elapsedRealtimeNanos())
                    link.offer(MonitorFrame(meta, copy, stats = stats))
                }.onFailure { link.useJpeg("无法复用原片编码") }
                if (eos) finish()
                else if (sample && state == "preparing") probe(info.presentationTimeUs, key)
            }
        }

        private fun probe(us: Long, key: Boolean) {
            if (probeCount == 0) firstProbeUs = us
            probeCount++
            sawKey = sawKey || key
            val elapsed = us - firstProbeUs
            if (elapsed < 450_000) return
            if (!applied) {
                applied = true
                if ((wantAE && profile.lockExposure) || wantWB)
                    repeatingId = checkNotNull(session).setRepeatingRequest(request(), results, handler)
                prepareFocus()
            }
            if (elapsed < 1_100_000 || format == null || !sawKey) return
            probeRate = (probeCount - 1) * 1_000_000.0 / elapsed
            if (probeRate < profile.fps * 0.90) {
                preferRecording("请求每秒 ${profile.fps} 帧，试录约 ${probeRate.toInt()} 帧。请改善照明或降低帧率")
                return
            }
            if (af.state == "seeking" || ((wantAE && !exposureLocked || wantWB && !whiteLocked) && elapsed < 2_500_000)) return
            val warning = risk(context.filesDir)
            if (warning != null) fail(warning) else {
                publish("ready")
                watch()
            }
        }

        private fun risk(dir: File): String? = when {
            power.currentThermalStatus >= PowerManager.THERMAL_STATUS_CRITICAL ->
                "手机温度过高，请待设备降温后再录制"
            dir.usableSpace < maxOf(96L * 1024 * 1024, profile.bitrate.toLong()) ->
                "手机空间不足，请备份已有原片后腾出空间"
            else -> null
        }

        private fun watch() {
            later(1_000) {
                if (state == "stopping") return@later
                val now = SystemClock.elapsedRealtimeNanos()
                val risk = risk(clip?.dir ?: context.filesDir)
                when {
                    risk != null -> fail(risk)
                    SystemClock.elapsedRealtime() - lastOutputMs > 3_000 ->
                        fail("手机超过 3 秒未收到录像帧，请检查相机")
                    submittedNs > 0L && state == "starting" && now - submittedNs > 4_000_000_000L ->
                        fail("手机未能确认写入首段录像，请重新试录")
                    else -> {
                        publish(state)
                        watch()
                    }
                }
            }
        }

        private fun requestKeyframe() {
            // The encoder's periodic keyframes remain usable if it rejects an extra request.
            runCatching {
                codec?.setParameters(Bundle().apply { putInt(MediaCodec.PARAMETER_KEY_REQUEST_SYNC_FRAME, 0) })
            }
        }

        fun start(dir: File, atNs: Long, receivedNs: Long) = safely {
            if (state != "ready") return@safely
            if (!locksReady) {
                return@safely fail("未开录，请确认对焦和曝光状态后重新准备")
            }
            cancelFocusTimer()
            startRxNs = receivedNs
            val now = SystemClock.elapsedRealtimeNanos()
            require(atNs == 0L || atNs in now - 2_000_000_000L..now + 10_000_000_000L)
            publish("starting")
            startTargetNs = atNs.takeIf { it > 0L } ?: now
            later(((atNs - now).coerceAtLeast(0) + 999_999L) / 1_000_000L) {
                if (state != "starting") return@later
                if (!locksReady) return@later fail("未开录，等待期间锁定中断，请重新准备")
                check(dir.isDirectory && dir.name == id && dir.list()?.none {
                    it.startsWith("video.") || it.startsWith("meta.") || it.startsWith("frames.")
                } == true)
                submittedNs = SystemClock.elapsedRealtimeNanos()
                val file = Clip(dir, requested, rotation(), times, audioOk, atNs, submittedNs)
                clip = file
                file.startRxNs = startRxNs
                file.open(actual(), checkNotNull(format))
                // Includes a few pre-roll sensor rows. Only the sample rows count as saved video.
                recentSensors.forEach { file.sensor(it) }
                recentSensors.clear()
                requestKeyframe()
                if (audioOk) {
                    val mic = Microphone(handler, { data, us -> clip?.writeAudio(data, us) }, ::loseAudio)
                    microphone = mic
                    try {
                        mic.open()
                    } catch (_: Exception) {
                        loseAudio()
                    }
                }
            }
        }

        private fun loseAudio() {
            audioOk = false
            audioFailed = true
            microphone?.close()
            microphone = null
        }

        fun stop(atNs: Long, reason: String, receivedNs: Long = 0L) = safely {
            if (state == "stopping") return@safely
            if (stopRxNs == 0L) stopRxNs = receivedNs
            if (clip == null) {
                fail("收到结束指令时手机尚未开始录像")
                return@safely
            }
            val delay = ((atNs - SystemClock.elapsedRealtimeNanos()) / 1_000_000L).coerceIn(0L, 2_000L)
            later(delay) {
                if (state == "stopping") return@later
                stopReason = reason
                clip?.stopRxNs = stopRxNs
                clip?.stopTargetNs = atNs
                clip?.stoppedNs = SystemClock.elapsedRealtimeNanos()
                publish("stopping")
                session?.stopRepeating()
                later(2_000) {
                    if (state == "stopping") fail("相机未完成全部收尾，请核对录像末段")
                }
            }
        }

        private fun finish() {
            val file = clip
            clip = null
            microphone?.close()
            microphone = null
            if (file == null) {
                fail("录像编码提前结束，请重新准备")
                return
            }
            if (file.stoppedNs == 0L) file.stoppedNs = SystemClock.elapsedRealtimeNanos()
            if (file.audioSamples == 0L) audioOk = false
            try {
                file.finish(actual().put("rotation", file.rotation), stopReason)
            } catch (_: Exception) {
                publish("error", "录像未完整封装，已保留手机上的文件，请在手机检查和导出")
                release()
                return
            }
            try {
                publish("saved", stopReason)
                onFile(id, file.videoFile, file.metaFile)
            } finally {
                release()
            }
        }

        fun release() {
            if (active !== this) return
            cancelFocusTimer()
            active = null
            previewStats = null
            runCatching { session?.close() }
            runCatching { camera?.close() }
            runCatching { codec?.stop() }
            runCatching { codec?.release() }
            runCatching { input?.release() }
            runCatching { preview?.close() }
            microphone?.close()
            if (closing) quit()
        }
    }
}
