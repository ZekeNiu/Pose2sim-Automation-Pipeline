package cn.motionlab.capture

import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import com.google.zxing.BinaryBitmap
import com.google.zxing.RGBLuminanceSource
import com.google.zxing.common.HybridBinarizer
import com.google.zxing.qrcode.QRCodeReader
import java.io.File
import java.net.InetSocketAddress
import javax.net.ssl.SSLException

class WireTest {
    @get:Rule val temp = TemporaryFolder()
    private val id = "d".repeat(32)
    private val pin = "a".repeat(64)
    private val capture = "e".repeat(32)

    @Test fun invitationIsLocalAndCannotImportStoredTokens() {
        val endpoint = Endpoint("192.168.0.2", 49382, pin, id)
        assertEquals(endpoint, Endpoint.parse(endpoint.toJson()))
        assertThrows(IllegalArgumentException::class.java) {
            Endpoint.parse(endpoint.toJson().put("pair", pin))
        }
        for (bad in listOf("127.0.0.1", "255.255.255.255", "192.168.256.1", "8.8.8.8", "abc", "192.168.1.02"))
            assertThrows(IllegalArgumentException::class.java) { endpoint.copy(host = bad) }
        assertThrows(IllegalArgumentException::class.java) { endpoint.copy(pin = "") }
        assertThrows(IllegalArgumentException::class.java) { endpoint.copy(port = 0) }
    }

    @Test fun incompleteAndDuplicateRecordingsAreNotOverwritten() {
        val store = Recordings(temp.root, id)
        val dir = store.start(capture, pin)
        assertTrue(store.owned(dir, pin))
        assertFalse(store.owned(dir, "f".repeat(64)))
        File(dir, "video.mp4").writeText("video")
        assertFalse(store.complete(dir))
        assertThrows(IllegalArgumentException::class.java) { store.manifest(dir) }
        assertThrows(IllegalArgumentException::class.java) { store.start("../captures", pin) }
        assertThrows(IllegalStateException::class.java) { store.start(capture, pin) }
        File(dir, "frames.jsonl").writeText("{}")
        File(dir, "meta.json").writeText("{}")
        val result = store.manifest(dir)
        assertEquals(capture, result.getString("capture"))
        assertEquals(id, result.getString("device"))
        assertEquals("video".toByteArray().sha256(), result.getJSONArray("files").getJSONObject(0).getString("sha256"))
        assertTrue(store.complete(dir))
        assertFalse(store.received(dir))
        store.markReceived(dir)
        assertTrue(store.received(dir))
        store.retry(capture, "b".repeat(64))
        assertTrue(store.received(dir))
        store.retry(capture, pin)
        assertFalse(store.received(dir))
        assertEquals("video", File(dir, "video.mp4").readText())
    }

    /** Optional cross-language test. The desktop test server binds only to loopback. */
    @Test fun desktopInteroperability() {
        val setup = System.getenv("MOTIONLAB_TEST_INVITE")
        org.junit.Assume.assumeTrue(!setup.isNullOrBlank())
        val grid = File(requireNotNull(setup)).readBytes()
        val pixels = IntArray(grid.size) { if (grid[it].toInt() == 1) 0 else 0xffffff }
        val size = kotlin.math.sqrt(grid.size.toDouble()).toInt()
        val bin = HybridBinarizer(RGBLuminanceSource(size, size, pixels))
        val code = Endpoint.parse(JSONObject(QRCodeReader().decode(BinaryBitmap(bin)).text))
        fun open(endpoint: Endpoint) = Wire(endpoint) { socket, _, port ->
            socket.connect(InetSocketAddress("127.0.0.1", port), 3_000)
        }
        assertThrows(SSLException::class.java) { open(code.copy(pin = "0".repeat(64))).close() }
        val token = open(code).use { wire ->
            val credentials = wire.login(code, id, "测试手机", "Android", false)
            wire.send(message("status").put("state", "idle").put("caps", org.json.JSONArray()))
            var ping = false
            var preview = false
            fun next(): String {
                val command = wire.read()
                val type = command.getString("type")
                if (type == "ping") {
                    ping = true
                    wire.send(message("pong").put("t0", command.getLong("t0")).put("t1", 2L).put("t2", 3L))
                }
                if (type == "preview") preview = command.getBoolean("enabled")
                return type
            }
            while (!ping || !preview) next()
            open(credentials).use { media ->
                media.login(credentials, id, "测试手机", "Android", false, requireNotNull(wire.mediaSession))
                val meta = JSONObject().put("width", 96).put("height", 64).put("rotation", 90)
                    .put("codec", "jpeg").put("key", true).put("sensor_ns", 128323001L)
                    .put("frame", 32).put("sequence", 1).put("session", 56)
                    .put("timeSource", "sensor_realtime").put("matched", true)
                media.sendFrame(MonitorFrame(meta, File(File(setup).parentFile, "preview.jpg").readBytes(), 0))
                var stopped = false
                for (i in 0..20) {
                    if (next() == "stop") { stopped = true; break }
                }
                assertTrue("STOP acknowledgement while video channel is open", stopped)
            }
            credentials
        }
        assertThrows(PeerError::class.java) {
            open(code).use { it.login(code, id, "重放", "Android", false) }
        }
        val store = Recordings(temp.root, id)
        val dir = store.start(capture, code.pin)
        File(dir, "video.mp4").writeBytes(ByteArray(1_100_000) { it.toByte() })
        File(dir, "meta.json").writeText("{}")
        File(dir, "frames.jsonl").writeText("{}\n")
        fun upload() {
            open(token).use { wire ->
                wire.login(token, id, "测试手机", "Android", true)
                store.transfer(dir, token, wire, { true }, {})
            }
        }
        assertThrows(PeerError::class.java) { upload() }
        assertFalse(store.received(dir))
        upload()
        assertTrue(store.received(dir))
        assertEquals(1_100_000L, File(dir, "video.mp4").length())
    }
}
