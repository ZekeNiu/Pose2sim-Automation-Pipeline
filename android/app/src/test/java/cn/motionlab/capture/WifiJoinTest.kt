package cn.motionlab.capture

import android.Manifest.permission.NEARBY_WIFI_DEVICES
import android.net.ConnectivityManager
import android.net.NetworkCapabilities.NET_CAPABILITY_INTERNET
import android.net.NetworkCapabilities.TRANSPORT_WIFI
import android.net.wifi.WifiNetworkSpecifier
import com.google.zxing.BarcodeFormat
import com.google.zxing.qrcode.QRCodeWriter
import java.io.IOException
import java.net.DatagramSocket
import java.net.Socket
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config
import org.robolectric.shadows.ShadowNetwork

class WifiInviteTest {
    private val peer = Endpoint("192.168.0.2", 49382, "a".repeat(64), "b".repeat(32))
    private fun invite(ssid: Any, key: Any) = JSONObject().put("ssid", ssid).put("passphrase", key)

    @Test fun combinedDesktopCodeIsReadableByTheOrdinaryCameraScanner() {
        val invitation = peer.toJson().put("wifi", invite("MotionLab-ABCDE0", "1".repeat(24))).toString()
        val qr = QRCodeWriter().encode(invitation, BarcodeFormat.QR_CODE, 300, 300)
        for (height in listOf(360, 480)) {
            val y = ByteArray(640 * height) { 235.toByte() }
            for (j in 0 until 300) for (i in 0 until 300) {
                if (qr[i, j]) y[((height - 300)/2 + j) * 640 + 170 + i] = 16
            }
            val scanned = checkNotNull(PairScanner().read(y, 640, height, 0) { fail() })
            assertEquals("MotionLab-ABCDE0", scanned.wifi?.ssid)
            assertEquals("1".repeat(24), scanned.wifi?.passphrase)
            assertEquals(peer, scanned.copy(wifi = null))
        }
    }

    @Test fun ordinaryCodesAndStoredPairingNeverIncludeWifi() {
        assertNull(Endpoint.parse(peer.toJson()).wifi)
        val request = invite("试验室 5G", "test only!")
        val scanned = Endpoint.parse(peer.toJson().put("wifi", request))
        assertEquals("试验室 5G", scanned.wifi?.ssid)
        assertEquals("test only!", scanned.wifi?.passphrase)
        assertFalse(scanned.toJson().has("wifi"))
        for (secret in listOf("试验室 5G", "test only!", peer.credential)) {
            assertFalse(scanned.toString().contains(secret))
            assertFalse(scanned.wifi.toString().contains(secret))
        }
        val saved = scanned.copy(wifi = null, credential = "c".repeat(64))
        assertEquals(saved, Endpoint.parse(saved.toJson(), stored = true))
        assertThrows(IllegalArgumentException::class.java) {
            Endpoint.parse(saved.toJson().put("wifi", request), stored = true)
        }
    }

    @Test fun invalidWifiCannotFallBackToAnOrdinaryInvitation() {
        val good = invite("demo", "12345678")
        for (value in listOf(JSONObject.NULL, "", 3, JSONObject(), invite(123, "password"),
                invite("demo", 12345678), invite("", "12345678"), invite(" ", "12345678"),
                invite("测试".repeat(6), "12345678"), invite("a\nb", "12345678"),
                invite("demo", "short"), invite("demo", "a".repeat(64)),
                invite("demo", "1234567中"), invite("demo", "12345678\n"),
                good.put("security", "open"))) {
            assertThrows(IllegalArgumentException::class.java) {
                Endpoint.parse(peer.toJson().put("wifi", value))
            }
        }
        val valid = invite("a".repeat(32), "x".repeat(63))
        assertNotNull(Endpoint.parse(peer.toJson().put("wifi", valid)).wifi)
    }
}

/** Synthetic framework callbacks and unconnected sockets. Does not open a Wi-Fi connection. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class WifiJoinTest {
    private val app get() = RuntimeEnvironment.getApplication()
    private val manager get() = shadowOf(app.getSystemService(ConnectivityManager::class.java))
    private val sample = WifiInvite("MotionLab test", "test only!")
    private val states = mutableListOf<Boolean>()
    private val errors = mutableListOf<String>()
    private fun session() = WifiJoin(app, { states.add(it) }, { errors.add(it) })

    @Test fun localRequestDoesNotProceedWithoutPermission() {
        val request = WifiJoin.request(sample)
        assertTrue(request.hasTransport(TRANSPORT_WIFI))
        assertFalse(request.hasCapability(NET_CAPABILITY_INTERNET))
        assertTrue(request.networkSpecifier is WifiNetworkSpecifier)
        assertArrayEquals(arrayOf(NEARBY_WIFI_DEVICES), WifiJoin.permissions())
        shadowOf(app).denyPermissions(NEARBY_WIFI_DEVICES)
        val initial = manager.networkCallbacks.toSet()
        session().use { it.start(sample) }
        assertEquals(initial, manager.networkCallbacks.toSet())
        assertTrue(errors.single().contains("手动连接"))
    }

    @Test fun reconnectsOnlyOnTheRequestedNetworkAndIgnoresStaleCallbacks() {
        shadowOf(app).grantPermissions(NEARBY_WIFI_DEVICES)
        val initial = manager.networkCallbacks.toSet()
        val link = session()
        link.start(sample)
        link.start(sample)
        val callback = (manager.networkCallbacks - initial).single()
        assertThrows(IOException::class.java) { link.requireNetwork() }
        val first = ShadowNetwork.newInstance(101)
        val second = ShadowNetwork.newInstance(102)
        callback.onAvailable(first)
        callback.onAvailable(first)
        assertTrue(link.available)
        Socket().use { socket ->
            link.requireNetwork().bindSocket(socket)
            assertTrue(shadowOf(first).isSocketBound(socket))
        }
        callback.onLost(first)
        assertFalse(link.available)
        assertThrows(IOException::class.java) { link.requireNetwork() }
        callback.onAvailable(second)
        callback.onLost(first)
        DatagramSocket(null).use { socket ->
            link.requireNetwork().bindSocket(socket)
            assertTrue(shadowOf(second).isSocketBound(socket))
            assertFalse(shadowOf(first).isSocketBound(socket))
        }
        link.close()
        link.close()
        callback.onAvailable(first)
        callback.onUnavailable()
        assertFalse(link.available)
        assertEquals(initial, manager.networkCallbacks.toSet())
        assertEquals(listOf(true, false, true), states)
        assertTrue(errors.isEmpty())
    }

    @Test fun timeoutReleasesTheCallbackAndAllowsASeparateRetry() {
        shadowOf(app).grantPermissions(NEARBY_WIFI_DEVICES)
        val initial = manager.networkCallbacks.toSet()
        val first = session()
        first.start(sample)
        val callback = (manager.networkCallbacks - initial).single()
        callback.onUnavailable()
        assertFalse(first.available)
        assertEquals(initial, manager.networkCallbacks.toSet())
        assertTrue(errors.single().contains("重新扫码"))
        session().use { second ->
            second.start(sample)
            val retry = (manager.networkCallbacks - initial).single()
            callback.onAvailable(ShadowNetwork.newInstance(102))
            assertFalse(second.available)
            retry.onAvailable(ShadowNetwork.newInstance(103))
            assertTrue(second.available)
        }
        assertEquals(initial, manager.networkCallbacks.toSet())
    }

    @Test fun cancellingDuringTheSystemPromptCannotJoinWhenItsCallbackArrivesLate() {
        shadowOf(app).grantPermissions(NEARBY_WIFI_DEVICES)
        val initial = manager.networkCallbacks.toSet()
        val pending = session()
        pending.start(sample)
        val stale = (manager.networkCallbacks - initial).single()
        pending.close()
        stale.onAvailable(ShadowNetwork.newInstance(100))
        stale.onUnavailable()
        assertFalse(pending.available)
        assertTrue(states.isEmpty())
        assertTrue(errors.isEmpty())
        assertEquals(initial, manager.networkCallbacks.toSet())
    }

    @Test fun directNetworkReplacementSignalsDisconnectionEvenWithoutAnOnLostEvent() {
        shadowOf(app).grantPermissions(NEARBY_WIFI_DEVICES)
        val initial = manager.networkCallbacks.toSet()
        session().use { link ->
            link.start(sample)
            val callback = (manager.networkCallbacks - initial).single()
            val first = ShadowNetwork.newInstance(101)
            val next = ShadowNetwork.newInstance(102)
            callback.onAvailable(first)
            callback.onAvailable(next)
            callback.onLost(first)
            assertEquals(listOf(true, false, true), states)
            assertSame(next, link.requireNetwork())
            assertTrue(errors.isEmpty())
        }
        assertEquals(initial, manager.networkCallbacks.toSet())
    }
}
