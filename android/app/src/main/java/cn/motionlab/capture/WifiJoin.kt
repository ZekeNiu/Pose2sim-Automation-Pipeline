package cn.motionlab.capture

import android.Manifest.permission
import android.content.Context
import android.content.pm.PackageManager
import android.net.ConnectivityManager
import android.net.Network
import android.net.NetworkCapabilities
import android.net.NetworkRequest
import android.net.wifi.WifiNetworkSpecifier
import android.os.Build
import java.io.Closeable
import java.io.IOException

/** One app-local Wi-Fi request per scanned invitation. Keep the request while the phone records
 * or returns files. No changes to the default network or the system's saved Wi-Fi profiles. */
internal class WifiJoin(
    private val context: Context,
    private val changed: (Boolean) -> Unit,
    private val failed: (String) -> Unit
) : Closeable {
    companion object {
        fun permissions(): Array<String> = if (Build.VERSION.SDK_INT >= 33)
            arrayOf(permission.NEARBY_WIFI_DEVICES)
        else arrayOf(permission.ACCESS_COARSE_LOCATION, permission.ACCESS_FINE_LOCATION)

        fun permitted(context: Context) =
            permissions().all { context.checkSelfPermission(it) == PackageManager.PERMISSION_GRANTED }

        internal fun request(invite: WifiInvite): NetworkRequest {
            val wifi = WifiNetworkSpecifier.Builder().setSsid(invite.ssid)
                .setWpa2Passphrase(invite.passphrase).build()
            return NetworkRequest.Builder()
                .addTransportType(NetworkCapabilities.TRANSPORT_WIFI)
                .removeCapability(NetworkCapabilities.NET_CAPABILITY_INTERNET)
                .setNetworkSpecifier(wifi).build()
        }
    }

    private val manager = context.getSystemService(ConnectivityManager::class.java)
    @Volatile private var network: Network? = null
    private var closed = false
    private var registered = false
    val available get() = network != null

    // A missing explicit network must never fall back to another route, even during discovery.
    fun requireNetwork() = network ?: throw IOException("Waiting for the requested Wi-Fi network")

    private val callback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(next: Network) = synchronized(this@WifiJoin) {
            if (closed || network == next) return@synchronized
            val replaced = network != null
            network = next
            if (replaced) changed(false)
            changed(true)
        }

        override fun onLost(previous: Network) = synchronized(this@WifiJoin) {
            if (closed || network != previous) return@synchronized
            network = null
            changed(false)
        }

        override fun onUnavailable() = fail("未加入采集网络，请检查热点并重新扫码，或手动连接后扫普通码")
    }

    @Synchronized fun start(invite: WifiInvite) {
        if (closed || registered) return
        try {
            if (!permitted(context)) throw SecurityException()
            manager.requestNetwork(request(invite), callback, 45_000)
            registered = true
        } catch (_: SecurityException) {
            fail("未获准加入采集网络，请手动连接后扫普通码")
        } catch (_: RuntimeException) {
            fail("无法请求采集网络，请手动连接后扫普通码")
        }
    }

    @Synchronized private fun fail(notice: String) {
        if (closed) return
        close()
        failed(notice)
    }

    @Synchronized override fun close() {
        if (closed) return
        closed = true
        network = null
        // Android also releases timed-out requests before delivering onUnavailable.
        if (registered) runCatching { manager.unregisterNetworkCallback(callback) }
    }
}
