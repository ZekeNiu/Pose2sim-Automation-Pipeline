package cn.motionlab.capture

import android.app.Activity
import android.content.Intent
import android.os.Binder
import android.os.Bundle
import java.net.InetAddress
import java.net.InetSocketAddress

/** The system protects this activity with a caller permission. The launcher cannot opt in
 * with a Boolean extra. Only a one-use, process-local capability crosses to the normal UI. */
class UsbTestActivity : Activity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (savedInstanceState == null && requested(intent)) {
            val next = Intent(this, MainActivity::class.java)
                .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP)
            grant(next)
            startActivity(next)
        }
        finish()
    }

    companion object {
        internal const val ACTION = "cn.motionlab.capture.USB_TEST"
        private const val KEY = "motionlab_usb"
        private var permit: Binder? = null

        internal fun requested(intent: Intent): Boolean =
            (intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY) == 0 &&
                intent.getBooleanExtra(KEY, false) && !intent.hasExtra("host") && !intent.hasExtra("port")

        internal fun grant(intent: Intent) {
            val token = Binder()
            permit = token
            intent.action = ACTION
            intent.putExtras(Bundle().apply { putBinder(KEY, token) })
        }

        internal fun consume(intent: Intent): Boolean {
            val token = permit ?: return false
            if (intent.action != ACTION || intent.extras?.getBinder(KEY) !== token) return false
            permit = null
            intent.removeExtra(KEY)
            return true
        }
    }
}

internal fun usbAddress(peer: Endpoint): InetSocketAddress {
    require(peer.paired && peer.wifi == null)
    return InetSocketAddress(InetAddress.getByAddress(byteArrayOf(127, 0, 0, 1)), 49382)
}

internal fun usbAvailable(state: String, scanning: Boolean, pendingNetwork: Boolean, busy: Boolean): Boolean =
    state in setOf("idle", "saved") && !scanning && !pendingNetwork && !busy
