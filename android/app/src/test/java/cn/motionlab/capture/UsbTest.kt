package cn.motionlab.capture

import android.content.ComponentName
import android.content.Intent
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class UsbTest {
    private val app get() = RuntimeEnvironment.getApplication()
    private fun request() = Intent(app, UsbTestActivity::class.java).putExtra("motionlab_usb", true)

    @Test fun specialEntryRequiresPrivilegedCallerAndOneExplicitRequest() {
        val info = app.packageManager.getActivityInfo(ComponentName(app, UsbTestActivity::class.java), 0)
        assertEquals("android.permission.DUMP", info.permission)
        assertFalse(app.packageManager.getServiceInfo(ComponentName(app, CaptureService::class.java), 0).exported)
        assertFalse(UsbTestActivity.requested(Intent()))
        assertFalse(UsbTestActivity.requested(request().putExtra("host", "localhost")))
        assertFalse(UsbTestActivity.requested(request().putExtra("port", 1234)))
        assertFalse(UsbTestActivity.requested(request().addFlags(Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY)))
        assertFalse(UsbTestActivity.consume(request().setAction(UsbTestActivity.ACTION)))
        Robolectric.buildActivity(UsbTestActivity::class.java, request()).use { c ->
            c.create()
            val launch = shadowOf(c.get()).nextStartedActivity
            assertEquals(ComponentName(app, MainActivity::class.java), launch.component)
            assertTrue(UsbTestActivity.consume(launch))
            assertFalse(UsbTestActivity.consume(launch))
        }
    }

    @Test fun loopbackOnlyUsesPreviousPairAndCannotChangeEndpoint() {
        val paired = Endpoint("192.168.0.2", 40123, "a".repeat(64), "b".repeat(64))
        val before = paired.toJson().toString()
        val destination = usbAddress(paired)
        assertTrue(destination.address.isLoopbackAddress)
        assertEquals("127.0.0.1", destination.address.hostAddress)
        assertEquals(49382, destination.port)
        assertEquals(before, paired.toJson().toString())
        assertThrows(IllegalArgumentException::class.java) { usbAddress(paired.copy(credential="b".repeat(32))) }
        assertThrows(IllegalArgumentException::class.java) { paired.copy(host="127.0.0.1") }
    }

    @Test fun cameraOperationsPairingAndReturnBlockSwitch() {
        for (state in listOf("preparing","ready","starting","recording","stopping","error"))
            assertFalse(usbAvailable(state, false, false, false))
        assertFalse(usbAvailable("idle", true, false, false))
        assertFalse(usbAvailable("idle", false, true, false))
        assertFalse(usbAvailable("idle", false, false, true))
        assertTrue(usbAvailable("idle", false, false, false))
    }
}
