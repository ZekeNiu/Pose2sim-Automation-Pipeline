package cn.motionlab.capture

import android.Manifest.permission.CAMERA
import android.Manifest.permission.RECORD_AUDIO
import android.content.ComponentName
import android.content.Intent
import android.content.pm.PackageManager.PERMISSION_DENIED
import android.content.pm.PackageManager.PERMISSION_GRANTED
import android.os.Looper
import android.view.ViewGroup
import org.junit.After
import org.junit.Assert.*
import org.junit.Before
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.Shadows.shadowOf
import org.robolectric.android.controller.ServiceController
import org.robolectric.annotation.Config

/** Exercise the launcher, its real Window and service binder. Service start intents stop at
 * Robolectric so no camera, microphone or network is used. */
@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35], qualifiers = "zh-rCN-w412dp-h892dp-xhdpi")
class LaunchTest {
    private val app get() = RuntimeEnvironment.getApplication()
    private val system get() = shadowOf(app)
    private val target get() = ComponentName(app, CaptureService::class.java)
    private lateinit var service: ServiceController<CaptureService>

    @Before fun bindLocalService() {
        system.denyPermissions(CAMERA, RECORD_AUDIO)
        service = Robolectric.buildService(CaptureService::class.java).create()
        val intent = Intent(app, CaptureService::class.java)
        system.setComponentNameAndServiceForBindServiceForIntent(intent, target, service.get().onBind(intent))
    }

    @After fun destroyService() {
        service.destroy()
    }

    private fun idle() = shadowOf(Looper.getMainLooper()).idle()

    // Robolectric also logs bindService in startedServices, with a null action.
    private fun commands() = system.allStartedServices.filter { it.component == target }.mapNotNull { it.action }

    private fun launch(check: (MainActivity, PhoneView) -> Unit) {
        Robolectric.buildActivity(MainActivity::class.java).use { controller ->
            val activity = controller.get()
            // Calling decorView, findViewById or setContentView here would hide the cold-start
            // null dereference in PhoneWindow.getInsetsController seen before 0.13.1.
            assertNull("Expected an uninitialized window", activity.window.peekDecorView())
            controller.setup()
            idle()
            assertEquals("MotionLab", activity.applicationInfo.loadLabel(activity.packageManager).toString())
            val content = activity.findViewById<ViewGroup>(android.R.id.content)
            assertEquals(1, content.childCount)
            val phone = content.getChildAt(0) as PhoneView
            assertTrue(phone.isAttachedToWindow)
            assertTrue(phone.main.isEnabled)
            assertTrue(system.boundServiceConnections.contains(activity))
            assertNotNull(service.get().refresh)
            check(activity, phone)
        }
        idle()
        assertNull(service.get().refresh)
        assertNull(service.get().frame)
        assertNull(service.get().identify)
    }

    @Test fun firstLaunchAsksForCameraOnlyAndDenialAllowsRetry() {
        launch { activity, phone ->
            val first = checkNotNull(shadowOf(activity).lastRequestedPermission)
            assertArrayEquals(arrayOf(CAMERA), first.requestedPermissions)
            assertTrue(commands().isEmpty())
            activity.onRequestPermissionsResult(first.requestCode, first.requestedPermissions, intArrayOf(PERMISSION_DENIED))
            idle()
            assertFalse(activity.isFinishing)
            assertTrue(commands().isEmpty())
            assertTrue(phone.main.performClick())
            idle()
            val retry = checkNotNull(shadowOf(activity).lastRequestedPermission)
            assertNotSame(first, retry)
            assertArrayEquals(arrayOf(CAMERA), retry.requestedPermissions)
            system.grantPermissions(CAMERA)
            activity.onRequestPermissionsResult(retry.requestCode, retry.requestedPermissions, intArrayOf(PERMISSION_GRANTED))
            idle()
            assertEquals(listOf("connect"), commands())
            assertEquals(PERMISSION_DENIED, activity.checkSelfPermission(RECORD_AUDIO))
        }
    }

    @Test fun grantedCameraAllowsRepeatedEntryWithTheSameDevice() {
        system.grantPermissions(CAMERA)
        val id = service.get().library.device
        repeat(2) {
            system.clearStartedServices()
            launch { activity, _ ->
                assertNull(shadowOf(activity).lastRequestedPermission)
                assertEquals(listOf("connect"), commands())
                assertEquals(id, service.get().library.device)
            }
        }
    }
}
