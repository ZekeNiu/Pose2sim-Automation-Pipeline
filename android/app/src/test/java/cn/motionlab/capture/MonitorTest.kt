package cn.motionlab.capture

import android.hardware.camera2.CameraCharacteristics as CC
import android.hardware.camera2.CameraMetadata as CM
import android.util.Range
import android.util.Size
import java.nio.ByteBuffer
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.Shadows.shadowOf
import org.robolectric.shadows.ShadowCameraCharacteristics

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
class MonitorTest {
    @Test fun evidenceRequiresUniqueCameraTimestampAndKeepsOriginalGeometry() {
        val settings = JSONObject().put("mirror", true).put("previewCodec", "source")
        val history = PreviewEvidence(38, "rear", true, settings)
        val row = JSONObject().put("frame", 72L).put("rolling_ns", 17000000)
            .put("crop", "0 0 4000 3000").put("physicalLens", "A")
        val early = history.header(1000098L, 90)
        assertFalse(early.getBoolean("matched"))
        history.add(1000098L, row)
        history.reconcile(early)
        assertTrue(early.getBoolean("matched"))
        assertEquals(72L, early.getLong("frame"))
        assertEquals("unknown", history.header(1000099L, 90).getString("timeSource"))
        val view = history.header(1000098L, 90)
        assertTrue(view.getBoolean("matched"))
        assertTrue(view.getBoolean("mirror"))
        assertEquals(72L, view.getLong("frame"))
        assertEquals("A", view.getString("physicalId"))
        assertEquals(17000000, view.getInt("rolling_ns"))
        assertEquals("sensor_realtime", history.encoded(1000L, 90).getString("timeSource"))
        history.add(1000098L, row)
        assertFalse(history.header(1000098L, 90).getBoolean("matched"))
        assertEquals("unknown", history.encoded(1000L, 90).getString("timeSource"))
        val unsupported = PreviewEvidence(39, "rear", false, settings)
        unsupported.add(1000098L, row)
        assertEquals("unknown", unsupported.encoded(1000L, 0).getString("timeSource"))
    }

    @Test fun flexibleYuvRetainsOffsetsChromaAndStride() {
        val bytes = byteArrayOf(1,2,3,4,5,6,7,8,9,10,11,12)
        val luma = ByteBuffer.allocate(12).apply { position(1) }
        val uv = ByteBuffer.allocate(6)
        putMonitorPlane(luma, 6, 1, 4, 2, bytes, 0, 1)
        assertArrayEquals(byteArrayOf(0,1,2,3,4,0,0,5,6,7,8,0), luma.array())
        putMonitorPlane(uv, 6, 2, 2, 1, bytes, 9, 2)
        uv.position(1)
        putMonitorPlane(uv, 6, 2, 2, 1, bytes, 8, 2)
        assertArrayEquals(byteArrayOf(10,9,12,11,0,0), uv.array())
        assertThrows(IllegalArgumentException::class.java) {
            putMonitorPlane(uv, 2, 2, 2, 1, bytes, 8, 2)
        }
    }

    @Test fun settingsRejectUnsupportedOrConflictingModes() {
        val cc = ShadowCameraCharacteristics.newCameraCharacteristics()
        shadowOf(cc).apply {
            set(CC.REQUEST_AVAILABLE_CAPABILITIES, intArrayOf(CM.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR))
            set(CC.SENSOR_INFO_SENSITIVITY_RANGE, Range(50, 3200))
            set(CC.SENSOR_INFO_EXPOSURE_TIME_RANGE, Range(1000L, 99999999L))
            set(CC.CONTROL_ZOOM_RATIO_RANGE, Range(1f, 2f))
            set(CC.CONTROL_AWB_AVAILABLE_MODES, intArrayOf(1,2))
            set(CC.CONTROL_AWB_LOCK_AVAILABLE, true)
        }
        val mode = CameraProfile("a", "rear", Size(640,480), Range(30,30), cc,
            listOf(AvcEncoder("x", 1), AvcEncoder("y", 2, "hevc")), listOf(Size(320,240)))
        assertEquals("y", mode.forCodec("hevc")!!.encoder)
        assertNull(mode.forCodec("other"))
        assertTrue(lensControls(listOf(mode)).getBoolean("lockWhiteBalance"))
        val settings = JSONObject().put("iso", 100)
        assertFalse(mode.accepts(settings))
        settings.put("exposureNs", 5000000L).put("zoom", 1.5)
        assertTrue(mode.accepts(settings))
        assertFalse(mode.accepts(settings.put("lockExposure", true)))
        assertFalse(mode.accepts(settings.put("lockExposure", false).put("zoom", 3)))
        assertFalse(mode.accepts(settings.put("zoom", 2).put("exposureNs", 50000000L)))
        assertFalse(mode.accepts(settings.put("exposureNs", 10000L).put("awb", 2).put("lockWhiteBalance", true)))
        assertTrue(mode.accepts(settings.put("awb", 1)))
        assertFalse(mode.accepts(settings.put("rotation", 88)))
    }
}
