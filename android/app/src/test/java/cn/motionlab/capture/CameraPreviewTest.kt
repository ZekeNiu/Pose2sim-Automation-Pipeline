package cn.motionlab.capture

import android.graphics.Bitmap
import android.graphics.Color
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.annotation.GraphicsMode
import java.nio.ByteBuffer

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [35])
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class CameraPreviewTest {
    private fun Bitmap.pixels() = IntArray(width * height).also {
        getPixels(it, 0, width, 0, 0, width, height)
    }

    @Test fun paddedPlanesKeepOnlySamplesIncludingTheShortLastRow() {
        val frame = PreviewPixels(4, 4)
        val y = ByteBuffer.allocateDirect(23)
        repeat(16) { y.put(1 + it / 4 * 6 + it % 4, (it + 1).toByte()) }
        y.position(1)
        frame.copyPlane(0, y, 6, 1)
        frame.copyPlane(1, ByteBuffer.wrap(byteArrayOf(17, 18, 0, 19, 20)), 3, 1)
        frame.copyPlane(2, ByteBuffer.wrap(byteArrayOf(21, 0, 22, 0, 0, 23, 0, 24)), 5, 2)
        assertEquals(1, y.position())
        assertArrayEquals(ByteArray(16) { (it + 1).toByte() } +
            byteArrayOf(21, 17, 22, 18, 23, 19, 24, 20), frame.nv21)
        y.limit(22)
        assertThrows(IllegalArgumentException::class.java) { frame.copyPlane(0, y, 6, 1) }
    }

    @Test fun sharedChromaBuffersProduceRedAndBlueAndSnapshotsStayIndependent() {
        val frame = PreviewPixels(4, 2)
        frame.copyPlane(0, ByteBuffer.wrap(byteArrayOf(81, 81, 41, 41, 81, 81, 41, 41)), 4, 1)
        val vu = ByteBuffer.wrap(byteArrayOf(240.toByte(), 90, 110, 240.toByte()))
        val u = vu.duplicate().apply { position(1) }
        frame.copyPlane(1, u, 4, 2)
        frame.copyPlane(2, vu, 4, 2)
        val original = frame.snapshot(0)
        frame.nv21.fill(128.toByte())
        val next = frame.snapshot(0)
        assertNotEquals(original.getPixel(0, 0), next.getPixel(0, 0))
        val row = intArrayOf(Color.RED, Color.RED, Color.BLUE, Color.BLUE)
        assertArrayEquals(row + row, original.pixels())
    }

    @Test fun quarterTurnsRotateTheBitmapWithoutChangingScannerLuma() {
        val frame = PreviewPixels(4, 2)
        val luma = byteArrayOf(16, 32, 64, 96, 128.toByte(), 160.toByte(), 192.toByte(), 235.toByte())
        frame.nv21.fill(128.toByte())
        luma.copyInto(frame.nv21)
        fun expect(angle: Int, width: Int, vararg values: Int) {
            val image = frame.snapshot(angle)
            assertEquals(width, image.width)
            assertEquals(8 / width, image.height)
            assertArrayEquals(values.map { Color.rgb(it, it, it) }.toIntArray(), image.pixels())
            assertArrayEquals(luma, frame.nv21.copyOf(luma.size))
        }
        expect(0, 4, 0, 19, 56, 93, 130, 168, 205, 255)
        expect(90, 2, 130, 0, 168, 19, 205, 56, 255, 93)
        expect(180, 4, 255, 205, 168, 130, 93, 56, 19, 0)
        expect(270, 2, 93, 255, 56, 205, 19, 168, 0, 130)
    }
}
