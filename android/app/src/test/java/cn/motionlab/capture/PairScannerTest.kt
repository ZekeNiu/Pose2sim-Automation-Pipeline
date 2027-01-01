package cn.motionlab.capture

import com.google.zxing.BarcodeFormat
import com.google.zxing.qrcode.QRCodeWriter
import org.junit.Assert.*
import org.junit.Test

class PairScannerTest {
    private val peer = Endpoint("192.168.0.2", 49382, "a".repeat(64), "b".repeat(32))
    private val w = 640
    private val h = 480
    private fun image(text: String, side: Int, damaged: Boolean = false): ByteArray {
        val y = ByteArray(w * h) { 235.toByte() }
        val code = QRCodeWriter().encode(text, BarcodeFormat.QR_CODE, side, side)
        for (j in 0 until side) for (i in 0 until side) {
            if (damaged && i in side/4..side*3/4 && j in side/4..side*3/4) continue
            if (code[i, j]) y[((h-side)/2+j)*w + (w-side)/2+i] = 16
        }
        return y
    }

    @Test fun onlyMotionLabCodesAreAccepted() {
        val scan = PairScanner()
        assertNull(scan.read(image("unrelated", 300), w, h, 0) { fail() })
        assertEquals(peer, scan.read(image(peer.toJson().toString(), 300), w, h, 160) { fail() })
    }

    @Test fun smallCandidateMustPersistAndZoomIsResetOnRecognitionOrTimeout() {
        val small = image(peer.toJson().toString(), 140, damaged = true)
        val clear = image(peer.toJson().toString(), 300)
        val blank = ByteArray(w*h)
        for (success in listOf(true, false)) {
            val scan = PairScanner()
            val changes = mutableListOf<Boolean>()
            fun read(y: ByteArray, t: Long) = scan.read(y, w, h, t) { changes.add(it) }
            assertNull(read(blank, 150))
            assertNull(read(small, 300))
            assertTrue(changes.isEmpty())
            assertNull(read(small, 450))
            assertEquals(listOf(true), changes)
            if (success) assertEquals(peer, read(clear, 600))
            else assertNull(read(blank, 3000))
            assertEquals(listOf(true, false), changes)
        }
    }
}
