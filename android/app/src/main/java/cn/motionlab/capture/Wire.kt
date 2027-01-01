package cn.motionlab.capture

import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.ByteArrayOutputStream
import java.io.Closeable
import java.io.EOFException
import java.io.IOException
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.net.InetSocketAddress
import java.net.Socket
import java.security.MessageDigest
import java.security.cert.CertificateException
import java.security.cert.X509Certificate
import java.util.Base64
import javax.net.ssl.SSLContext
import javax.net.ssl.SSLSocket
import javax.net.ssl.X509TrustManager

internal val idPattern = Regex("[a-f0-9]{32}")
internal val digestPattern = Regex("[a-f0-9]{64}")
internal fun message(type: String): JSONObject = JSONObject().put("type", type)
internal fun ByteArray.hex() = joinToString("") { "%02x".format(it) }
internal fun ByteArray.base64(): String = Base64.getEncoder().encodeToString(this)
internal fun ByteArray.sha256() = MessageDigest.getInstance("SHA-256").digest(this).hex()

/** A QR code authenticates a specific controller. Broadcast replies only suggest an address. */
internal data class Endpoint(val host: String, val port: Int, val pin: String, val credential: String) {
    val paired get() = credential.length == 64

    init {
        val bytes = host.split(".")
        require(bytes.size == 4 && bytes.all { it.length in 1..3 && it.all { c -> c in '0'..'9' } && it.toInt() in 0..255 })
        val address = InetAddress.getByAddress(bytes.map { it.toInt().toByte() }.toByteArray())
        require((address.isSiteLocalAddress || address.isLinkLocalAddress) && address.hostAddress == host)
        require(port in 1..65535 && pin.matches(digestPattern))
        require(credential.matches(idPattern) || credential.matches(digestPattern))
    }

    fun toJson(): JSONObject = JSONObject().put("v", 1).put("host", host).put("port", port)
        .put("pin", pin).put(if (paired) "token" else "pair", credential)

    companion object {
        fun parse(obj: JSONObject, stored: Boolean = false): Endpoint {
            require(obj.getInt("v") == 1)
            return Endpoint(obj.getString("host"), obj.getInt("port"), obj.getString("pin"),
                obj.getString(if (stored) "token" else "pair")).also { require(it.paired == stored) }
        }
    }

    fun discover(bind: (DatagramSocket) -> Unit): Endpoint? = runCatching {
        DatagramSocket().use { sock ->
            bind(sock)
            sock.broadcast = true
            val msg = "MOTIONLAB/1".toByteArray()
            sock.send(DatagramPacket(msg, msg.size, InetAddress.getByName("255.255.255.255"), port))
            val packet = DatagramPacket(ByteArray(1024), 1024)
            val until = System.nanoTime() + 1_400_000_000L
            while (System.nanoTime() < until) {
                sock.soTimeout = ((until - System.nanoTime()) / 1_000_000L).coerceIn(1, 1400).toInt()
                packet.length = packet.data.size
                sock.receive(packet)
                val obj = runCatching { JSONObject(String(packet.data, 0, packet.length, Charsets.UTF_8)) }.getOrNull() ?: continue
                if (obj.optInt("v") != 1 || obj.optString("pin") != pin) continue
                return@use copy(host = packet.address.hostAddress!!, port = obj.optInt("port", port))
            }
            null
        }
    }.getOrNull()
}

internal class PeerError(val notice: String) : IOException()

internal class Wire(endpoint: Endpoint, connect: (Socket, String, Int) -> Unit) : Closeable {
    // The exact certificate fingerprint is established out of band, never by IP or a first connection.
    private val socket: SSLSocket
    private val input: BufferedInputStream

    init {
        val tm = object : X509TrustManager {
            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
            override fun checkClientTrusted(chain: Array<X509Certificate>, authType: String) {
                throw CertificateException("Unexpected peer role")
            }
            override fun checkServerTrusted(chain: Array<X509Certificate>, authType: String) {
                val leaf = chain.firstOrNull() ?: throw CertificateException("No identity")
                if (leaf.encoded.sha256() != endpoint.pin) throw CertificateException("Controller changed")
                leaf.checkValidity()
            }
        }
        val ctx = SSLContext.getInstance("TLS")
        ctx.init(null, arrayOf(tm), null)
        val raw = Socket()
        try {
            connect(raw, endpoint.host, endpoint.port)
            raw.tcpNoDelay = true
            raw.soTimeout = 8_000
            socket = ctx.socketFactory.createSocket(raw, endpoint.host, endpoint.port, true) as SSLSocket
            socket.enabledProtocols = socket.supportedProtocols.filter { it == "TLSv1.2" || it == "TLSv1.3" }.toTypedArray()
            socket.startHandshake()
            input = BufferedInputStream(socket.inputStream, 16 * 1024)
        } catch (e: Exception) {
            raw.close()
            throw e
        }
    }

    fun timeout(ms: Int) { socket.soTimeout = ms }
    @Synchronized fun send(json: JSONObject) {
        socket.outputStream.write((json.toString() + "\n").toByteArray())
    }

    fun read(): JSONObject {
        val line = ByteArrayOutputStream()
        while (line.size() < 64 * 1024) {
            val c = input.read()
            if (c == -1) throw EOFException()
            if (c == 10) {
                val obj = JSONObject(line.toString("UTF-8"))
                if (obj.optString("type") == "error") throw PeerError(obj.optString("message", "电脑拒绝连接").take(150))
                return obj
            }
            line.write(c)
        }
        throw IOException("Control message too large")
    }

    fun login(peer: Endpoint, device: String, model: String, os: String, transfer: Boolean): Endpoint {
        val hello = message("hello").put("v", 1).put("device", device)
            .put("name", model).put("model", model).put("os", os)
            .put(if (peer.paired) "token" else "pair", peer.credential)
            .put("channel", if (transfer) "transfer" else "control")
        send(hello)
        val answer = read()
        require(answer.getString("type") == "welcome")
        return peer.copy(credential = answer.optString("token", peer.credential)).also { require(it.paired) }
    }

    override fun close() = socket.close()
}

internal fun directConnect(socket: Socket, host: String, port: Int) {
    socket.connect(InetSocketAddress(host, port), 3_000)
}
