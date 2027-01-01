package cn.motionlab.capture

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.security.MessageDigest

internal val items = listOf("video.mp4", "meta.json", "frames.jsonl")

private fun File.hashFile(): String {
    val digest = MessageDigest.getInstance("SHA-256")
    val buf = ByteArray(128 * 1024)
    inputStream().buffered().use { src ->
        while (true) {
            val n = src.read(buf)
            if (n < 0) break
            digest.update(buf, 0, n)
        }
    }
    return digest.digest().hex()
}

/** Private, append-only directories. The owner is fixed before the recorder touches disk. */
internal class Recordings(private val root: File, val device: String) {
    fun start(id: String, pin: String): File {
        require(id.matches(idPattern) && pin.matches(digestPattern))
        val dir = File(root, id)
        check(dir.mkdirs())
        File(dir, ".owner").writeText(pin)
        return dir
    }

    fun find(id: String): File? =
        if (id.matches(idPattern)) File(root, id).takeIf { it.isDirectory } else null

    fun all() = root.listFiles()?.filter { it.isDirectory && it.name.matches(idPattern) }
        ?.sortedByDescending { File(it, ".owner").lastModified() }.orEmpty()

    fun owned(dir: File, pin: String) = runCatching { File(dir, ".owner").readText() == pin }.getOrDefault(false)
    fun complete(dir: File) = items.all { File(dir, it).length() > 0L }
    fun received(dir: File) = File(dir, ".received").exists()
    fun markReceived(dir: File) { File(dir, ".received").createNewFile() }
    fun retry(id: String, pin: String) {
        val dir = find(id) ?: return
        if (owned(dir, pin)) File(dir, ".received").delete()
    }

    @Synchronized fun manifest(dir: File): JSONObject {
        require(complete(dir))
        val file = File(dir, "manifest.json")
        if (file.exists()) {
            val existing = runCatching { JSONObject(file.readText()) }.getOrNull()
            if (existing != null && existing.optString("capture") == dir.name &&
                existing.optString("device") == device && existing.optJSONArray("files")?.length() == items.size)
                return existing
        }
        val files = JSONArray()
        for (name in items) {
            val source = File(dir, name)
            val size = source.length()
            val hash = source.hashFile()
            require(source.length() == size && size > 0)
            files.put(JSONObject().put("name", name).put("size", size).put("sha256", hash))
        }
        val result = JSONObject().put("capture", dir.name).put("device", device).put("files", files)
        val tmp = File(dir, ".manifest.tmp")
        tmp.writeText(result.toString())
        if (!tmp.renameTo(file)) throw IOException("Cannot publish manifest")
        return result
    }

    fun transfer(dir: File, peer: Endpoint, channel: Wire, active: () -> Boolean, progress: (Int) -> Unit) {
        require(owned(dir, peer.pin))
        val info = manifest(dir)
        val files = info.getJSONArray("files")
        val total = (0 until files.length()).sumOf { files.getJSONObject(it).getLong("size") }
        var sent = 0L
        val data = ByteArray(512 * 1024)
        channel.timeout(90_000)
        channel.send(message("offer").put("capture", dir.name).put("files", files))
        val reply = channel.read()
        require(reply.getString("type") == "resume")
        val offsets = reply.getJSONObject("offsets")
        items.forEachIndexed { index, name ->
            val file = File(dir, name)
            val size = files.getJSONObject(index).getLong("size")
            check(file.length() == size)
            var offset = offsets.getLong(name)
            require(offset in 0..size)
            sent += offset
            RandomAccessFile(file, "r").use { src ->
                src.seek(offset)
                while (offset < size) {
                    if (!active()) throw IOException("Transfer paused")
                    val count = minOf(data.size.toLong(), size - offset).toInt()
                    src.readFully(data, 0, count)
                    val chunk = if (count == data.size) data else data.copyOf(count)
                    channel.send(message("chunk").put("name", name).put("offset", offset)
                        .put("data", chunk.base64()).put("sha256", chunk.sha256()))
                    val ack = channel.read()
                    require(ack.getString("type") == "ack" && ack.getLong("offset") == offset + count)
                    offset += count
                    sent += count
                    progress((100L * sent / total).toInt())
                }
            }
        }
        channel.timeout(20 * 60 * 1000)
        channel.send(message("finish"))
        val done = channel.read()
        check(done.getString("type") == "received" && done.getString("capture") == dir.name)
        markReceived(dir)
    }
}
