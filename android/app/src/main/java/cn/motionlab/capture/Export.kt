package cn.motionlab.capture

import android.content.ContentResolver
import android.net.Uri
import android.provider.DocumentsContract
import java.io.File
import java.security.MessageDigest

/** Export only recording evidence. Do not include owner pins, authentication or internal state. */
internal fun export(cr: ContentResolver, tree: Uri, library: Recordings, dir: File) {
    val complete = library.complete(dir)
    val files = if (complete) {
        library.manifest(dir)
        items + "manifest.json"
    } else {
        dir.listFiles().orEmpty().filter { it.isFile && !it.name.startsWith(".") }.map { it.name }
    }
    require(files.isNotEmpty())
    val root = DocumentsContract.buildDocumentUriUsingTree(tree, DocumentsContract.getTreeDocumentId(tree))
    val folder = checkNotNull(DocumentsContract.createDocument(cr, root, DocumentsContract.Document.MIME_TYPE_DIR, dir.name))
    for (name in files) {
        val source = File(dir, name)
        val mime = when (source.extension) {
            "mp4" -> "video/mp4"
            "json" -> "application/json"
            else -> "application/octet-stream"
        }
        val dest = checkNotNull(DocumentsContract.createDocument(cr, folder, mime, name))
        val digest = MessageDigest.getInstance("SHA-256")
        val buffer = ByteArray(128 * 1024)
        source.inputStream().use { input ->
            checkNotNull(cr.openOutputStream(dest)).use { output ->
                while (true) {
                    val n = input.read(buffer)
                    if (n < 0) break
                    output.write(buffer, 0, n)
                    digest.update(buffer, 0, n)
                }
            }
        }
        val expected = digest.digest()
        checkNotNull(cr.openInputStream(dest)).use { input ->
            while (true) {
                val n = input.read(buffer)
                if (n < 0) break
                digest.update(buffer, 0, n)
            }
        }
        check(digest.digest().contentEquals(expected))
    }
}
