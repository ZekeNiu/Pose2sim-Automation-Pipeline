package cn.motionlab.capture

import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import org.json.JSONObject
import java.security.KeyStore
import java.util.Base64
import java.util.UUID
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

internal class Identity(context: Context) {
    private val prefs = context.getSharedPreferences("capture", Context.MODE_PRIVATE)
    val remembered get() = prefs.contains("controller")
    val device = prefs.getString("id", null) ?: UUID.randomUUID().toString().replace("-", "").also {
        check(prefs.edit().putString("id", it).commit())
    }

    private fun key(): SecretKey {
        val alias = "motionlab.controller"
        val store = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        val remembered = store.getKey(alias, null)
        if (remembered is SecretKey) return remembered
        return KeyGenerator.getInstance("AES", "AndroidKeyStore").apply {
            init(KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE).build())
        }.generateKey()
    }

    @Synchronized fun save(endpoint: Endpoint) {
        require(endpoint.paired)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key())
        val payload = cipher.doFinal(endpoint.toJson().toString().toByteArray())
        check(prefs.edit().putString("controller", (cipher.iv + payload).base64()).commit())
    }

    @Synchronized fun load(): Endpoint? = runCatching {
        val raw = prefs.getString("controller", null) ?: return null
        val packet = Base64.getDecoder().decode(raw)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(128, packet, 0, 12))
        Endpoint.parse(JSONObject(String(cipher.doFinal(packet, 12, packet.size - 12), Charsets.UTF_8)), true)
    }.getOrNull()

    fun remember(status: JSONObject, owner: String) {
        prefs.edit().putString("last", status.toString()).putString("owner", owner).apply()
    }

    fun previous(pin: String): JSONObject? = runCatching {
        if (pin != prefs.getString("owner", null)) return null
        JSONObject(prefs.getString("last", null) ?: return null)
    }.getOrNull()

    @Synchronized fun forget() { prefs.edit().remove("controller").apply() }
}
