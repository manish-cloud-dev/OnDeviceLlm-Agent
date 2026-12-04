package com.offline.llm.agent

import android.app.Notification
import android.content.Context
import android.service.notification.NotificationListenerService
import android.service.notification.StatusBarNotification
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class AgentNotificationListener : NotificationListenerService() {

    companion object {
        private val WHATSAPP_PACKAGES = setOf("com.whatsapp", "com.whatsapp.w4b")
        private const val CACHE_FILE = "whatsapp_cache.json"

        fun readCachedWhatsAppMessages(context: Context, limit: Int = 5): JSONArray {
            val file = File(context.filesDir, CACHE_FILE)
            if (!file.exists()) return JSONArray()
            return try {
                val content = file.readText()
                if (content.isBlank()) return JSONArray()
                val arr = JSONArray(content)
                val out = JSONArray()
                val start = (arr.length() - limit).coerceAtLeast(0)
                for (i in start until arr.length()) {
                    out.put(arr.getJSONObject(i))
                }
                out
            } catch (_: Exception) {
                JSONArray()
            }
        }
    }

    override fun onNotificationPosted(sbn: StatusBarNotification?) {
        try {
            val pkg = sbn?.packageName ?: return
            if (pkg !in WHATSAPP_PACKAGES) return

            val notification = sbn.notification ?: return
            if ((notification.flags and Notification.FLAG_GROUP_SUMMARY) != 0) return

            val extras = notification.extras ?: return
            val sender = extras.getCharSequence(Notification.EXTRA_TITLE)?.toString()?.trim().orEmpty()
            val bigText = extras.getCharSequence(Notification.EXTRA_BIG_TEXT)?.toString()?.trim()
            val shortText = extras.getCharSequence(Notification.EXTRA_TEXT)?.toString()?.trim()
            val body = (bigText ?: shortText).orEmpty()

            if (sender.isEmpty() && body.isEmpty()) return

            saveMessage(sender, body.take(240), sbn.postTime)
        } catch (_: Exception) {
            // Never allow malformed notification extras to crash the listener process
        }
    }

    @Synchronized
    private fun saveMessage(sender: String, text: String, timestamp: Long) {
        try {
            if (!filesDir.exists()) filesDir.mkdirs()
            val file = File(filesDir, CACHE_FILE)
            val arr = try {
                if (file.exists()) JSONArray(file.readText()) else JSONArray()
            } catch (_: Exception) {
                JSONArray()
            }

            val timeStr = SimpleDateFormat("HH:mm", Locale.getDefault()).format(Date(timestamp))
            val entry = JSONObject().apply {
                put("from", sender)
                put("message", text)
                put("time", timeStr)
            }
            arr.put(entry)

            val trimmed = JSONArray()
            val start = (arr.length() - 12).coerceAtLeast(0)
            for (i in start until arr.length()) {
                trimmed.put(arr.getJSONObject(i))
            }

            // Atomic write so main LLM process never reads a half-written JSON file
            val tmpFile = File(filesDir, "$CACHE_FILE.tmp")
            tmpFile.writeText(trimmed.toString())
            if (!tmpFile.renameTo(file)) {
                file.writeText(trimmed.toString())
                tmpFile.delete()
            }
        } catch (_: Exception) {
            // Ignore transient storage errors safely
        }
    }
}
