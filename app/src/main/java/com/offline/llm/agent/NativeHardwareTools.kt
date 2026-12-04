package com.offline.llm.agent

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Environment
import android.os.StatFs
import android.provider.Settings
import org.json.JSONObject

class NativeHardwareTools(private val context: Context) {

    fun executeTool(toolName: String): String {
        return when (toolName.trim()) {
            "get_device_status" -> getDeviceStatus()
            "check_storage" -> checkStorage()
            "get_whatsapp_messages" -> getWhatsAppMessages()
            else -> JSONObject().apply {
                put("error", "Unknown tool: $toolName")
            }.toString()
        }
    }

    private fun getDeviceStatus(): String {
        val batteryIntent = context.registerReceiver(
            null,
            IntentFilter(Intent.ACTION_BATTERY_CHANGED)
        )
        val level = batteryIntent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
        val scale = batteryIntent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
        val batteryPct = if (level >= 0 && scale > 0) (level * 100) / scale else -1

        return JSONObject().apply {
            put("device_model", "${Build.MANUFACTURER} ${Build.MODEL}")
            put("android_sdk", Build.VERSION.SDK_INT)
            put("architecture", Build.SUPPORTED_ABIS.firstOrNull() ?: "arm64-v8a")
            put("battery_percent", batteryPct)
        }.toString()
    }

    private fun checkStorage(): String {
        val path = Environment.getDataDirectory()
        val stat = StatFs(path.path)
        val availableBytes = stat.availableBlocksLong * stat.blockSizeLong
        val totalBytes = stat.blockCountLong * stat.blockSizeLong

        return JSONObject().apply {
            put("free_storage_gb", String.format("%.2f", availableBytes / (1024.0 * 1024.0 * 1024.0)))
            put("total_storage_gb", String.format("%.2f", totalBytes / (1024.0 * 1024.0 * 1024.0)))
        }.toString()
    }

    private fun getWhatsAppMessages(): String {
        val enabledListeners = Settings.Secure.getString(
            context.contentResolver,
            "enabled_notification_listeners"
        ).orEmpty()
        val myComponent = ComponentName(context, AgentNotificationListener::class.java).flattenToString()
        val hasPermission = enabledListeners.contains(myComponent)

        val messages = AgentNotificationListener.readCachedWhatsAppMessages(context, limit = 5)
        return JSONObject().apply {
            put("listener_enabled", hasPermission)
            put("count", messages.length())
            put("messages", messages)
            if (!hasPermission) {
                put("note", "Enable Notification Access for Offline LLM Agent in Android Settings")
            }
        }.toString()
    }
}
