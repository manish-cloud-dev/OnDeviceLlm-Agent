package com.offline.llm.agent

import android.app.ActivityManager
import android.content.Context

data class MemoryStatus(
    val availableMb: Long,
    val totalMb: Long,
    val isLowMemory: Boolean,
    val isSafeToRun: Boolean
)

class MemoryGuardian(private val context: Context) {

    companion object {
        const val MIN_SAFE_AVAILABLE_MB = 450L
    }

    fun checkMemory(): MemoryStatus {
        val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        activityManager.getMemoryInfo(memInfo)

        val availMb = memInfo.availMem / (1024L * 1024L)
        val totalMb = memInfo.totalMem / (1024L * 1024L)
        val safe = !memInfo.lowMemory && availMb >= MIN_SAFE_AVAILABLE_MB

        return MemoryStatus(
            availableMb = availMb,
            totalMb = totalMb,
            isLowMemory = memInfo.lowMemory,
            isSafeToRun = safe
        )
    }
}
