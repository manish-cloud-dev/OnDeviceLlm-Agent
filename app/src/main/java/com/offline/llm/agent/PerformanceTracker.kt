package com.offline.llm.agent

import android.os.SystemClock

data class PerfMetrics(
    val ttftMs: Long = 0L,
    val tokensPerSec: Double = 0.0,
    val totalTokens: Int = 0
)

class PerformanceTracker {
    private var startTimeMs = 0L
    private var firstTokenTimeMs = 0L
    private var tokenCount = 0

    fun start() {
        startTimeMs = SystemClock.elapsedRealtime()
        firstTokenTimeMs = 0L
        tokenCount = 0
    }

    fun recordToken(): PerfMetrics {
        val now = SystemClock.elapsedRealtime()
        if (tokenCount == 0) {
            firstTokenTimeMs = now
        }
        tokenCount++

        val ttft = (firstTokenTimeMs - startTimeMs).coerceAtLeast(1L)
        val decodeDurationSec = ((now - firstTokenTimeMs).coerceAtLeast(1L)) / 1000.0
        val tps = if (tokenCount > 1) (tokenCount - 1) / decodeDurationSec else 0.0

        return PerfMetrics(
            ttftMs = ttft,
            tokensPerSec = tps,
            totalTokens = tokenCount
        )
    }
}
