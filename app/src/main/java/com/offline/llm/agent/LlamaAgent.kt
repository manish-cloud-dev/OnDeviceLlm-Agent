package com.offline.llm.agent

import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.json.JSONObject

sealed class AgentEvent {
    data class Token(val text: String, val metrics: PerfMetrics) : AgentEvent()
    data class ToolCall(val toolName: String, val result: String) : AgentEvent()
    data class Error(val message: String) : AgentEvent()
    data object Completed : AgentEvent()
}

class LlamaAgent(
    private val engine: NativeLlamaEngine,
    private val tools: NativeHardwareTools,
    private val memoryGuardian: MemoryGuardian
) {
    private val agentSystemPrompt = """
You are an offline Android AI agent. You can inspect the device and WhatsApp messages using JSON tool calls.
Available tools:
- {"tool": "get_device_status"} -> Returns battery percentage, Android SDK, and CPU architecture.
- {"tool": "check_storage"} -> Returns available and total internal storage in GB.
- {"tool": "get_whatsapp_messages"} -> Returns recent incoming WhatsApp messages (sender, message, time).

To use a tool, output ONLY a single JSON object like {"tool": "get_whatsapp_messages"} and stop.
Otherwise, answer the user directly and concisely.
""".trimIndent()

    private val chatOnlySystemPrompt = """
You are a helpful, accurate, and concise offline AI assistant. Answer the user's questions clearly and naturally.
""".trimIndent()

    fun runTask(
        history: List<AgentMessage>,
        format: PromptFormat,
        agentMode: Boolean = true,
        maxSteps: Int = 4
    ): Flow<AgentEvent> = flow {
        val activeSystemPrompt = if (agentMode) agentSystemPrompt else chatOnlySystemPrompt
        val workingHistory = mutableListOf(AgentMessage("system", activeSystemPrompt))
        workingHistory.addAll(history)

        val tracker = PerformanceTracker()
        val effectiveSteps = if (agentMode) maxSteps else 1

        for (step in 1..effectiveSteps) {
            val mem = memoryGuardian.checkMemory()
            if (!mem.isSafeToRun) {
                emit(AgentEvent.Error("Low RAM (${mem.availableMb} MB free < 450 MB floor). Halting safely."))
                return@flow
            }

            val prompt = ChatTemplateParser.buildPrompt(workingHistory, format)
            val stepBuffer = StringBuilder()
            tracker.start()

            engine.streamCompletion(prompt, maxTokens = 384).collect { token ->
                val clean = token
                    .replace("<|im_end|>", "")
                    .replace("<|eot_id|>", "")
                if (clean.isNotEmpty()) {
                    stepBuffer.append(clean)
                    emit(AgentEvent.Token(clean, tracker.recordToken()))
                }
            }

            if (!agentMode) {
                emit(AgentEvent.Completed)
                return@flow
            }

            val fullResponse = stepBuffer.toString().trim()
            val requestedTool = extractToolName(fullResponse)

            if (requestedTool != null) {
                val observation = tools.executeTool(requestedTool)
                emit(AgentEvent.ToolCall(requestedTool, observation))
                workingHistory.add(AgentMessage("assistant", fullResponse))
                workingHistory.add(AgentMessage("tool", observation))
            } else {
                emit(AgentEvent.Completed)
                return@flow
            }
        }
        emit(AgentEvent.Completed)
    }

    private fun extractToolName(text: String): String? {
        val start = text.indexOf('{')
        val end = text.lastIndexOf('}')
        if (start == -1 || end <= start) return null
        return try {
            val json = JSONObject(text.substring(start, end + 1))
            if (json.has("tool")) json.getString("tool") else null
        } catch (_: Exception) {
            null
        }
    }
}
