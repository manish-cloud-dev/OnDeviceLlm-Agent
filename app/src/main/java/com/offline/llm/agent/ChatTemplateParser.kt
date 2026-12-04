package com.offline.llm.agent

enum class PromptFormat {
    CHATML,
    LLAMA3
}

data class AgentMessage(
    val role: String, // "system", "user", "assistant", "tool"
    val content: String
)

object ChatTemplateParser {

    fun detectFormat(modelName: String): PromptFormat {
        val lower = modelName.lowercase()
        return if (
            lower.contains("llama-3") ||
            lower.contains("llama3") ||
            lower.contains("dhir")
        ) {
            PromptFormat.LLAMA3
        } else {
            PromptFormat.CHATML
        }
    }

    fun buildPrompt(messages: List<AgentMessage>, format: PromptFormat): String {
        val sb = StringBuilder()
        when (format) {
            PromptFormat.CHATML -> {
                for (msg in messages) {
                    val mappedRole = if (msg.role == "tool") "user" else msg.role
                    val text = if (msg.role == "tool") "Tool Observation:\n${msg.content}" else msg.content
                    sb.append("<|im_start|>").append(mappedRole).append("\n")
                    sb.append(text).append("<|im_end|>\n")
                }
                sb.append("<|im_start|>assistant\n")
            }

            PromptFormat.LLAMA3 -> {
                sb.append("<|begin_of_text|>")
                for (msg in messages) {
                    val mappedRole = if (msg.role == "tool") "ipython" else msg.role
                    sb.append("<|start_header_id|>").append(mappedRole).append("<|end_header_id|>\n\n")
                    sb.append(msg.content).append("<|eot_id|>")
                }
                sb.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            }
        }
        return sb.toString()
    }
}
