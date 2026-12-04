package com.offline.llm.agent

fun interface LlamaTokenCallback {
    fun onToken(token: String)
}
