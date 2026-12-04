package com.offline.llm.agent

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.flowOn
import kotlinx.coroutines.withContext

class NativeLlamaEngine {

    companion object {
        init {
            System.loadLibrary("llama_jni")
        }
    }

    private var isInitialized = false

    external fun initBackend()
    external fun getBackendInfo(): String
    external fun loadModel(modelPath: String, nCtx: Int, nThreads: Int): Boolean
    external fun generateStream(prompt: String, maxTokens: Int, callback: LlamaTokenCallback)
    external fun stopGeneration()
    external fun unloadModel()

    suspend fun initializeIfNeeded() = withContext(Dispatchers.IO) {
        if (!isInitialized) {
            initBackend()
            isInitialized = true
        }
    }

    suspend fun load(path: String, contextSize: Int = 1024): Boolean = withContext(Dispatchers.IO) {
        initializeIfNeeded()
        // Cap at 4 threads to target big performance cores and prevent RAM/thermal spikes
        val optimalThreads = Runtime.getRuntime().availableProcessors().coerceIn(2, 4)
        loadModel(path, contextSize, optimalThreads)
    }

    fun streamCompletion(prompt: String, maxTokens: Int = 256): Flow<String> = callbackFlow {
        val callback = LlamaTokenCallback { token ->
            trySend(token)
        }
        generateStream(prompt, maxTokens, callback)
        close()
        awaitClose {
            stopGeneration()
        }
    }.flowOn(Dispatchers.IO)
}
