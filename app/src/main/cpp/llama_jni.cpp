#include <jni.h>
#include <string>
#include <vector>
#include <atomic>
#include <android/log.h>
#include "llama.h"
#include "ggml.h"

#define LOG_TAG "LlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

static llama_model* g_model = nullptr;
static llama_context* g_ctx = nullptr;
static std::atomic<bool> g_stop_requested(false);

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_initBackend(JNIEnv* env, jobject) {
    llama_backend_init();
    LOGI("llama.cpp backend initialized");
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_getBackendInfo(JNIEnv* env, jobject) {
    // Compiled with GGML CPU ARM NEON/SIMD (Vulkan/OpenCL disabled in CMake)
    std::string info = "CPU (ARM64 NEON/SIMD)";
    if (g_model != nullptr) {
        int n_layers = llama_model_n_layer(g_model);
        info += " | Layers: " + std::to_string(n_layers);
    }
    return env->NewStringUTF(info.c_str());
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_loadModel(
        JNIEnv* env, jobject, jstring jModelPath, jint nCtx, jint nThreads) {
    if (g_ctx != nullptr) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }

    const char* path = env->GetStringUTFChars(jModelPath, nullptr);
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0; // Pure CPU execution

    g_model = llama_model_load_from_file(path, mparams);
    env->ReleaseStringUTFChars(jModelPath, path);

    if (!g_model) {
        LOGE("Failed to load GGUF model");
        return JNI_FALSE;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(nCtx);
    cparams.n_batch = 256;
    cparams.n_threads = nThreads;
    cparams.n_threads_batch = nThreads;

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        llama_model_free(g_model);
        g_model = nullptr;
        LOGE("Failed to create llama context");
        return JNI_FALSE;
    }

    LOGI("Model loaded on CPU (n_ctx=%d, threads=%d)", nCtx, nThreads);
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_stopGeneration(JNIEnv*, jobject) {
    g_stop_requested.store(true);
}

static void batch_add(llama_batch& batch, llama_token id, llama_pos pos, bool logits) {
    batch.token[batch.n_tokens] = id;
    batch.pos[batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = 1;
    batch.seq_id[batch.n_tokens][0] = 0;
    batch.logits[batch.n_tokens] = logits ? 1 : 0;
    batch.n_tokens++;
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_generateStream(
        JNIEnv* env, jobject, jstring jPrompt, jint maxTokens, jobject callback) {
    if (!g_model || !g_ctx) return;

    g_stop_requested.store(false);
    llama_memory_clear(llama_get_memory(g_ctx), true);

    const char* promptStr = env->GetStringUTFChars(jPrompt, nullptr);
    std::string prompt(promptStr);
    env->ReleaseStringUTFChars(jPrompt, promptStr);

    const llama_vocab* vocab = llama_model_get_vocab(g_model);
    std::vector<llama_token> tokens(prompt.size() + 32);
    int n_tokens = llama_tokenize(vocab, prompt.c_str(), prompt.size(), tokens.data(), tokens.size(), true, true);
    if (n_tokens <= 0) return;
    tokens.resize(n_tokens);

    int n_ctx = llama_n_ctx(g_ctx);
    if (n_tokens >= n_ctx - 16) {
        LOGE("Prompt too long for n_ctx");
        return;
    }

    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onTokenMethod = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V");

    llama_sampler* sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

    llama_batch batch = llama_batch_init(512, 0, 1);

    // Evaluate prompt tokens in chunks of 256
    int pos = 0;
    for (int i = 0; i < n_tokens; i += 256) {
        batch.n_tokens = 0;
        int chunk_end = std::min(i + 256, n_tokens);
        for (int j = i; j < chunk_end; j++) {
            bool is_last = (j == n_tokens - 1);
            batch_add(batch, tokens[j], pos++, is_last);
        }
        if (llama_decode(g_ctx, batch) != 0) {
            LOGE("llama_decode failed during prompt eval");
            llama_batch_free(batch);
            llama_sampler_free(sampler);
            return;
        }
    }

    int generated = 0;
    while (generated < maxTokens && pos < n_ctx && !g_stop_requested.load()) {
        llama_token new_token = llama_sampler_sample(sampler, g_ctx, batch.n_tokens - 1);
        if (llama_vocab_is_eog(vocab, new_token)) break;

        char buf[256];
        int len = llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, true);
        if (len > 0) {
            std::string piece(buf, len);
            jstring jPiece = env->NewStringUTF(piece.c_str());
            if (jPiece != nullptr) {
                env->CallVoidMethod(callback, onTokenMethod, jPiece);
                env->DeleteLocalRef(jPiece);
            }
        }

        batch.n_tokens = 0;
        batch_add(batch, new_token, pos++, true);
        if (llama_decode(g_ctx, batch) != 0) {
            LOGE("llama_decode failed during generation");
            break;
        }
        generated++;
    }

    llama_batch_free(batch);
    llama_sampler_free(sampler);
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_unloadModel(JNIEnv*, jobject) {
    g_stop_requested.store(true);
    if (g_ctx != nullptr) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
}
