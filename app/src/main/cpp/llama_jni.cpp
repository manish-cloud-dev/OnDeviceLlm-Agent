#include <jni.h>
#include <string>
#include <vector>
#include <atomic>
#include <mutex>
#include <algorithm>
#include <cstdio>
#include <malloc.h>
#include <sys/stat.h>
#include <android/log.h>
#include "llama.h"

#define TAG "LlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static llama_model *g_model = nullptr;
static llama_context *g_ctx = nullptr;
static std::mutex g_engine_mutex;
static std::atomic<bool> g_backend_ready{false};
static std::atomic<bool> g_abort{false};

static void purge_native_heap() {
#if defined(__ANDROID__)
    mallopt(M_PURGE, 0);
#endif
}

static void ensure_backend_initialized() {
    bool expected = false;
    if (g_backend_ready.compare_exchange_strong(expected, true)) {
        llama_backend_init();
        LOGI("llama_backend_init completed");
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_initBackend(JNIEnv *, jobject) {
    ensure_backend_initialized();
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_getBackendInfo(JNIEnv *env, jobject) {
    ensure_backend_initialized();
#if defined(__aarch64__)
    return env->NewStringUTF("ARM64 NEON / SIMD");
#else
    return env->NewStringUTF("CPU Generic");
#endif
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_stopGeneration(JNIEnv *, jobject) {
    g_abort.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_unloadModel(JNIEnv *, jobject) {
    g_abort.store(true);
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    if (g_backend_ready.exchange(false)) {
        llama_backend_free();
    }
    purge_native_heap();
    LOGI("Model, context, and Bionic heap completely purged");
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_loadModel(
        JNIEnv *env, jobject, jstring modelPath, jint nCtx, jint nThreads) {
    g_abort.store(true);
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    ensure_backend_initialized();

    if (!modelPath) return JNI_FALSE;
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
    purge_native_heap();
    const char *rawPath = env->GetStringUTFChars(modelPath, nullptr);
    std::string path(rawPath ? rawPath : "");
    if (rawPath) env->ReleaseStringUTFChars(modelPath, rawPath);

    struct stat st {};
    if (stat(path.c_str(), &st) != 0 || st.st_size <= 0) {
        LOGE("Cannot access GGUF file: %s", path.c_str());
        return JNI_FALSE;
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    g_model = llama_model_load_from_file(path.c_str(), mparams);
    if (!g_model) {
        LOGE("llama_model_load_from_file failed for: %s", path.c_str());
        return JNI_FALSE;
    }

    int safeThreads = std::clamp(static_cast<int>(nThreads), 1, 4);
    int safeCtx = std::max(512, static_cast<int>(nCtx));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = safeCtx;
    cparams.n_batch = 256;
    cparams.n_ubatch = 256;
    cparams.n_threads = safeThreads;
    cparams.n_threads_batch = safeThreads;

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        LOGE("llama_init_from_model failed");
        llama_model_free(g_model);
        g_model = nullptr;
        purge_native_heap();
        return JNI_FALSE;
    }

    LOGI("Loaded GGUF (n_ctx=%d, threads=%d)", safeCtx, safeThreads);
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_generateStream(
        JNIEnv *env, jobject, jstring promptStr, jint maxTokens, jobject callback) {
    std::lock_guard<std::mutex> lock(g_engine_mutex);
    if (!g_model || !g_ctx || !promptStr || !callback) return;

    g_abort.store(false);
    llama_memory_clear(llama_get_memory(g_ctx), true);

    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onTokenId = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V");
    if (!onTokenId) return;

    const char *rawPrompt = env->GetStringUTFChars(promptStr, nullptr);
    std::string prompt(rawPrompt ? rawPrompt : "");
    if (rawPrompt) env->ReleaseStringUTFChars(promptStr, rawPrompt);

    const llama_vocab *vocab = llama_model_get_vocab(g_model);
    std::vector<llama_token> tokens(prompt.size() + 32);
    int n_tokens = llama_tokenize(
            vocab, prompt.c_str(), static_cast<int>(prompt.size()),
            tokens.data(), static_cast<int>(tokens.size()), true, true);
    if (n_tokens < 0) {
        tokens.resize(-n_tokens);
        n_tokens = llama_tokenize(
                vocab, prompt.c_str(), static_cast<int>(prompt.size()),
                tokens.data(), static_cast<int>(tokens.size()), true, true);
    }
    if (n_tokens <= 0) return;
    tokens.resize(n_tokens);

    llama_batch batch = llama_batch_init(256, 0, 1);
    for (int i = 0; i < n_tokens; i += 256) {
        if (g_abort.load()) { llama_batch_free(batch); return; }
        int chunk = std::min(256, n_tokens - i);
        batch.n_tokens = chunk;
        for (int j = 0; j < chunk; ++j) {
            batch.token[j] = tokens[i + j];
            batch.pos[j] = i + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = (i + j == n_tokens - 1) ? 1 : 0;
        }
        if (llama_decode(g_ctx, batch) != 0) { llama_batch_free(batch); return; }
    }

    llama_sampler *sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.6f));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(42));

    std::string utf8_buf;
    int cur_pos = n_tokens;

    for (int step = 0; step < maxTokens; ++step) {
        if (g_abort.load()) break;
        llama_token id = llama_sampler_sample(sampler, g_ctx, -1);
        if (llama_vocab_is_eog(vocab, id)) break;

        char piece[128];
        int len = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, true);
        if (len > 0) {
            utf8_buf.append(piece, len);
            jstring jTok = env->NewStringUTF(utf8_buf.c_str());
            if (env->ExceptionCheck()) {
                env->ExceptionClear();
            } else if (jTok) {
                env->CallVoidMethod(callback, onTokenId, jTok);
                env->DeleteLocalRef(jTok);
                utf8_buf.clear();
            }
        }

        batch.n_tokens = 1;
        batch.token[0] = id;
        batch.pos[0] = cur_pos++;
        batch.n_seq_id[0] = 1;
        batch.seq_id[0][0] = 0;
        batch.logits[0] = 1;
        if (llama_decode(g_ctx, batch) != 0) break;
    }

    llama_batch_free(batch);
    llama_sampler_free(sampler);
}
