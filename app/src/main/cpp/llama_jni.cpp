#include <jni.h>
#include <string>
#include <vector>
#include <atomic>
#include <algorithm>
#include <thread>
#include <cstdio>
#include <android/log.h>
#include "llama.h"
#include "ggml-backend.h"

#define TAG "LlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static llama_model *g_model = nullptr;
static llama_context *g_ctx = nullptr;
static std::atomic<bool> g_backend_ready{false};
static std::atomic<bool> g_abort{false};

static void ensure_backend_initialized() {
    bool expected = false;
    if (g_backend_ready.compare_exchange_strong(expected, true)) {
        ggml_backend_load_all();
        llama_backend_init();
        LOGI("llama & ggml backends initialized");
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_nativeInitBackend(JNIEnv *, jobject) {
    ensure_backend_initialized();
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_nativeStopGeneration(JNIEnv *, jobject) {
    g_abort.store(true);
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_nativeUnloadModel(JNIEnv *, jobject) {
    g_abort.store(true);
    if (g_ctx) {
        llama_free(g_ctx);
        g_ctx = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    LOGI("Model and context unloaded");
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_nativeLoadModel(
        JNIEnv *env, jobject, jstring modelPath) {
    ensure_backend_initialized();

    if (!modelPath) {
        LOGE("modelPath is null");
        return JNI_FALSE;
    }

    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }

    const char *rawPath = env->GetStringUTFChars(modelPath, nullptr);
    std::string path(rawPath ? rawPath : "");
    if (rawPath) env->ReleaseStringUTFChars(modelPath, rawPath);

    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        LOGE("Cannot open GGUF file at path: %s", path.c_str());
        return JNI_FALSE;
    }
    std::fclose(fp);

    LOGI("Loading GGUF from: %s", path.c_str());
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;

    g_model = llama_model_load_from_file(path.c_str(), mparams);
    if (!g_model) {
        LOGE("llama_model_load_from_file returned null for: %s", path.c_str());
        return JNI_FALSE;
    }

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    int threads = std::clamp(hw / 2, 2, 4);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 256;
    cparams.n_ubatch = 256;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        LOGE("llama_init_from_model failed (check RAM / n_ctx)");
        llama_model_free(g_model);
        g_model = nullptr;
        return JNI_FALSE;
    }

    LOGI("Model and context ready. Active threads: %d", threads);
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_nativeGenerate(
        JNIEnv *env, jobject, jstring promptStr, jint maxTokens, jobject callback) {
    if (!g_model || !g_ctx || !promptStr || !callback) {
        LOGE("Invalid state or null arguments in nativeGenerate");
        return;
    }

    g_abort.store(false);
    llama_memory_clear(llama_get_memory(g_ctx), true);

    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onTokenId = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V");
    if (!onTokenId) {
        LOGE("onToken(String) method not found on callback");
        return;
    }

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
    if (n_tokens <= 0) {
        LOGE("Prompt tokenization returned 0 tokens");
        return;
    }
    tokens.resize(n_tokens);
    LOGI("Prompt tokenized: %d tokens", n_tokens);

    llama_batch batch = llama_batch_init(256, 0, 1);

    for (int i = 0; i < n_tokens; i += 256) {
        if (g_abort.load()) {
            llama_batch_free(batch);
            return;
        }
        int chunk = std::min(256, n_tokens - i);
        batch.n_tokens = chunk;
        for (int j = 0; j < chunk; ++j) {
            batch.token[j] = tokens[i + j];
            batch.pos[j] = i + j;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = (i + j == n_tokens - 1) ? 1 : 0;
        }
        if (llama_decode(g_ctx, batch) != 0) {
            LOGE("llama_decode failed during prompt prefill");
            llama_batch_free(batch);
            return;
        }
    }
    LOGI("Prompt prefill complete; starting token generation");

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

        if (llama_decode(g_ctx, batch) != 0) {
            LOGE("llama_decode failed at step %d", step);
            break;
        }
    }

    llama_batch_free(batch);
    llama_sampler_free(sampler);
}
