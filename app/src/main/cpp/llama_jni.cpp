#include <jni.h>
#include <string>
#include <vector>
#include <atomic>
#include <android/log.h>
#include "llama.h"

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
    mparams.use_mmap = true;
    mparams.use_mlock = false;

    g_model = llama_model_load_from_file(path, mparams);
    env->ReleaseStringUTFChars(jModelPath, path);

    if (!g_model) {
        LOGE("Failed to load GGUF model");
        return JNI_FALSE;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(nCtx);
    cparams.n_batch = 512;
    cparams.n_threads = nThreads;
    cparams.n_threads_batch = nThreads;

    g_ctx = llama_init_from_model(g_model, cparams);
    if (!g_ctx) {
        llama_model_free(g_model);
        g_model = nullptr;
        LOGE("Failed to create llama context");
        return JNI_FALSE;
    }

    LOGI("Model loaded with mmap enabled (n_ctx=%d)", nCtx);
    return JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_stopGeneration(JNIEnv*, jobject) {
    g_stop_requested.store(true);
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
    if (n_tokens < 0) return;
    tokens.resize(n_tokens);

    jclass cbClass = env->GetObjectClass(callback);
    jmethodID onTokenMethod = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V");

    llama_sampler* sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

    llama_batch batch = llama_batch_get_one(tokens.data(), tokens.size());
    if (llama_decode(g_ctx, batch) != 0) {
        llama_sampler_free(sampler);
        return;
    }

    int generated = 0;
    while (generated < maxTokens && !g_stop_requested.load()) {
        llama_token new_token = llama_sampler_sample(sampler, g_ctx, -1);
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

        batch = llama_batch_get_one(&new_token, 1);
        if (llama_decode(g_ctx, batch) != 0) break;
        generated++;
    }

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
