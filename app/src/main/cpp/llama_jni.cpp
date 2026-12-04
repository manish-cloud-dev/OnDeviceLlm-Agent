#include <jni.h>
#include <string>
#include <vector>
#include <atomic>
#include <algorithm>
#include <thread>
#include <android/log.h>
#include "llama.h"

#define TAG "LlamaJNI"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static llama_model *g_model = nullptr;
static llama_context *g_ctx = nullptr;
static std::atomic<bool> g_abort{false};

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_nativeInitBackend(JNIEnv *, jobject) {
    llama_backend_init();
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_nativeStopGeneration(JNIEnv *, jobject) {
    g_abort.store(true);
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_nativeLoadModel(
        JNIEnv *env, jobject, jstring modelPath) {
    if (g_ctx) { llama_free(g_ctx); g_ctx = nullptr; }
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }

    const char *path = env->GetStringUTFChars(modelPath, nullptr);
    llama_model_params mparams = llama_model_default_params();
    // mmap is enabled by default in llama_model_default_params()

    g_model = llama_model_load_from_file(path, mparams);
    env->ReleaseStringUTFChars(modelPath, path);

    if (!g_model) {
        LOGE("Failed to load GGUF model");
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
    LOGI("Model loaded. Active threads: %d", threads);
    return g_ctx != nullptr ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_offline_llm_agent_NativeLlamaEngine_nativeGenerate(
        JNIEnv *env, jobject, jstring promptStr, jint maxTokens, jobject callback) {
    if (!g_model || !g_ctx) {
        LOGE("Model or context is null");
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
    std::string prompt(rawPrompt);
    env->ReleaseStringUTFChars(promptStr, rawPrompt);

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
