# OnDeviceLlm-Agent
On device llm agent

To build your Debug APK from a blank repository:
1. Initialize Git and add the llama.cpp submodule:
git submodule add https://$$@@://github.com app/src/main/cpp/llama.cpp
2. Place any quantized .gguf model (such as Qwen2.5-1.5B-Instruct-Q4_K_M.gguf) into /sdcard/Download/models/ on your Android 16 device.
3. Run ./gradlew assembleDebug (or push to GitHub to let .github/workflows/build-apk.yml compile app-debug.apk).
