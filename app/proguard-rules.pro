-keep class com.offline.llm.agent.NativeLlamaEngine {
    native <methods>;
}
-keep interface com.offline.llm.agent.LlamaTokenCallback {
    *;
}
-keepclassmembers class * implements com.offline.llm.agent.LlamaTokenCallback {
    *;
}

