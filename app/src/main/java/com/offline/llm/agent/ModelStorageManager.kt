package com.offline.llm.agent

import android.content.Context
import android.os.Environment
import java.io.File

data class LocalModelFile(
    val name: String,
    val path: String,
    val sizeMb: Long
)

class ModelStorageManager(private val context: Context) {

    fun scanAvailableModels(): List<LocalModelFile> {
        val searchDirs = listOfNotNull(
            File(context.getExternalFilesDir(null), "models"),
            File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "models"),
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        )

        // Ensure app-specific folder exists so users have an easy drop-in target
        searchDirs.firstOrNull()?.mkdirs()

        return searchDirs
            .filter { it.exists() && it.isDirectory }
            .flatMap { dir -> dir.listFiles()?.toList().orEmpty() }
            .filter { it.isFile && it.name.endsWith(".gguf", ignoreCase = true) }
            .distinctBy { it.canonicalPath }
            .map { file ->
                LocalModelFile(
                    name = file.name,
                    path = file.absolutePath,
                    sizeMb = file.length() / (1024L * 1024L)
                )
            }
            .sortedBy { it.name }
    }
}
