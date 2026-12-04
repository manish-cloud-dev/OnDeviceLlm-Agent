package com.offline.llm.agent

import android.content.Context
import android.net.Uri
import android.os.Environment
import android.provider.OpenableColumns
import java.io.File
import java.io.FileOutputStream

data class LocalModelFile(
    val name: String,
    val path: String,
    val sizeMb: Long
)

class ModelStorageManager(private val context: Context) {

    fun getAppModelsDir(): File {
        val dir = File(context.getExternalFilesDir(null), "models")
        if (!dir.exists()) dir.mkdirs()
        return dir
    }

    fun scanAvailableModels(): List<LocalModelFile> {
        val searchDirs = listOfNotNull(
            getAppModelsDir(),
            File("/storage/emulated/0/Download/models"),
            File("/storage/emulated/0/Download"),
            File(Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS), "models"),
            Environment.getExternalStoragePublicDirectory(Environment.DIRECTORY_DOWNLOADS)
        )

        return searchDirs
            .filter { it.exists() && it.isDirectory && it.canRead() }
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

    fun importModelFromUri(uri: Uri): LocalModelFile? {
        val fileName = queryFileName(uri) ?: "imported_model.gguf"
        val destFile = File(getAppModelsDir(), fileName)

        context.contentResolver.openInputStream(uri)?.use { input ->
            FileOutputStream(destFile).use { output ->
                input.copyTo(output, bufferSize = 65536)
            }
        } ?: return null

        return LocalModelFile(
            name = destFile.name,
            path = destFile.absolutePath,
            sizeMb = destFile.length() / (1024L * 1024L)
        )
    }

    private fun queryFileName(uri: Uri): String? {
        context.contentResolver.query(uri, null, null, null, null)?.use { cursor ->
            val nameIndex = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
            if (cursor.moveToFirst() && nameIndex >= 0) {
                return cursor.getString(nameIndex)
            }
        }
        return uri.lastPathSegment?.substringAfterLast('/')
    }
}
