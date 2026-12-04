package com.offline.llm.agent

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

data class AgentUiState(
    val models: List<LocalModelFile> = emptyList(),
    val selectedModel: LocalModelFile? = null,
    val isModelLoaded: Boolean = false,
    val isModelLoading: Boolean = false,
    val isGenerating: Boolean = false,
    val isAgentMode: Boolean = true,
    val messages: List<AgentMessage> = emptyList(),
    val statusText: String = "Tap 'Pick .gguf' to select your model",
    val memoryText: String = "",
    val backendText: String = "Compute: CPU (ARM64 NEON)",
    val perfText: String = "0.0 tok/s"
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val engine = NativeLlamaEngine()
    private val memoryGuardian = MemoryGuardian(application)
    private val storageManager = ModelStorageManager(application)
    private val hardwareTools = NativeHardwareTools(application)
    private val agent = LlamaAgent(engine, hardwareTools, memoryGuardian)

    private val _uiState = MutableStateFlow(AgentUiState())
    val uiState: StateFlow<AgentUiState> = _uiState.asStateFlow()

    private var activeJob: Job? = null

    init {
        refreshModelsAndMemory()
    }

    fun toggleMode() {
        _uiState.update { state ->
            val nextMode = !state.isAgentMode
            state.copy(
                isAgentMode = nextMode,
                statusText = if (nextMode) "Mode: Agent + Tools" else "Mode: Chat Only"
            )
        }
    }

    fun refreshModelsAndMemory() {
        val mem = memoryGuardian.checkMemory()
        val foundModels = storageManager.scanAvailableModels()
        _uiState.update { state ->
            state.copy(
                models = foundModels,
                selectedModel = state.selectedModel ?: foundModels.firstOrNull(),
                memoryText = "RAM: ${mem.availableMb} MB free / ${mem.totalMb} MB",
                statusText = if (foundModels.isEmpty()) {
                    "Tap 'Pick .gguf' to choose model from Download/models"
                } else {
                    "Found ${foundModels.size} model(s)"
                }
            )
        }
    }

    fun importAndLoadModel(uri: Uri) {
        stopGeneration()
        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isModelLoading = true,
                    statusText = "Importing .gguf model to app storage..."
                )
            }
            val imported = withContext(Dispatchers.IO) {
                storageManager.importModelFromUri(uri)
            }
            if (imported != null) {
                refreshModelsAndMemory()
                selectAndLoadModel(imported)
            } else {
                _uiState.update {
                    it.copy(
                        isModelLoading = false,
                        statusText = "Failed to read selected file"
                    )
                }
            }
        }
    }

    fun selectAndLoadModel(model: LocalModelFile) {
        stopGeneration()
        val mem = memoryGuardian.checkMemory()
        if (!mem.isSafeToRun) {
            _uiState.update {
                it.copy(statusText = "Blocked: Free RAM (${mem.availableMb} MB) below 450 MB floor")
            }
            return
        }

        viewModelScope.launch {
            _uiState.update {
                it.copy(
                    selectedModel = model,
                    isModelLoading = true,
                    isModelLoaded = false,
                    statusText = "Loading ${model.name} (${model.sizeMb} MB)..."
                )
            }
            val ok = engine.load(model.path, contextSize = 1024)
            val updatedMem = memoryGuardian.checkMemory()
            val hwInfo = if (ok) engine.getBackendInfo() else "Unloaded"
            _uiState.update {
                it.copy(
                    isModelLoading = false,
                    isModelLoaded = ok,
                    memoryText = "RAM: ${updatedMem.availableMb} MB free / ${updatedMem.totalMb} MB",
                    backendText = "Compute: $hwInfo",
                    statusText = if (ok) "Ready: ${model.name}" else "Failed to load ${model.name}"
                )
            }
        }
    }
    fun sendUserMessage(input: String) {
        val trimmed = input.trim()
        val currentModel = _uiState.value.selectedModel
        if (trimmed.isEmpty() || !_uiState.value.isModelLoaded || currentModel == null) return

        stopGeneration()

        val isAgent = _uiState.value.isAgentMode
        val recentHistory = _uiState.value.messages.takeLast(6) + AgentMessage("user", trimmed)
        _uiState.update {
            it.copy(
                messages = recentHistory + AgentMessage("assistant", ""),
                isGenerating = true,
                statusText = if (isAgent) "Agent thinking..." else "Generating..."
            )
        }

        val format = ChatTemplateParser.detectFormat(currentModel.name)

        activeJob = viewModelScope.launch {
            agent.runTask(recentHistory, format, agentMode = isAgent).collect { event ->
                when (event) {
                    is AgentEvent.Token -> {
                        val mem = memoryGuardian.checkMemory()
                        _uiState.update { state ->
                            val list = state.messages.toMutableList()
                            val last = list.lastOrNull()
                            if (last != null && last.role == "assistant") {
                                list[list.lastIndex] = last.copy(content = last.content + event.text)
                            } else {
                                list.add(AgentMessage("assistant", event.text))
                            }
                            state.copy(
                                messages = list,
                                memoryText = "RAM: ${mem.availableMb} MB free / ${mem.totalMb} MB",
                                perfText = String.format(
                                    "%.1f tok/s | TTFT %d ms",
                                    event.metrics.tokensPerSec,
                                    event.metrics.ttftMs
                                )
                            )
                        }
                    }

                    is AgentEvent.ToolCall -> {
                        _uiState.update { state ->
                            val list = state.messages.toMutableList()
                            list.add(AgentMessage("tool", "[${event.toolName}] -> ${event.result}"))
                            list.add(AgentMessage("assistant", ""))
                            state.copy(
                                messages = list,
                                statusText = "Executed tool: ${event.toolName}"
                            )
                        }
                    }

                    is AgentEvent.Error -> {
                        _uiState.update {
                            it.copy(isGenerating = false, statusText = event.message)
                        }
                    }

                    is AgentEvent.Completed -> {
                        val mem = memoryGuardian.checkMemory()
                        _uiState.update {
                            it.copy(
                                isGenerating = false,
                                memoryText = "RAM: ${mem.availableMb} MB free / ${mem.totalMb} MB",
                                statusText = "Ready"
                            )
                        }
                    }
                }
            }
        }
    }

    fun stopGeneration() {
        engine.stopGeneration()
        activeJob?.cancel()
        activeJob = null
        _uiState.update {
            it.copy(
                isGenerating = false,
                statusText = if (it.isModelLoaded) "Generation stopped" else it.statusText
            )
        }
    }

    fun restartSession() {
        stopGeneration()
        val mem = memoryGuardian.checkMemory()
        _uiState.update {
            it.copy(
                messages = emptyList(),
                memoryText = "RAM: ${mem.availableMb} MB free / ${mem.totalMb} MB",
                perfText = "0.0 tok/s",
                statusText = if (it.isModelLoaded) "Session restarted" else "Select a model"
            )
        }
    }

    fun shutdownAndRelease() {
        stopGeneration()
        viewModelScope.launch {
            _uiState.update { it.copy(statusText = "Unloading model from RAM...") }
            withContext(Dispatchers.IO) {
                engine.unloadModel()
            }
            System.gc()
            val mem = memoryGuardian.checkMemory()
            _uiState.update {
                it.copy(
                    isModelLoaded = false,
                    isGenerating = false,
                    backendText = "Compute: Unloaded",
                    memoryText = "RAM: ${mem.availableMb} MB free / ${mem.totalMb} MB",
                    perfText = "0.0 tok/s",
                    statusText = "Model unloaded & RAM purged"
                )
            }
        }
    }

    override fun onCleared() {
        engine.stopGeneration()
        engine.unloadModel()
        super.onCleared()
    }
}
