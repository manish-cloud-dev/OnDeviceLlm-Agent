package com.offline.llm.agent

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.FolderOpen
import androidx.compose.material.icons.filled.Refresh
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.splashscreen.SplashScreen.Companion.installSplashScreen
import kotlin.system.exitProcess

class MainActivity : ComponentActivity() {

    private val viewModel: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        installSplashScreen()
        super.onCreate(savedInstanceState)

        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                AgentScreen(
                    viewModel = viewModel,
                    onQuitApp = {
                        viewModel.shutdownAndRelease()
                        finishAndRemoveTask()
                        exitProcess(0)
                    }
                )
            }
        }
    }

    override fun onDestroy() {
        viewModel.shutdownAndRelease()
        super.onDestroy()
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun AgentScreen(
    viewModel: MainViewModel,
    onQuitApp: () -> Unit
) {
    val state by viewModel.uiState.collectAsState()

    var inputText by remember { mutableStateOf("") }
    var dropdownExpanded by remember { mutableStateOf(false) }
    var showQuitDialog by remember { mutableStateOf(false) }

    val modelPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri ->
        if (uri != null) {
            viewModel.importAndLoadModel(uri)
        }
    }

    if (showQuitDialog) {
        AlertDialog(
            onDismissRequest = { showQuitDialog = false },
            title = { Text("Quit Offline Agent?") },
            text = { Text("This will unload the GGUF model from memory and exit the app.") },
            confirmButton = {
                TextButton(onClick = {
                    showQuitDialog = false
                    onQuitApp()
                }) {
                    Text("Quit", color = MaterialTheme.colorScheme.error)
                }
            },
            dismissButton = {
                TextButton(onClick = { showQuitDialog = false }) {
                    Text("Cancel")
                }
            }
        )
    }

    Scaffold(
        topBar = {
            TopAppBar(
                title = {
                    Column {
                        Text("Offline LLM Agent", fontSize = 17.sp, fontWeight = FontWeight.Bold)
                        Text(state.memoryText, fontSize = 11.sp, color = Color(0xFF38BDF8))
                    }
                },
                actions = {
                    if (state.isGenerating) {
                        IconButton(onClick = { viewModel.stopGeneration() }) {
                            Icon(Icons.Default.Stop, contentDescription = "Stop", tint = Color(0xFFF87171))
                        }
                    }
                    IconButton(onClick = {
                        inputText = ""
                        viewModel.restartSession()
                    }) {
                        Icon(Icons.Default.Refresh, contentDescription = "Restart Session")
                    }
                    IconButton(onClick = { showQuitDialog = true }) {
                        Icon(Icons.Default.Close, contentDescription = "Quit App")
                    }
                }
            )
        }
    ) { padding ->        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(padding)
                .padding(horizontal = 12.dp, vertical = 6.dp)
        ) {
            Surface(
                color = Color(0xFF1E293B),
                shape = RoundedCornerShape(6.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(bottom = 8.dp)
            ) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 10.dp, vertical = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Text(
                        text = state.backendText,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = Color(0xFFFBBF24)
                    )
                    FilterChip(
                        selected = state.isAgentMode,
                        onClick = { viewModel.toggleMode() },
                        label = {
                            Text(
                                text = if (state.isAgentMode) "Agent + Tools" else "Chat Only",
                                fontSize = 11.sp
                            )
                        }
                    )
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Box(modifier = Modifier.weight(1f)) {
                    OutlinedButton(
                        onClick = {
                            viewModel.refreshModelsAndMemory()
                            dropdownExpanded = true
                        },
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        Text(
                            text = state.selectedModel?.name ?: "Saved Models (${state.models.size})",
                            maxLines = 1
                        )
                    }
                    DropdownMenu(
                        expanded = dropdownExpanded,
                        onDismissRequest = { dropdownExpanded = false }
                    ) {
                        if (state.models.isEmpty()) {
                            DropdownMenuItem(
                                text = { Text("No imported models yet") },
                                onClick = { dropdownExpanded = false }
                            )
                        } else {
                            state.models.forEach { model ->
                                DropdownMenuItem(
                                    text = { Text("${model.name} (${model.sizeMb} MB)") },
                                    onClick = {
                                        dropdownExpanded = false
                                        viewModel.selectAndLoadModel(model)
                                    }
                                )
                            }
                        }
                    }
                }
                FilledTonalButton(
                    onClick = { modelPickerLauncher.launch(arrayOf("*/*")) },
                    enabled = !state.isModelLoading
                ) {
                    Icon(Icons.Default.FolderOpen, contentDescription = "Pick GGUF", modifier = Modifier.size(18.dp))
                    Spacer(modifier = Modifier.width(4.dp))
                    Text("Pick .gguf")
                }

                if (state.isModelLoaded) {
                    OutlinedButton(
                        onClick = { viewModel.shutdownAndRelease() },
                        colors = ButtonDefaults.outlinedButtonColors(
                            contentColor = Color(0xFFF87171)
                        )
                    ) {
                        Text("Unload")
                    }
                } else {
                    Button(
                        onClick = { state.selectedModel?.let { viewModel.selectAndLoadModel(it) } },
                        enabled = state.selectedModel != null && !state.isModelLoading
                    ) {
                        Text(if (state.isModelLoading) "..." else "Load")
                    }
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 6.dp),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(state.statusText, fontSize = 12.sp, color = Color.LightGray, modifier = Modifier.weight(1f))
                Text(state.perfText, fontSize = 12.sp, fontFamily = FontFamily.Monospace, color = Color(0xFF4ADE80))
            }

            val listState = rememberLazyListState()
            LaunchedEffect(state.messages.size, state.messages.lastOrNull()?.content?.length) {
                if (state.messages.isNotEmpty()) {
                    listState.animateScrollToItem(state.messages.lastIndex)
                }
            }

            LazyColumn(
                state = listState,
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth()
                    .background(Color(0xFF0F172A), RoundedCornerShape(10.dp))
                    .padding(10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                items(state.messages) { msg ->
                    val bgColor = when (msg.role) {
                        "user" -> Color(0xFF1E293B)
                        "tool" -> Color(0xFF172554)
                        else -> Color(0xFF020617)
                    }
                    val labelColor = when (msg.role) {
                        "user" -> Color(0xFF38BDF8)
                        "tool" -> Color(0xFFFBBF24)
                        else -> Color(0xFF4ADE80)
                    }
                    Column(
                        modifier = Modifier
                            .fillMaxWidth()
                            .background(bgColor, RoundedCornerShape(8.dp))
                            .padding(8.dp)
                    ) {
                        Text(
                            text = msg.role.uppercase(),
                            fontSize = 10.sp,
                            fontWeight = FontWeight.Bold,
                            color = labelColor
                        )
                        Spacer(modifier = Modifier.height(2.dp))
                        Text(
                            text = msg.content,
                            fontSize = 14.sp,
                            color = Color.White,
                            fontFamily = if (msg.role == "tool") FontFamily.Monospace else FontFamily.Default
                        )
                    }
                }
            }

            Spacer(modifier = Modifier.height(8.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedTextField(
                    value = inputText,
                    onValueChange = { inputText = it },
                    modifier = Modifier.weight(1f),
                    placeholder = {
                        Text(
                            if (state.isAgentMode) "Ask agent (battery, storage, WhatsApp)..."
                            else "Chat directly with model..."
                        )
                    },
                    singleLine = true
                )

                if (state.isGenerating) {
                    FilledIconButton(
                        onClick = { viewModel.stopGeneration() },
                        colors = IconButtonDefaults.filledIconButtonColors(containerColor = Color(0xFFDC2626))
                    ) {
                        Icon(Icons.Default.Stop, contentDescription = "Stop Generation")
                    }
                } else {
                    FilledIconButton(
                        onClick = {
                            viewModel.sendUserMessage(inputText)
                            inputText = ""
                        },
                        enabled = state.isModelLoaded && inputText.isNotBlank()
                    ) {
                        Icon(Icons.AutoMirrored.Filled.Send, contentDescription = "Send")
                    }
                }
            }
        }
    }
}

