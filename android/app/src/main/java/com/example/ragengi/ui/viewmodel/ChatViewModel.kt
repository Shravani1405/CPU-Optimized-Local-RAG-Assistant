package com.example.ragengi.ui.viewmodel

import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import android.util.Log
import android.os.SystemClock
import java.net.SocketTimeoutException
import java.net.ConnectException
import java.net.UnknownHostException
import kotlin.coroutines.cancellation.CancellationException
import com.example.ragengi.data.model.ChatMessage
import com.example.ragengi.data.repository.RagRepository
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.launch

class ChatViewModel(private val repository: RagRepository) : ViewModel() {

    // Secondary constructor for Compose default creation without manual factory
    constructor() : this(
        RagRepository(
            retrofit2.Retrofit.Builder()
                .baseUrl("http://10.0.2.2:8000/")
                .client(
                    okhttp3.OkHttpClient.Builder()
                        .callTimeout(java.util.concurrent.TimeUnit.SECONDS.toMillis(180), java.util.concurrent.TimeUnit.MILLISECONDS)
                        .readTimeout(java.util.concurrent.TimeUnit.SECONDS.toMillis(180), java.util.concurrent.TimeUnit.MILLISECONDS)
                        .writeTimeout(java.util.concurrent.TimeUnit.SECONDS.toMillis(180), java.util.concurrent.TimeUnit.MILLISECONDS)
                        .build()
                )
                .addConverterFactory(retrofit2.converter.gson.GsonConverterFactory.create())
                .build()
                .create(com.example.ragengi.data.remote.RagApi::class.java)
        )
    )

    private val _messages = MutableStateFlow<List<ChatMessage>>(emptyList())
    val messages: StateFlow<List<ChatMessage>> = _messages.asStateFlow()

    // Keep the last assistant answer to provide continuity.
    private var lastAssistantMessage: String? = null

    // Optional active document filename for single-document scoped retrieval.
    private var activeDocument: String? = null
    // Optional active document filenames for multi-document scoped retrieval (e.g., comparison).
    private var activeFilenames: List<String>? = null

    /** Set the active document filename that the backend should prioritize (single) */
    fun setActiveDocument(filename: String?) {
        activeDocument = filename
        Log.d("ChatViewModel", "Active document set to: $activeDocument")
    }

    /** Set the active document filenames for multi-document queries */
    fun setActiveDocuments(filenames: List<String>?) {
        activeFilenames = filenames
        Log.d("ChatViewModel", "Active documents set to: $activeFilenames")
    }

    /** Resolve the effective document selection from explicit state or global selection manager */
    fun getEffectiveSelectedFilenames(): List<String> {
        val managerFilenames = com.example.ragengi.ui.util.DocumentSelectionManager.selectedFilenames.value
        return when {
            activeFilenames != null -> activeFilenames!!
            managerFilenames.isNotEmpty() -> managerFilenames
            activeDocument != null -> listOf(activeDocument!!)
            else -> emptyList()
        }
    }

    fun sendMessage(query: String) {
        val effectiveFilenames = getEffectiveSelectedFilenames()
        if (effectiveFilenames.isEmpty()) {
            val userMsg = ChatMessage(text = query, isUser = true)
            val errorMsg = ChatMessage(
                text = "No document selected. Please select one or more documents in the Knowledge Base before asking questions.",
                isUser = false
            )
            _messages.value = _messages.value + listOf(userMsg, errorMsg)
            return
        }

        // Capture recent conversation turns for conversational follow-up resolution
        val historyTurns = _messages.value
            .filter { !it.isTyping && it.text.isNotBlank() }
            .takeLast(4)
            .map { com.example.ragengi.data.model.ConversationTurn(role = if (it.isUser) "user" else "assistant", content = it.text) }

        val userMsg = ChatMessage(text = query, isUser = true)
        val typingMsg = ChatMessage(
            text = "Analyzing...",
            isUser = false,
            isTyping = true
        )

        _messages.value = _messages.value + listOf(userMsg, typingMsg)

        viewModelScope.launch {
            val requestStartTime = SystemClock.elapsedRealtime()

            try {
                Log.d(
                    "ChatViewModel",
                    "Sending query with activeFilenames=$effectiveFilenames, historySize=${historyTurns.size}"
                )

                val result = repository.askQuestion(query, effectiveFilenames, historyTurns)

                result.onSuccess { response ->
                    val currentList = _messages.value
                        .filter { !it.isTyping }
                        .toMutableList()

                    currentList.add(
                        ChatMessage(
                            text = response.answer,
                            isUser = false,
                            citations = response.citations
                        )
                    )

                    lastAssistantMessage = response.answer
                    _messages.value = currentList

                }.onFailure { error ->
                    if (error is CancellationException) {
                        throw error
                    }

                    Log.e("ChatViewModel", "Request failed", error)

                    val errorMessage = when (error) {
                        is SocketTimeoutException ->
                            "The request timed out. Please try again."

                        is ConnectException,
                        is UnknownHostException ->
                            "Could not connect to the server. Check your connection."

                        else ->
                            "Something went wrong. Please try again."
                    }

                    val currentList = _messages.value
                        .filter { !it.isTyping }
                        .toMutableList()

                    currentList.add(
                        ChatMessage(
                            text = errorMessage,
                            isUser = false
                        )
                    )

                    lastAssistantMessage = null
                    _messages.value = currentList
                }

            } catch (e: CancellationException) {
                throw e

            } catch (e: Exception) {
                Log.e("ChatViewModel", "Unexpected request error", e)

                val currentList = _messages.value
                    .filter { !it.isTyping }
                    .toMutableList()

                currentList.add(
                    ChatMessage(
                        text = "Something went wrong. Please try again.",
                        isUser = false
                    )
                )

                lastAssistantMessage = null
                _messages.value = currentList

            } finally {
                val duration =
                    SystemClock.elapsedRealtime() - requestStartTime

                Log.d(
                    "ChatViewModel",
                    "Request finished in ${duration}ms"
                )
            }
        }
    }

}

