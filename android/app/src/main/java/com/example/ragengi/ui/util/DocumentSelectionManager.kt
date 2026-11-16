package com.example.ragengi.ui.util

import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/**
 * Global manager for tracking which PDF filenames are selected for RAG queries.
 * The UI updates this manager, and ChatViewModel reads from it when sending a request.
 */
object DocumentSelectionManager {
    private val _selectedFilenames = MutableStateFlow<List<String>>(emptyList())
    val selectedFilenames: StateFlow<List<String>> get() = _selectedFilenames

    fun setSelection(filenames: List<String>) {
        _selectedFilenames.value = filenames
    }

    fun toggleSelection(filename: String) {
        val current = _selectedFilenames.value.toMutableList()
        if (current.contains(filename)) {
            current.remove(filename)
        } else {
            current.add(filename)
        }
        _selectedFilenames.value = current
    }

    fun clearSelection() {
        _selectedFilenames.value = emptyList()
    }
}
