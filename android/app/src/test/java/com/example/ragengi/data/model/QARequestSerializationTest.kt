package com.example.ragengi.data.model

import com.google.gson.Gson
import okhttp3.RequestBody
import okio.Buffer
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import retrofit2.Retrofit
import retrofit2.converter.gson.GsonConverterFactory

class QARequestSerializationTest {

    @Test
    fun testQARequestGsonSerialization_withActiveFilenames() {
        val gson = Gson()
        val request = QARequest(
            query = "Compare candidate experience and skills",
            top_k = 5,
            activeFilename = null,
            activeFilenames = listOf("resume_alice.pdf", "resume_bob.pdf")
        )

        val json = gson.toJson(request)
        assertTrue(json.contains("\"active_filenames\":[\"resume_alice.pdf\",\"resume_bob.pdf\"]"))
        assertTrue(json.contains("\"query\":\"Compare candidate experience and skills\""))

        val deserialized = gson.fromJson(json, QARequest::class.java)
        assertEquals(listOf("resume_alice.pdf", "resume_bob.pdf"), deserialized.activeFilenames)
        assertEquals("Compare candidate experience and skills", deserialized.query)
    }

    @Test
    fun testQARequestSingleDocumentSerialization() {
        val gson = Gson()
        val request = QARequest(
            query = "What is the education history?",
            top_k = 3,
            activeFilename = "resume_alice.pdf",
            activeFilenames = listOf("resume_alice.pdf")
        )

        val json = gson.toJson(request)
        assertTrue(json.contains("\"active_filenames\":[\"resume_alice.pdf\"]"))
        assertTrue(json.contains("\"active_filename\":\"resume_alice.pdf\""))

        val deserialized = gson.fromJson(json, QARequest::class.java)
        assertEquals(listOf("resume_alice.pdf"), deserialized.activeFilenames)
        assertEquals("resume_alice.pdf", deserialized.activeFilename)
    }

    @Test
    fun testRetrofitConverter_serializesActiveFilenamesCorrectly() {
        val retrofit = Retrofit.Builder()
            .baseUrl("http://10.0.2.2:8000/")
            .addConverterFactory(GsonConverterFactory.create())
            .build()

        val converter = retrofit.requestBodyConverter<QARequest>(
            QARequest::class.java,
            arrayOfNulls<Annotation>(0),
            arrayOfNulls<Annotation>(0)
        )

        val request = QARequest(
            query = "Compare Alice and Bob",
            activeFilenames = listOf("candidate_alice.pdf", "candidate_bob.pdf")
        )

        val requestBody: RequestBody? = converter.convert(request)
        val buffer = Buffer()
        requestBody?.writeTo(buffer)
        val serializedJson = buffer.readUtf8()

        assertTrue(
            "Serialized JSON must contain active_filenames array",
            serializedJson.contains("\"active_filenames\":[\"candidate_alice.pdf\",\"candidate_bob.pdf\"]")
        )
    }

    @Test
    fun testQARequestSerialization_withConversationHistory() {
        val gson = Gson()
        val request = QARequest(
            query = "What about the other one?",
            activeFilenames = listOf("resume_alice.pdf", "resume_bob.pdf"),
            conversationHistory = listOf(
                ConversationTurn(role = "user", content = "Who is Alice?"),
                ConversationTurn(role = "assistant", content = "Alice is a backend engineer.")
            )
        )

        val json = gson.toJson(request)
        assertTrue(json.contains("\"conversation_history\":[{\"role\":\"user\",\"content\":\"Who is Alice?\"},{\"role\":\"assistant\",\"content\":\"Alice is a backend engineer.\"}]"))

        val deserialized = gson.fromJson(json, QARequest::class.java)
        assertEquals(2, deserialized.conversationHistory?.size)
        assertEquals("user", deserialized.conversationHistory?.get(0)?.role)
        assertEquals("Alice is a backend engineer.", deserialized.conversationHistory?.get(1)?.content)
    }
}
