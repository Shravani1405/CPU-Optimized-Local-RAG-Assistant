# -*- coding: utf-8 -*-
"""End-to-end test verifying PDF isolation, multi-document comparison, and zero leakage."""

import os
import shutil
import tempfile
from pathlib import Path
import pytest
import fitz  # PyMuPDF
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import settings
from app.vector_store.faiss_store import FaissStore
import app.api.routes.rag as rag_module


client = TestClient(app)


def _create_test_pdf(directory: Path, filename: str, content: str) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), content)
    file_path = directory / filename
    doc.save(file_path)
    doc.close()
    return file_path


@pytest.fixture
def isolated_sandbox():
    """Create isolated FAISS store and directories for end-to-end verification."""
    temp_dir = tempfile.mkdtemp(prefix="ragengi_e2e_sandbox_")
    uploads_dir = os.path.join(temp_dir, "uploads")
    vector_dir = os.path.join(temp_dir, "vector_store")
    os.makedirs(uploads_dir, exist_ok=True)
    os.makedirs(vector_dir, exist_ok=True)

    orig_base = settings.BASE_DIR
    orig_store = rag_module._faiss_store
    orig_retrieval_store = rag_module._retrieval_service.faiss_store
    orig_active = rag_module._active_filename

    settings.BASE_DIR = Path(temp_dir)
    sandbox_store = FaissStore(index_path=vector_dir, dimension=384)
    rag_module._faiss_store = sandbox_store
    rag_module._retrieval_service.faiss_store = sandbox_store
    rag_module._active_filename = None

    yield {
        "root": Path(temp_dir),
        "uploads": uploads_dir,
        "store": sandbox_store,
    }

    settings.BASE_DIR = orig_base
    rag_module._faiss_store = orig_store
    rag_module._retrieval_service.faiss_store = orig_retrieval_store
    rag_module._active_filename = orig_active
    shutil.rmtree(temp_dir, ignore_errors=True)


def test_end_to_end_resume_comparison_and_isolation(isolated_sandbox):
    root = isolated_sandbox["root"]

    # 1. Create three distinct documents
    pdf_alice = _create_test_pdf(
        root,
        "resume_alice.pdf",
        "Alice Smith is a Senior Backend Engineer. "
        "Education: MS in Computer Science from Stanford University. "
        "Skills: Python, FastAPI, Microservices, FAISS vector indexing, PostgreSQL. "
        "Experience: 8 years designing distributed backend services at TechCorp."
    )
    pdf_bob = _create_test_pdf(
        root,
        "resume_bob.pdf",
        "Bob Jones is a Principal Mobile Engineer. "
        "Education: BS in Computer Engineering from MIT. "
        "Skills: Kotlin, Android Jetpack Compose, Retrofit, Coroutines, Room DB. "
        "Experience: 10 years building high-performance mobile apps at AppWorks."
    )
    pdf_compliance = _create_test_pdf(
        root,
        "unrelated_compliance.pdf",
        "European Cyber Resilience Act CRA regulation. "
        "SBOM software bill of materials requirements under standard ISO 27001. "
        "Astrophysics Data System archival requirements and mandatory security audits."
    )

    # Ingest all 3 documents into vector store
    for p, name in [(pdf_alice, "resume_alice.pdf"), (pdf_bob, "resume_bob.pdf"), (pdf_compliance, "unrelated_compliance.pdf")]:
        with open(p, "rb") as f:
            resp = client.post("/api/v1/rag/ingest", files={"file": (name, f, "application/pdf")})
        assert resp.status_code == 200, f"Ingestion failed for {name}: {resp.text}"

    # 2. Test Single-Document Retrieval: Scoped ONLY to resume_alice.pdf
    print("\n--- Test 1: Single-Document Scoped to resume_alice.pdf ---")
    alice_query = {
        "query": "What is the candidate's education and technical skills?",
        "active_filenames": ["resume_alice.pdf"]
    }
    resp_a = client.post("/api/v1/rag/ask", json=alice_query)
    assert resp_a.status_code == 200
    data_a = resp_a.json()
    print("Alice Answer:", data_a["answer"])
    print("Alice Citations:", data_a["citations"])

    # Directly verify retrieved chunks from retrieval service
    chunks_a = rag_module._retrieval_service.search(
        query=alice_query["query"],
        top_k=5,
        active_filenames=["resume_alice.pdf"]
    )
    source_files_a = {os.path.basename(c.get("file_path", "")).lower() for c in chunks_a}
    source_files_a.update({(c.get("original_filename") or "").lower() for c in chunks_a})
    print("Retrieved source files for Alice:", source_files_a)

    assert all("resume_alice" in f for f in source_files_a if f)
    assert not any("resume_bob" in f for f in source_files_a)
    assert not any("unrelated_compliance" in f for f in source_files_a)

    # 3. Test Single-Document Retrieval: Scoped ONLY to resume_bob.pdf
    print("\n--- Test 2: Single-Document Scoped to resume_bob.pdf ---")
    bob_query = {
        "query": "What is the candidate's degree, university, and experience?",
        "active_filenames": ["resume_bob.pdf"]
    }
    resp_b = client.post("/api/v1/rag/ask", json=bob_query)
    assert resp_b.status_code == 200
    data_b = resp_b.json()
    print("Bob Answer:", data_b["answer"])
    print("Bob Citations:", data_b["citations"])

    chunks_b = rag_module._retrieval_service.search(
        query=bob_query["query"],
        top_k=5,
        active_filenames=["resume_bob.pdf"]
    )
    source_files_b = {os.path.basename(c.get("file_path", "")).lower() for c in chunks_b}
    source_files_b.update({(c.get("original_filename") or "").lower() for c in chunks_b})
    print("Retrieved source files for Bob:", source_files_b)

    assert all("resume_bob" in f for f in source_files_b if f)
    assert not any("resume_alice" in f for f in source_files_b)
    assert not any("unrelated_compliance" in f for f in source_files_b)

    # 4. Test Multi-Document Comparison: Scoped to BOTH resume_alice.pdf and resume_bob.pdf
    print("\n--- Test 3: Multi-Document Comparison Scoped to [resume_alice.pdf, resume_bob.pdf] ---")
    compare_query = {
        "query": "Compare the skills, education, and experience of Alice and Bob.",
        "active_filenames": ["resume_alice.pdf", "resume_bob.pdf"]
    }
    resp_compare = client.post("/api/v1/rag/ask", json=compare_query)
    assert resp_compare.status_code == 200
    data_compare = resp_compare.json()
    print("Comparison Answer:", data_compare["answer"])
    print("Comparison Citations:", data_compare["citations"])

    chunks_compare = rag_module._retrieval_service.search(
        query=compare_query["query"],
        top_k=10,
        active_filenames=["resume_alice.pdf", "resume_bob.pdf"]
    )
    source_files_compare = {os.path.basename(c.get("file_path", "")).lower() for c in chunks_compare}
    source_files_compare.update({(c.get("original_filename") or "").lower() for c in chunks_compare})
    print("Retrieved source files for Comparison:", source_files_compare)

    # Verify zero chunks from unrelated compliance PDF
    assert not any("unrelated_compliance" in f for f in source_files_compare)
    # Verify chunks from both candidate resumes are retrieved
    assert any("resume_alice" in f for f in source_files_compare)
    assert any("resume_bob" in f for f in source_files_compare)

    # 5. Test Empty Selection Returns Clear Error Without Global Fallback
    print("\n--- Test 4: Empty Selection ---")
    empty_query = {
        "query": "What are the candidates' skills?",
        "active_filenames": []
    }
    resp_empty = client.post("/api/v1/rag/ask", json=empty_query)
    assert resp_empty.status_code == 200
    data_empty = resp_empty.json()
    assert "No document selected" in data_empty["answer"]
    assert len(data_empty["citations"]) == 0

    print("All end-to-end isolation and multi-document comparison tests PASSED successfully!")
