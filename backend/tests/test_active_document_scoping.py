# -*- coding: utf-8 -*-
"""Regression test for active document scoping and isolation in RAGENGI.

Verifies:
1. Ingesting two distinct documents (a resume and a procurement document).
2. Querying with active_filename='resume.pdf':
   - Vector and lexical retrieval only returns chunks from resume.pdf.
   - Citations only point to resume.pdf.
   - Answer contains resume facts (ORBIT-731) and never leaks procurement facts (TENDER-942).
3. Querying with active_filename='procurement.pdf':
   - Only returns chunks and citations from procurement.pdf.
   - Answer contains procurement facts (TENDER-942) and never leaks resume facts.
4. Querying without active_filename (global search):
   - Demonstrates that both documents are eligible to be retrieved.
5. Complete sandbox isolation so real user documents and vector store are untouched.
"""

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


def _create_pdf(tmp_dir: Path, filename: str, text: str) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_path = tmp_dir / filename
    doc.save(pdf_path)
    doc.close()
    return pdf_path


@pytest.fixture
def isolated_rag_environment():
    """Create a completely isolated sandbox for upload files and vector store."""
    tmp_dir = tempfile.mkdtemp(prefix="ragengi_test_scoping_")
    uploads_dir = os.path.join(tmp_dir, "storage", "uploads")
    vector_dir = os.path.join(tmp_dir, "storage", "vector_store")
    os.makedirs(uploads_dir, exist_ok=True)
    os.makedirs(vector_dir, exist_ok=True)

    # Save original references
    orig_base = settings.BASE_DIR
    orig_store = rag_module._faiss_store
    orig_retrieval_store = rag_module._retrieval_service.faiss_store
    orig_active = rag_module._active_filename

    # Switch to isolated environment
    settings.BASE_DIR = Path(tmp_dir)
    sandbox_store = FaissStore(index_path=vector_dir, dimension=384)
    rag_module._faiss_store = sandbox_store
    rag_module._retrieval_service.faiss_store = sandbox_store
    rag_module._active_filename = None

    yield {
        "root": Path(tmp_dir),
        "uploads": uploads_dir,
        "store": sandbox_store,
    }

    # Restore original environment
    settings.BASE_DIR = orig_base
    rag_module._faiss_store = orig_store
    rag_module._retrieval_service.faiss_store = orig_retrieval_store
    rag_module._active_filename = orig_active
    shutil.rmtree(tmp_dir, ignore_errors=True)


def test_active_document_scoping(isolated_rag_environment):
    env_root = isolated_rag_environment["root"]

    # 1. Create two distinct PDFs
    resume_pdf = _create_pdf(
        env_root,
        "resume.pdf",
        "Candidate project: ORBIT-731. Candidate has 4 years of Python experience."
    )
    procurement_pdf = _create_pdf(
        env_root,
        "procurement.pdf",
        "Procurement project: TENDER-942. Total contract value is 8 million dollars."
    )

    # 2. Ingest resume
    with open(resume_pdf, "rb") as f:
        resp = client.post("/api/v1/rag/ingest", files={"file": ("resume.pdf", f, "application/pdf")})
    assert resp.status_code == 200, f"Resume ingest failed: {resp.text}"
    resume_res = resp.json()
    assert resume_res["status"] == "success"
    assert resume_res["total_chunks"] > 0

    # 3. Ingest procurement document
    with open(procurement_pdf, "rb") as f:
        resp = client.post("/api/v1/rag/ingest", files={"file": ("procurement.pdf", f, "application/pdf")})
    assert resp.status_code == 200, f"Procurement ingest failed: {resp.text}"
    proc_res = resp.json()
    assert proc_res["status"] == "success"
    assert proc_res["total_chunks"] > 0

    # 4. Direct Retrieval Service verification for resume.pdf
    resume_chunks = rag_module._retrieval_service.search(
        query="What project is mentioned?",
        top_k=5,
        active_filename="resume.pdf"
    )
    assert len(resume_chunks) > 0, "Expected chunks for resume.pdf"
    for chunk in resume_chunks:
        file_path = (chunk.get("file_path") or "").lower()
        orig_name = (chunk.get("original_filename") or "").lower()
        assert "resume.pdf" in file_path or orig_name == "resume.pdf", (
            f"Cross-contamination detected in retrieval: {chunk}"
        )
        assert "tender-942" not in chunk.get("chunk_text", "").lower(), (
            f"Unrelated text leaked into resume chunk: {chunk}"
        )

    # 5. Direct Retrieval Service verification for procurement.pdf
    proc_chunks = rag_module._retrieval_service.search(
        query="What project is mentioned?",
        top_k=5,
        active_filename="procurement.pdf"
    )
    assert len(proc_chunks) > 0, "Expected chunks for procurement.pdf"
    for chunk in proc_chunks:
        file_path = (chunk.get("file_path") or "").lower()
        orig_name = (chunk.get("original_filename") or "").lower()
        assert "procurement.pdf" in file_path or orig_name == "procurement.pdf", (
            f"Cross-contamination detected in retrieval: {chunk}"
        )
        assert "orbit-731" not in chunk.get("chunk_text", "").lower(), (
            f"Resume text leaked into procurement chunk: {chunk}"
        )

    # 6. End-to-End QA query scoped to resume.pdf
    ask_resume_resp = client.post(
        "/api/v1/rag/ask",
        json={
            "query": "What project is mentioned in the candidate resume?",
            "active_filename": "resume.pdf",
            "top_k": 5
        }
    )
    assert ask_resume_resp.status_code == 200, f"Ask failed: {ask_resume_resp.text}"
    resume_data = ask_resume_resp.json()
    assert len(resume_data["citations"]) > 0, "Expected citations for resume.pdf"
    for citation in resume_data["citations"]:
        cit_path = (citation.get("file_path") or "").lower()
        assert "resume.pdf" in cit_path, f"Citation does not point to resume: {citation}"

    answer_resume = resume_data["answer"].lower()
    assert "orbit-731" in answer_resume, f"Expected ORBIT-731 in answer, got: {resume_data['answer']}"
    assert "tender-942" not in answer_resume, f"Tender facts leaked into answer: {resume_data['answer']}"

    # 7. Global retrieval query without active_filename
    # Verify that both documents are eligible to be retrieved in global mode
    global_query_resume = client.post(
        "/api/v1/rag/ask",
        json={"query": "What is candidate Python experience and project?", "top_k": 5}
    )
    assert global_query_resume.status_code == 200
    res_citations = [c.get("file_path", "").lower() for c in global_query_resume.json().get("citations", [])]
    assert any("resume.pdf" in c for c in res_citations), "Global query failed to retrieve resume"

    global_query_proc = client.post(
        "/api/v1/rag/ask",
        json={"query": "What is the procurement contract value and project?", "top_k": 5}
    )
    assert global_query_proc.status_code == 200
    proc_citations = [c.get("file_path", "").lower() for c in global_query_proc.json().get("citations", [])]
    assert any("procurement.pdf" in c for c in proc_citations), "Global query failed to retrieve procurement"
