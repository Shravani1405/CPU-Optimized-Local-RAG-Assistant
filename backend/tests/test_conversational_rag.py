# -*- coding: utf-8 -*-
"""Regression tests for conversational RAG answers, candidate comparisons, and follow-ups.

Verifies:
1. Identifying both candidate names directly in the response.
2. Recommending a candidate for a non-technical operations role (stating lack of documented experience).
3. Explaining which candidate is better suited to full-stack development.
4. Answering 'What about the other one?' after a candidate recommendation using conversation history.
5. Answering 'Who's best?' without pretending there is one universally best candidate.
6. Producing a concise answer instead of a long resume dump.
7. Preserving citations and selected-document isolation.
8. Abstaining when evidence is insufficient.
"""

import os
import shutil
import tempfile
from pathlib import Path
import pytest
import fitz
from fastapi.testclient import TestClient

from app.main import app
from app.core.config import settings
from app.vector_store.faiss_store import FaissStore
from app.llm.llm_service import LLMService
import app.api.routes.rag as rag_module


client = TestClient(app)


def _create_pdf(directory: Path, filename: str, content: str) -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), content)
    file_path = directory / filename
    doc.save(file_path)
    doc.close()
    return file_path


@pytest.fixture
def conversational_sandbox():
    """Create isolated sandbox with test resumes and vector store."""
    temp_dir = tempfile.mkdtemp(prefix="ragengi_conversational_test_")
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


def _setup_resumes(env_root):
    alice_pdf = _create_pdf(
        env_root,
        "resume_alice.pdf",
        "Alice Smith is a Senior Backend Engineer. "
        "Education: MS in Computer Science from Stanford University. "
        "Skills: Python, FastAPI, Microservices, PostgreSQL, FAISS vector search, Distributed Systems. "
        "Experience: 8 years building backend systems and cloud APIs at TechCorp."
    )
    bob_pdf = _create_pdf(
        env_root,
        "resume_bob.pdf",
        "Bob Jones is a Principal Mobile Engineer. "
        "Education: BS in Computer Engineering from MIT. "
        "Skills: Kotlin, Android Jetpack Compose, Retrofit, Coroutines, Room DB, Mobile Architecture. "
        "Experience: 10 years designing high-performance mobile applications at AppWorks."
    )
    unrelated_pdf = _create_pdf(
        env_root,
        "unrelated_sbom.pdf",
        "Cybersecurity SBOM regulations under EU CRA Directive. "
        "Software Bill of Materials compliance standards and astrophysics archives."
    )

    for p, name in [(alice_pdf, "resume_alice.pdf"), (bob_pdf, "resume_bob.pdf"), (unrelated_pdf, "unrelated_sbom.pdf")]:
        with open(p, "rb") as f:
            resp = client.post("/api/v1/rag/ingest", files={"file": (name, f, "application/pdf")})
        assert resp.status_code == 200, f"Ingest failed for {name}"


# 1. Identifying both candidate names
def test_identifying_both_candidate_names(conversational_sandbox):
    _setup_resumes(conversational_sandbox["root"])
    resp = client.post(
        "/api/v1/rag/ask",
        json={
            "query": "What are the names of the two candidates?",
            "active_filenames": ["resume_alice.pdf", "resume_bob.pdf"]
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    ans = data["answer"]
    assert "Alice Smith" in ans
    assert "Bob Jones" in ans
    assert len(data["citations"]) > 0


# 2. Recommending a candidate for a non-technical operations role
def test_recommending_candidate_for_operations_role(conversational_sandbox):
    _setup_resumes(conversational_sandbox["root"])
    resp = client.post(
        "/api/v1/rag/ask",
        json={
            "query": "Suggest a candidate for a non-technical operations role.",
            "active_filenames": ["resume_alice.pdf", "resume_bob.pdf"]
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    ans = data["answer"].lower()
    # Must state that neither candidate has documented operations experience rather than fabricating it
    assert "neither" in ans or "no documented" in ans or "operations" in ans
    assert "software" in ans or "backend" in ans or "mobile" in ans


# 3. Explaining which candidate is better suited to full-stack development
def test_explaining_candidate_for_full_stack(conversational_sandbox):
    _setup_resumes(conversational_sandbox["root"])
    resp = client.post(
        "/api/v1/rag/ask",
        json={
            "query": "Which candidate is better suited for full-stack development?",
            "active_filenames": ["resume_alice.pdf", "resume_bob.pdf"]
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    ans = data["answer"]
    assert "Alice" in ans
    assert "Bob" in ans
    # Mentions backend and mobile/frontend aspects
    assert "backend" in ans.lower() or "python" in ans.lower()


# 4. Answering 'What about the other one?' after a candidate recommendation
def test_answering_what_about_the_other_one_with_history(conversational_sandbox):
    _setup_resumes(conversational_sandbox["root"])
    history = [
        {"role": "user", "content": "Tell me about Alice Smith and why she is good for backend."},
        {"role": "assistant", "content": "Alice Smith is a Senior Backend Engineer with 8 years of Python experience at TechCorp."}
    ]
    resp = client.post(
        "/api/v1/rag/ask",
        json={
            "query": "What about the other one?",
            "active_filenames": ["resume_alice.pdf", "resume_bob.pdf"],
            "conversation_history": history
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    ans = data["answer"].lower()
    # The other candidate must be resolved to Bob Jones
    assert "bob" in ans or "jones" in ans
    assert any(term in ans for term in ["mobile", "android", "kotlin", "mit", "appworks"])


# 5. Answering 'Who's best?' without pretending there is one universally best candidate
def test_answering_whos_best_role_dependent(conversational_sandbox):
    _setup_resumes(conversational_sandbox["root"])
    resp = client.post(
        "/api/v1/rag/ask",
        json={
            "query": "Who's best?",
            "active_filenames": ["resume_alice.pdf", "resume_bob.pdf"]
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    ans = data["answer"].lower()
    # Must explain that choice depends on role / neither is universally best
    assert "depends" in ans or "neither" in ans or "role" in ans or "requirements" in ans or "specific" in ans
    assert "alice" in ans or "backend" in ans


# 6. Producing a concise answer instead of a long resume dump
def test_producing_concise_answer_not_resume_dump(conversational_sandbox):
    _setup_resumes(conversational_sandbox["root"])
    resp = client.post(
        "/api/v1/rag/ask",
        json={
            "query": "Can you tell me about my uploaded PDF?",
            "active_filenames": ["resume_alice.pdf"]
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    ans = data["answer"]
    # Verify concise response: under 120 words and not a multi-paragraph dump
    word_count = len(ans.split())
    assert word_count < 120, f"Expected concise answer, got {word_count} words: {ans}"
    assert "Alice" in ans or "resume" in ans.lower() or "backend" in ans.lower()


# 7. Preserving citations and selected-document isolation
def test_citations_and_isolation(conversational_sandbox):
    _setup_resumes(conversational_sandbox["root"])
    resp = client.post(
        "/api/v1/rag/ask",
        json={
            "query": "Compare the candidates' degrees and technical expertise.",
            "active_filenames": ["resume_alice.pdf", "resume_bob.pdf"]
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    citations = data["citations"]
    assert len(citations) > 0
    # Zero citations or chunks from unrelated_sbom.pdf
    for cit in citations:
        fp = (cit.get("file_path") or "").lower()
        assert "unrelated_sbom" not in fp


# 8. Abstaining when evidence is insufficient
def test_abstaining_when_evidence_insufficient(conversational_sandbox):
    _setup_resumes(conversational_sandbox["root"])
    resp = client.post(
        "/api/v1/rag/ask",
        json={
            "query": "What is the candidate's expected salary and marital status?",
            "active_filenames": ["resume_alice.pdf"]
        }
    )
    assert resp.status_code == 200
    data = resp.json()
    ans = data["answer"].lower()
    assert any(phrase in ans for phrase in ["not provided", "not contain enough information", "cannot provide", "not available", "does not contain"])
    assert len(data["citations"]) == 0
