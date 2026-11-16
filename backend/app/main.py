"""
FastAPI application entrypoint.

This file is the thin composition root for the RAGENGI backend. It wires up
routers from each module and should never accumulate business logic.

Current routers:
  - documents  (Modules 1, 2, 3): /api/v1/documents/{extract,process,chunk}

Planned additions (later modules):
  - rag        (Module 8): /api/v1/rag
  - query      (Module 4+): /api/v1/query
  - models     (Module 4+): /api/v1/models
  - settings             : /api/v1/settings

Each new module adds its own router here following the same
`app.include_router(router, prefix=settings.API_V1_PREFIX)` pattern.
"""

import os
import sys
from pathlib import Path

# Ensure backend directory is in sys.path so 'app' is importable when running from project root
_backend_dir = str(Path(__file__).resolve().parent.parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

# Numerical & offline defaults to prevent OpenBLAS thread/memory exhaustion and offline retries
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from fastapi import FastAPI

from app.api.routes import documents, rag
from app.core.config import settings
from app.core.logging import configure_logging

configure_logging()

app = FastAPI(
    title=settings.APP_NAME,
    description="Offline CPU-only RAG Engineering Assistant — API",
    version="0.3.0",
)

app.include_router(documents.router, prefix=settings.API_V1_PREFIX)
app.include_router(rag.router, prefix=settings.API_V1_PREFIX)


@app.get(f"{settings.API_V1_PREFIX}/health", tags=["system"])
def health_check() -> dict:
    """Basic liveness check. Extended in later modules to report model load status."""
    return {"status": "ok", "service": settings.APP_NAME}
