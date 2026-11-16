# Package marker for backend
import os
import sys
from pathlib import Path

# Ensure backend directory is in sys.path so 'app' is importable when running from project root
_backend_dir = str(Path(__file__).resolve().parent)
if _backend_dir not in sys.path:
    sys.path.insert(0, _backend_dir)

# Numerical & offline defaults to prevent OpenBLAS thread/memory exhaustion and offline retries
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
