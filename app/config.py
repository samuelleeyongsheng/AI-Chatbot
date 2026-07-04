"""Environment-driven settings shared across the app.

Everything is configurable via environment variables (loaded from a local ``.env``
file if present) so the same code runs locally and inside Docker without edits.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Project root = parent of the app/ package directory.
BASE_DIR = Path(__file__).resolve().parent.parent

DOCS_DIR = Path(os.getenv("DOCS_DIR", str(BASE_DIR / "docs")))
RAW_DIR = Path(os.getenv("RAW_DIR", str(BASE_DIR / "raw")))
KB_DIR = Path(os.getenv("KB_DIR", str(BASE_DIR / ".kb")))

# Strategy A persistence (inspectable JSON section index).
INDEX_JSON = KB_DIR / "index.json"
# Strategy B persistence (FAISS index + sidecar metadata).
FAISS_DIR = KB_DIR / "faiss_index"
FAISS_INDEX_FILE = FAISS_DIR / "index.faiss"
FAISS_META_FILE = FAISS_DIR / "metadata.json"

# Gemini / Google config.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip()
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-004").strip()

# Retrieval behaviour.
DEFAULT_MODE = os.getenv("DEFAULT_MODE", "markdown_kb").strip()
TOP_K = int(os.getenv("TOP_K", "4"))
BM25_MIN_SCORE = float(os.getenv("BM25_MIN_SCORE", "1.0"))
VECTOR_MIN_SCORE = float(os.getenv("VECTOR_MIN_SCORE", "0.45"))

# The exact phrase the bot must return when retrieval is too weak to ground an answer.
CANNOT_CONFIRM = "I cannot confirm from the knowledge base."


def has_api_key() -> bool:
    """True when a Gemini API key is configured (required for embeddings + generation)."""
    return bool(GOOGLE_API_KEY)
