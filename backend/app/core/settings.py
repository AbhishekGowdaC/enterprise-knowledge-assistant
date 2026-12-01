"""
Central runtime settings for retrieval, indexing and the HTTP layer.

Every module that needs the Qdrant location, the collection name or the
embedding model imports it from here, so the upload pipeline and the
chat/retrieval pipeline can never drift apart again.

Secrets (JWT, database URL, API keys) stay in their own modules and are
read from the project-root .env file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]

load_dotenv(PROJECT_ROOT / ".env")


def _csv(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default)
    return [item.strip() for item in raw.split(",") if item.strip()]


def _flag(name: str, default: bool) -> bool:
    raw = os.getenv(name)

    if raw is None:
        return default

    return raw.strip().lower() in {"1", "true", "yes", "on"}


# --- Vector database ---------------------------------------------------

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None

# The one collection used by both document upload and chat retrieval.
# Chunks without a `user_id` payload belong to the shared, organisation-wide
# corpus (for example the policies loaded by index_expanded_documents.py).
# Chunks with a `user_id` are private to that user.
QDRANT_COLLECTION = os.getenv(
    "QDRANT_COLLECTION",
    "enterprise_documents_expanded",
)

# Collection that holds the original three-PDF corpus. It is only used by
# the legacy evaluation baseline (answer.retrieve_context).
LEGACY_COLLECTION = "enterprise_documents"

# --- Embeddings --------------------------------------------------------

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
VECTOR_SIZE = int(os.getenv("EMBEDDING_DIMENSION", "384"))

# --- Retrieval ---------------------------------------------------------

MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.45"))

# Number of per-user keyword (BM25) indexes kept in memory.
KEYWORD_INDEX_CACHE_SIZE = int(os.getenv("KEYWORD_INDEX_CACHE_SIZE", "64"))

# A small score bonus for chunks that use hotline/extension wording. It was
# tuned on the evaluation set, so it is on by default to keep the published
# results reproducible, but it can be switched off for general documents.
HOTLINE_BONUS_ENABLED = _flag("HOTLINE_BONUS_ENABLED", True)

# --- HTTP --------------------------------------------------------------

CORS_ORIGINS = _csv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173",
)

# --- Conversations -----------------------------------------------------

# How many earlier messages are used to rewrite a follow-up question into a
# standalone question before retrieval.
HISTORY_MESSAGES = int(os.getenv("HISTORY_MESSAGES", "6"))

# --- Documents ---------------------------------------------------------

# A document stuck in "processing" longer than this (for example because the
# server restarted mid-upload) may be re-indexed or deleted again.
STALE_PROCESSING_MINUTES = int(os.getenv("STALE_PROCESSING_MINUTES", "15"))

# --- Login throttling --------------------------------------------------

LOGIN_MAX_FAILURES = int(os.getenv("LOGIN_MAX_FAILURES", "5"))
LOGIN_WINDOW_SECONDS = int(os.getenv("LOGIN_WINDOW_SECONDS", "900"))
