"""
Shared test setup.

Everything here is offline: a throw-away SQLite database, an in-memory
Qdrant, and fakes for the embedding model, reranker and LLM. The real
DATABASE_URL from your .env is deliberately overridden so a test run can
never touch your actual data.
"""

import hashlib
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

_TMP = Path(tempfile.mkdtemp(prefix="eka-tests-"))

# Must be set before any `app` module is imported. Forced, not defaulted.
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP / 'test.db'}"
os.environ["UPLOAD_DIR"] = str(_TMP / "uploads")
os.environ["JWT_SECRET_KEY"] = "test-secret-key-for-unit-tests-only"
os.environ["GROQ_API_KEY"] = "test-key"
os.environ["GROQ_MODEL"] = "test-model"
os.environ["QDRANT_URL"] = "http://localhost:6333"

# The real sentence-transformers pulls in torch. Tests never need it, so use
# a stand-in when it is not installed. If it is installed it is left alone.
try:
    import sentence_transformers  # noqa: F401
except ImportError:
    stub = types.ModuleType("sentence_transformers")

    class _Unavailable:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("sentence-transformers is stubbed in tests.")

    stub.SentenceTransformer = _Unavailable
    stub.CrossEncoder = _Unavailable
    sys.modules["sentence_transformers"] = stub


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

VECTOR_SIZE = 384


class FakeEmbedder:
    """Deterministic bag-of-words embeddings: shared words => similar vectors."""

    def _embed(self, text):
        vector = np.zeros(VECTOR_SIZE, dtype=np.float32)

        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.md5(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % VECTOR_SIZE] += 1.0

        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            return self._embed(texts)

        return np.stack([self._embed(text) for text in texts])


class FakeReranker:
    """Keeps the fused ranking, which is enough to test visibility."""

    def rerank(self, question, candidates, top_k=5):
        ranked = sorted(
            candidates,
            key=lambda item: item.get("rrf_score", 0.0),
            reverse=True,
        )
        return ranked[:top_k]


class FakeGroq:
    """
    Stands in for the Groq client.

    Answer calls (JSON mode) cite the first chunk found in the prompt, so a
    test can see exactly which documents reached the model. Question-rewrite
    calls return ``rewrite_to`` or the follow-up unchanged.
    """

    CHUNK_HEADER = re.compile(r"\[Source: (.+?), chunk: (\d+)\]")

    def __init__(self):
        self.calls = []
        self.rewrite_to = None
        self.answer_outputs = []  # raw strings returned in order, if set
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    @property
    def answer_prompts(self):
        return [
            call["messages"][0]["content"]
            for call in self.calls
            if call.get("response_format")
        ]

    @property
    def rewrite_calls(self):
        return [call for call in self.calls if not call.get("response_format")]

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"][0]["content"]

        if kwargs.get("response_format"):
            if self.answer_outputs:
                content = self.answer_outputs.pop(0)
            else:
                context = prompt.split("<context>")[-1].split("</context>")[0]
                match = self.CHUNK_HEADER.search(context)

                if match:
                    content = json.dumps({
                        "answer": f"Per {match.group(1)}: see the document.",
                        "citations": [{
                            "source": match.group(1),
                            "chunk_index": int(match.group(2)),
                        }],
                        "is_answerable": True,
                    })
                else:
                    content = json.dumps({
                        "answer": "I don't have enough information in the "
                                  "available documents to answer that question.",
                        "citations": [],
                        "is_answerable": False,
                    })
        else:
            if callable(self.rewrite_to):
                content = self.rewrite_to(prompt)
            elif self.rewrite_to is not None:
                content = self.rewrite_to
            else:
                content = prompt.rsplit("FOLLOW-UP QUESTION:\n", 1)[-1]

        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def embedder():
    return FakeEmbedder()


@pytest.fixture()
def qdrant():
    from qdrant_client import QdrantClient
    from app.ingestion.qdrant_indexer import ensure_collection

    client = QdrantClient(":memory:")
    ensure_collection(client)
    yield client
    client.close()


@pytest.fixture()
def make_retriever(embedder, qdrant):
    from app.retrieval.router import RetrievalRouter

    def build(mode="dense", min_similarity=0.05):
        return RetrievalRouter(
            embedding_model=embedder,
            qdrant=qdrant,
            mode=mode,
            top_k=5,
            min_similarity=min_similarity,
            reranker=FakeReranker() if mode == "hybrid" else None,
        )

    return build


@pytest.fixture()
def groq():
    return FakeGroq()


@pytest.fixture()
def env(embedder, qdrant, make_retriever, groq):
    """A complete app with fakes wired in, plus a test client."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.auth import login_throttle, router as auth_router
    from app.api.documents import router as documents_router
    from app.api.routes import router as chat_router
    from app.database.base import Base
    from app.database.connection import engine
    import app.database  # noqa: F401  (registers the models)
    from app.exceptions.custom_exceptions import (
        LLMServiceUnavailableError,
        VectorDatabaseUnavailableError,
    )
    from app.exceptions.handlers import (
        llm_exception_handler,
        vector_database_exception_handler,
    )

    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    login_throttle._failures.clear()

    app = FastAPI()
    app.include_router(auth_router)
    app.include_router(chat_router)
    app.include_router(documents_router)
    app.add_exception_handler(LLMServiceUnavailableError, llm_exception_handler)
    app.add_exception_handler(
        VectorDatabaseUnavailableError, vector_database_exception_handler
    )

    retriever = make_retriever("dense")
    app.state.embedding_model = embedder
    app.state.qdrant = qdrant
    app.state.groq_client = groq
    app.state.retriever = retriever

    return SimpleNamespace(
        app=app,
        client=TestClient(app),
        qdrant=qdrant,
        retriever=retriever,
        groq=groq,
        embedder=embedder,
    )


class Account:
    """A registered user with ready-made auth headers."""

    def __init__(self, client, email, password="correct-horse-battery"):
        self.email = email
        self.password = password

        created = client.post(
            "/api/v1/auth/register",
            json={"email": email, "password": password},
        )
        assert created.status_code == 201, created.text
        self.id = created.json()["id"]

        login = client.post(
            "/api/v1/auth/login",
            json={"email": email, "password": password},
        )
        assert login.status_code == 200, login.text
        self.headers = {
            "Authorization": f"Bearer {login.json()['access_token']}"
        }


@pytest.fixture()
def alice(env):
    return Account(env.client, "alice@mail.com")


@pytest.fixture()
def bob(env):
    return Account(env.client, "bob@mail.com")
