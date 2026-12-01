"""Boot the real application (app.main) with the heavy services faked."""

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models
from sqlalchemy import inspect, text

from tests.conftest import FakeEmbedder, FakeGroq


class ClosableGroq(FakeGroq):
    def close(self):
        pass


@pytest.fixture()
def booted(monkeypatch):
    import app.main as main
    from app.database.base import Base
    from app.database.connection import engine

    Base.metadata.drop_all(engine)

    memory_qdrant = QdrantClient(":memory:")
    monkeypatch.setattr(main, "SentenceTransformer", lambda name: FakeEmbedder())
    monkeypatch.setattr(main, "QdrantClient", lambda **kwargs: memory_qdrant)
    monkeypatch.setattr(main, "Groq", lambda api_key: ClosableGroq())
    monkeypatch.setattr(main, "RETRIEVAL_MODE", "dense")

    return main, memory_qdrant, engine


def test_startup_creates_tables_collection_and_retriever(booted):
    main, _, _ = booted

    with TestClient(main.app) as client:
        assert client.get("/health").json() == {"status": "healthy"}
        assert client.get("/ready").status_code == 200
        assert main.app.state.retriever is not None


def test_collection_is_created_on_first_boot(booted):
    main, memory_qdrant, _ = booted

    with TestClient(main.app):
        collection = memory_qdrant.get_collection("enterprise_documents_expanded")
        assert collection.config.params.vectors.size == 384


def test_existing_database_is_upgraded_on_boot(booted):
    main, _, engine = booted

    # An old database: messages without the new columns.
    with engine.begin() as connection:
        connection.execute(text(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id INTEGER,"
            " role VARCHAR(20), content TEXT, created_at DATETIME)"
        ))

    with TestClient(main.app):
        columns = {c["name"] for c in inspect(engine).get_columns("messages")}

    assert {"citations", "is_answerable"} <= columns


def test_wrong_vector_settings_stop_the_app_from_starting(booted):
    main, memory_qdrant, _ = booted
    memory_qdrant.create_collection(
        "enterprise_documents_expanded",
        vectors_config=models.VectorParams(size=10, distance=models.Distance.COSINE),
    )

    with pytest.raises(ValueError):
        with TestClient(main.app):
            pass


def test_qdrant_being_down_at_boot_does_not_stop_the_app(booted, monkeypatch):
    main, _, _ = booted

    def down(client):
        raise ConnectionError("qdrant not reachable yet")

    monkeypatch.setattr(main, "ensure_collection", down)

    with TestClient(main.app) as client:
        assert client.get("/health").status_code == 200


def test_cors_origins_come_from_settings(booted):
    main, _, _ = booted
    from app.core.settings import CORS_ORIGINS

    with TestClient(main.app) as client:
        response = client.options(
            "/api/v1/documents/",
            headers={
                "Origin": CORS_ORIGINS[0],
                "Access-Control-Request-Method": "GET",
            },
        )

    assert response.headers["access-control-allow-origin"] == CORS_ORIGINS[0]
