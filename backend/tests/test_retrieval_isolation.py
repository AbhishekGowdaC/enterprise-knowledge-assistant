"""
Retrieval must be scoped to the asking user.

A user sees the shared corpus (chunks with no owner) plus their own uploads,
and never anyone else's. These tests run the real filters against an
in-memory Qdrant, in both dense and hybrid mode.
"""

import uuid

import pytest
from qdrant_client import models

from app.core.settings import QDRANT_COLLECTION
from app.ingestion.embeddings import generate_embeddings
from app.ingestion.qdrant_indexer import (
    delete_document_vectors,
    index_document_chunks,
)

ALICE, BOB = 1, 2

ALICE_TEXT = "Alice private note: the vault passphrase rotation happens every ninety days."
BOB_TEXT = "Bob private note: the sabbatical budget approval needs director signature."
SHARED_TEXT = "Company policy: annual leave is twenty five working days for all staff."


def index_private(qdrant, embedder, *, user_id, document_id, filename, text):
    chunks = [{"text": text, "chunk_index": 0}]
    return index_document_chunks(
        client=qdrant,
        embedded_chunks=generate_embeddings(chunks, embedder),
        user_id=user_id,
        document_id=document_id,
        filename=filename,
    )


def index_shared(qdrant, embedder, *, filename, text):
    """Index like the organisation-wide corpus: no user_id in the payload."""
    vector = embedder.encode(text).tolist()
    qdrant.upsert(
        collection_name=QDRANT_COLLECTION,
        points=[
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"source": filename, "chunk_index": 0, "text": text},
            )
        ],
        wait=True,
    )


def sources(context_parts):
    return {part.split("]")[0].split("Source: ")[1].split(",")[0]
            for part in context_parts}


@pytest.fixture()
def corpus(qdrant, embedder):
    index_private(qdrant, embedder, user_id=ALICE, document_id=10,
                  filename="alice.txt", text=ALICE_TEXT)
    index_private(qdrant, embedder, user_id=BOB, document_id=20,
                  filename="bob.txt", text=BOB_TEXT)
    index_shared(qdrant, embedder, filename="policy.pdf", text=SHARED_TEXT)


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
class TestVisibility:
    def test_user_sees_own_and_shared_but_not_others(
        self, mode, corpus, make_retriever
    ):
        retriever = make_retriever(mode)

        # Words from every document, so all of them match lexically too.
        question = "vault passphrase sabbatical budget annual leave days"

        alice_sees = sources(retriever.retrieve_context(question, user_id=ALICE))
        bob_sees = sources(retriever.retrieve_context(question, user_id=BOB))

        assert alice_sees == {"alice.txt", "policy.pdf"}
        assert bob_sees == {"bob.txt", "policy.pdf"}

    def test_no_user_means_shared_only(self, mode, corpus, make_retriever):
        retriever = make_retriever(mode)
        question = "vault passphrase sabbatical budget annual leave days"

        assert sources(retriever.retrieve_context(question)) == {"policy.pdf"}

    def test_cannot_retrieve_another_users_document_by_asking_about_it(
        self, mode, corpus, make_retriever
    ):
        retriever = make_retriever(mode)

        # Bob asks exactly what Alice's note says.
        context = retriever.retrieve_context(
            "vault passphrase rotation every ninety days", user_id=BOB
        )

        assert all("alice.txt" not in part for part in context)
        assert all("vault passphrase" not in part for part in context)

    def test_unknown_user_id_sees_only_shared(self, mode, corpus, make_retriever):
        retriever = make_retriever(mode)
        context = retriever.retrieve_context(
            "vault passphrase annual leave", user_id=999
        )

        assert sources(context) <= {"policy.pdf"}


class TestKeywordIndexFreshness:
    """Hybrid mode must notice uploads and deletes without a restart."""

    def test_new_upload_becomes_searchable(self, qdrant, embedder, make_retriever):
        retriever = make_retriever("hybrid")

        # Build (and cache) an index while the user has nothing.
        assert retriever.retrieve_context("zebra quarterly forecast", user_id=ALICE) == []

        index_private(qdrant, embedder, user_id=ALICE, document_id=1,
                      filename="forecast.txt",
                      text="The zebra quarterly forecast shows steady growth.")

        context = retriever.retrieve_context(
            "zebra quarterly forecast", user_id=ALICE
        )
        assert sources(context) == {"forecast.txt"}

    def test_deleted_document_disappears(self, qdrant, embedder, make_retriever):
        retriever = make_retriever("hybrid")
        index_private(qdrant, embedder, user_id=ALICE, document_id=1,
                      filename="forecast.txt",
                      text="The zebra quarterly forecast shows steady growth.")

        assert retriever.retrieve_context("zebra forecast", user_id=ALICE)

        delete_document_vectors(qdrant, document_id=1, user_id=ALICE)

        assert retriever.retrieve_context("zebra forecast", user_id=ALICE) == []

    def test_invalidate_picks_up_edits_with_same_chunk_count(
        self, qdrant, embedder, make_retriever
    ):
        retriever = make_retriever("hybrid")
        index_private(qdrant, embedder, user_id=ALICE, document_id=1,
                      filename="memo.txt", text="Original wording about walruses.")
        retriever.retrieve_context("walruses", user_id=ALICE)

        # Re-index with new content; chunk count is unchanged, so the cache
        # cannot detect it on its own.
        index_private(qdrant, embedder, user_id=ALICE, document_id=1,
                      filename="memo.txt", text="Replacement wording about penguins.")
        retriever.invalidate(ALICE)

        context = retriever.retrieve_context("penguins", user_id=ALICE)
        assert any("penguins" in part for part in context)

    def test_one_users_cache_never_serves_another(
        self, corpus, make_retriever
    ):
        retriever = make_retriever("hybrid")
        question = "vault passphrase sabbatical budget"

        retriever.retrieve_context(question, user_id=ALICE)  # warms Alice's cache
        bob_context = retriever.retrieve_context(question, user_id=BOB)

        assert all("alice.txt" not in part for part in bob_context)


def test_empty_collection_is_not_an_error(qdrant, make_retriever):
    for mode in ("dense", "hybrid"):
        assert make_retriever(mode).retrieve_context("anything", user_id=ALICE) == []


def test_missing_collection_is_not_an_error(embedder):
    """A fresh install has no collection until the first upload."""
    from qdrant_client import QdrantClient

    from app.retrieval.hybrid_search import load_chunks, visible_chunk_count

    class MissingCollection:
        """Behaves like a Qdrant server answering 404 for the collection."""

        def __getattr__(self, name):
            from qdrant_client.http.exceptions import UnexpectedResponse

            def call(*args, **kwargs):
                raise UnexpectedResponse(404, "Not Found", b"{}", {})

            return call

    client = MissingCollection()
    assert load_chunks(client, user_id=ALICE) == []
    assert visible_chunk_count(client, ALICE) == 0
