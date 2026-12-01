"""Upload, background indexing and document management over HTTP."""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.core.settings import QDRANT_COLLECTION
from app.database.connection import SessionLocal
from app.database.models import Document

HANDBOOK = (
    "Vacation policy. Full time employees receive twenty five vacation days "
    "every year. Unused vacation days may be carried over for one quarter. "
    "Contractors are not entitled to paid vacation under this policy."
).encode()


def upload(env, account, name="handbook.txt", content=HANDBOOK, mime="text/plain"):
    return env.client.post(
        "/api/v1/documents/upload",
        headers=account.headers,
        files={"file": (name, content, mime)},
    )


def count_vectors(env, document_id=None):
    from qdrant_client import models

    flt = None
    if document_id is not None:
        flt = models.Filter(must=[models.FieldCondition(
            key="document_id", match=models.MatchValue(value=document_id))])
    return env.qdrant.count(
        collection_name=QDRANT_COLLECTION, count_filter=flt, exact=True
    ).count


def get_doc(env, account, document_id):
    return env.client.get(
        f"/api/v1/documents/{document_id}", headers=account.headers
    )


class TestUpload:
    def test_returns_202_processing_then_becomes_indexed(self, env, alice):
        response = upload(env, alice)

        assert response.status_code == 202
        body = response.json()
        # The response is sent before indexing runs.
        assert body["status"] == "processing"
        assert body["filename"] == "handbook.txt"
        assert body["file_type"] == "txt"
        assert body["user_id"] == alice.id

        finished = get_doc(env, alice, body["id"]).json()
        assert finished["status"] == "indexed"
        assert finished["error_message"] is None
        assert count_vectors(env, body["id"]) >= 1

    def test_uploaded_document_appears_in_the_users_list(self, env, alice):
        document_id = upload(env, alice).json()["id"]

        listed = env.client.get("/api/v1/documents/", headers=alice.headers).json()

        assert [d["id"] for d in listed] == [document_id]

    def test_chunks_carry_the_original_filename_as_source(self, env, alice):
        document_id = upload(env, alice, name="My Handbook.txt").json()["id"]

        points, _ = env.qdrant.scroll(
            QDRANT_COLLECTION, limit=10, with_payload=True
        )
        payloads = [p.payload for p in points if p.payload["document_id"] == document_id]

        assert payloads
        assert all(p["source"] == "My Handbook.txt" for p in payloads)
        assert all(p["user_id"] == alice.id for p in payloads)

    def test_directory_parts_are_stripped_from_the_filename(self, env, alice):
        body = upload(env, alice, name="..\\..\\etc\\notes.txt").json()
        assert body["filename"] == "notes.txt"

    def test_very_long_filenames_are_shortened_not_rejected(self, env, alice):
        body = upload(env, alice, name=("a" * 400) + ".txt").json()
        assert len(body["filename"]) == 255
        assert body["filename"].endswith(".txt")

    @pytest.mark.parametrize("name,content,expected", [
        ("notes.exe", b"binary", 400),
        ("notes.md", b"# hello", 400),
        ("empty.txt", b"", 400),
        ("fake.pdf", b"this is not a pdf", 400),
        ("fake.docx", b"this is not a zip", 400),
        ("latin1.txt", "caf\xe9".encode("latin-1"), 400),
    ])
    def test_invalid_files_are_rejected_and_nothing_is_stored(
        self, env, alice, name, content, expected
    ):
        response = upload(env, alice, name=name, content=content)

        assert response.status_code == expected
        assert env.client.get(
            "/api/v1/documents/", headers=alice.headers
        ).json() == []
        assert count_vectors(env) == 0

    def test_oversized_file_is_rejected_with_413(self, env, alice, monkeypatch):
        monkeypatch.setattr("app.core.storage.MAX_FILE_SIZE", 100)

        assert upload(env, alice, content=b"x" * 500).status_code == 413
        assert env.client.get(
            "/api/v1/documents/", headers=alice.headers
        ).json() == []

    def test_requires_authentication(self, env):
        response = env.client.post(
            "/api/v1/documents/upload",
            files={"file": ("a.txt", HANDBOOK, "text/plain")},
        )
        assert response.status_code in (401, 403)


class TestIndexingFailures:
    def test_document_with_no_text_fails_with_a_helpful_reason(self, env, alice):
        document_id = upload(env, alice, content=b"   \n\n   ").json()["id"]

        document = get_doc(env, alice, document_id).json()

        assert document["status"] == "failed"
        assert "text" in document["error_message"].lower()
        assert count_vectors(env, document_id) == 0

    def test_unexpected_error_is_hidden_and_partial_vectors_cleaned(
        self, env, alice, monkeypatch
    ):
        from app.ingestion import pipeline

        real_index = pipeline.index_document_chunks

        def index_then_crash(**kwargs):
            real_index(**kwargs)
            raise RuntimeError("secret internal detail: db password=hunter2")

        monkeypatch.setattr(pipeline, "index_document_chunks", index_then_crash)

        document_id = upload(env, alice).json()["id"]
        document = get_doc(env, alice, document_id).json()

        assert document["status"] == "failed"
        assert "hunter2" not in document["error_message"]
        assert "secret" not in document["error_message"]
        # Vectors written before the crash are removed again.
        assert count_vectors(env, document_id) == 0

    def test_failed_document_can_be_reindexed_once_the_problem_is_fixed(
        self, env, alice, monkeypatch
    ):
        from app.ingestion import pipeline

        def broken(*args, **kwargs):
            raise RuntimeError("embedding service down")

        with monkeypatch.context() as patch:
            patch.setattr(pipeline, "generate_embeddings", broken)
            document_id = upload(env, alice).json()["id"]
            assert get_doc(env, alice, document_id).json()["status"] == "failed"

        response = env.client.post(
            f"/api/v1/documents/{document_id}/reindex", headers=alice.headers
        )

        assert response.status_code == 202
        fixed = get_doc(env, alice, document_id).json()
        assert fixed["status"] == "indexed"
        assert fixed["error_message"] is None
        assert count_vectors(env, document_id) >= 1


class TestReindex:
    def test_reindex_keeps_the_document_searchable(self, env, alice):
        document_id = upload(env, alice).json()["id"]
        before = count_vectors(env, document_id)

        response = env.client.post(
            f"/api/v1/documents/{document_id}/reindex", headers=alice.headers
        )

        assert response.status_code == 202
        assert response.json()["status"] == "processing"
        assert get_doc(env, alice, document_id).json()["status"] == "indexed"
        assert count_vectors(env, document_id) == before

    def test_failed_reindex_keeps_the_previous_vectors(
        self, env, alice, monkeypatch
    ):
        document_id = upload(env, alice).json()["id"]
        before = count_vectors(env, document_id)

        monkeypatch.setattr(
            "app.ingestion.pipeline.generate_embeddings",
            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")),
        )
        env.client.post(
            f"/api/v1/documents/{document_id}/reindex", headers=alice.headers
        )

        assert get_doc(env, alice, document_id).json()["status"] == "failed"
        # The old version is still there to answer questions.
        assert count_vectors(env, document_id) == before


class TestDelete:
    def test_delete_removes_record_vectors_and_file(self, env, alice):
        document_id = upload(env, alice).json()["id"]

        with SessionLocal() as db:
            stored = Path(db.get(Document, document_id).file_path)
        assert stored.is_file()

        response = env.client.delete(
            f"/api/v1/documents/{document_id}", headers=alice.headers
        )

        assert response.status_code == 204
        assert get_doc(env, alice, document_id).status_code == 404
        assert count_vectors(env, document_id) == 0
        assert not stored.exists()

    def test_deleted_document_is_no_longer_found_by_search(self, env, alice):
        document_id = upload(env, alice).json()["id"]
        assert env.retriever.retrieve_context(
            "vacation days", user_id=alice.id
        )

        env.client.delete(f"/api/v1/documents/{document_id}", headers=alice.headers)

        assert env.retriever.retrieve_context(
            "vacation days", user_id=alice.id
        ) == []

    def _set_processing(self, document_id, age):
        with SessionLocal() as db:
            document = db.get(Document, document_id)
            document.status = "processing"
            document.updated_at = datetime.now(timezone.utc) - age
            db.commit()

    def test_cannot_delete_or_reindex_while_processing(self, env, alice):
        document_id = upload(env, alice).json()["id"]
        self._set_processing(document_id, timedelta(seconds=5))

        assert env.client.delete(
            f"/api/v1/documents/{document_id}", headers=alice.headers
        ).status_code == 409
        assert env.client.post(
            f"/api/v1/documents/{document_id}/reindex", headers=alice.headers
        ).status_code == 409
        # Still there, untouched.
        assert get_doc(env, alice, document_id).status_code == 200

    def test_a_job_stuck_for_a_long_time_does_not_block_the_user_forever(
        self, env, alice
    ):
        document_id = upload(env, alice).json()["id"]
        self._set_processing(document_id, timedelta(hours=2))

        assert env.client.delete(
            f"/api/v1/documents/{document_id}", headers=alice.headers
        ).status_code == 204


class TestOwnership:
    def test_other_users_cannot_see_get_delete_or_reindex(self, env, alice, bob):
        document_id = upload(env, alice).json()["id"]

        assert env.client.get(
            "/api/v1/documents/", headers=bob.headers
        ).json() == []
        assert get_doc(env, bob, document_id).status_code == 404
        assert env.client.delete(
            f"/api/v1/documents/{document_id}", headers=bob.headers
        ).status_code == 404
        assert env.client.post(
            f"/api/v1/documents/{document_id}/reindex", headers=bob.headers
        ).status_code == 404

        # Alice's document survived Bob's attempts.
        assert get_doc(env, alice, document_id).json()["status"] == "indexed"
        assert count_vectors(env, document_id) >= 1
