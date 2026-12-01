"""
Background indexing of uploaded documents.

The upload endpoint stores the file, creates a ``processing`` record and
returns immediately. ``run_ingestion_job`` then parses, chunks, embeds and
indexes the file, and records the outcome on the document so the frontend
can poll for it.
"""

import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.core.settings import STALE_PROCESSING_MINUTES
from app.database import crud
from app.ingestion.chunking import chunk_records
from app.ingestion.embeddings import generate_embeddings
from app.ingestion.parsers import parse_document
from app.ingestion.qdrant_indexer import (
    delete_document_vectors,
    delete_stale_document_vectors,
    index_document_chunks,
)

logger = logging.getLogger(__name__)

PROCESSING = "processing"
INDEXED = "indexed"
FAILED = "failed"

GENERIC_FAILURE = (
    "Indexing failed unexpectedly. Try re-indexing the document; "
    "if it keeps failing, contact support."
)

# Embedding is CPU-heavy. Running one job at a time keeps a burst of uploads
# from starving chat requests of CPU.
_INGEST_LOCK = threading.Lock()


class IngestionError(Exception):
    """A problem with the document itself. The message is safe to show."""


def is_busy(document) -> bool:
    """True while a document is being indexed and the job is still alive."""

    if document.status != PROCESSING:
        return False

    updated = document.updated_at

    if updated is None:
        return False

    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)

    age = datetime.now(timezone.utc) - updated

    # A job that has been "processing" for this long was almost certainly
    # killed by a restart. Treat it as finished so the user is not stuck.
    return age < timedelta(minutes=STALE_PROCESSING_MINUTES)


def index_file(
    *,
    file_path: Path,
    document_id: int,
    user_id: int,
    filename: str,
    embedding_model,
    qdrant,
    replace_existing: bool,
) -> int:
    """Parse, chunk, embed and index one file. Returns the chunk count."""

    try:
        records = parse_document(str(file_path))
    except Exception as exc:
        logger.warning("Could not parse %s: %s", filename, exc)
        raise IngestionError(
            "The file could not be read. It may be corrupted or "
            "password-protected."
        ) from exc

    if not records:
        raise IngestionError(
            "No text could be extracted. Scanned or image-only documents "
            "are not supported yet."
        )

    chunks = chunk_records(records)

    if not chunks:
        raise IngestionError(
            "The document does not contain enough text to index."
        )

    embedded_chunks = generate_embeddings(chunks, embedding_model)

    indexed_count = index_document_chunks(
        client=qdrant,
        embedded_chunks=embedded_chunks,
        user_id=user_id,
        document_id=document_id,
        filename=filename,
    )

    if indexed_count != len(embedded_chunks):
        raise RuntimeError("Not all document chunks were indexed.")

    if replace_existing:
        delete_stale_document_vectors(
            client=qdrant,
            document_id=document_id,
            user_id=user_id,
            keep_chunk_count=len(embedded_chunks),
        )

    return indexed_count


def run_ingestion_job(
    document_id: int,
    user_id: int,
    embedding_model,
    qdrant,
    retriever,
    session_factory,
    replace_existing: bool = False,
) -> None:
    """
    Index a stored document and record the result on its database row.

    Runs outside the request, so it opens its own database session. It never
    raises: any failure is recorded on the document as ``failed``.
    """

    db = session_factory()

    try:
        document = crud.get_document_by_id(db, document_id, user_id)

        if document is None:
            logger.warning(
                "Document %s vanished before indexing started.",
                document_id,
            )
            return

        try:
            with _INGEST_LOCK:
                chunk_count = index_file(
                    file_path=Path(document.file_path),
                    document_id=document.id,
                    user_id=user_id,
                    filename=document.filename,
                    embedding_model=embedding_model,
                    qdrant=qdrant,
                    replace_existing=replace_existing,
                )

            document.status = INDEXED
            document.error_message = None
            logger.info(
                "Indexed document %s (%d chunks).",
                document_id,
                chunk_count,
            )

        except IngestionError as exc:
            document.status = FAILED
            document.error_message = str(exc)
            _discard_partial_vectors(
                qdrant, document_id, user_id, replace_existing
            )

        except Exception:
            logger.exception("Indexing document %s failed.", document_id)
            document.status = FAILED
            document.error_message = GENERIC_FAILURE
            _discard_partial_vectors(
                qdrant, document_id, user_id, replace_existing
            )

        db.commit()

    except Exception:
        logger.exception(
            "Could not record the indexing result for document %s.",
            document_id,
        )
        db.rollback()

    finally:
        try:
            retriever.invalidate(user_id)
        except Exception:
            logger.exception("Could not invalidate the keyword index.")

        db.close()


def _discard_partial_vectors(qdrant, document_id, user_id, replace_existing):
    """
    Remove vectors left behind by a half-finished first-time index.

    A failed re-index keeps whatever was already searchable, because the
    previous version may still be perfectly usable.
    """

    if replace_existing:
        return

    try:
        delete_document_vectors(
            client=qdrant,
            document_id=document_id,
            user_id=user_id,
        )
    except Exception:
        logger.warning(
            "Could not clean up vectors for failed document %s.",
            document_id,
            exc_info=True,
        )
