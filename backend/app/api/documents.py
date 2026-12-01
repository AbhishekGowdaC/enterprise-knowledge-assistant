import logging
from pathlib import Path, PurePosixPath

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session

from app.database.connection import SessionLocal, get_db
from app.database import crud
from app.database.models import Document, User
from app.core.dependencies import get_current_user
from app.core.storage import (
    save_uploaded_file,
    validate_file_content,
)
from app.schemas.document import DocumentResponse

from app.ingestion.pipeline import (
    PROCESSING,
    is_busy,
    run_ingestion_job,
)
from app.ingestion.qdrant_indexer import delete_document_vectors

logger = logging.getLogger(__name__)

MAX_DISPLAY_NAME_LENGTH = 255

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"],
)


def _display_name(raw_filename: str) -> str:
    """The filename as shown to users: no directories, no control characters."""

    name = PurePosixPath(raw_filename.replace("\\", "/")).name.strip()
    name = "".join(ch for ch in name if ch.isprintable()) or "document"

    if len(name) > MAX_DISPLAY_NAME_LENGTH:
        suffix = Path(name).suffix
        name = name[: MAX_DISPLAY_NAME_LENGTH - len(suffix)] + suffix

    return name


def _get_owned_document(
    db: Session,
    document_id: int,
    user_id: int,
) -> Document:
    document = crud.get_document_by_id(
        db=db,
        document_id=document_id,
        user_id=user_id,
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return document


def _schedule_indexing(
    background_tasks: BackgroundTasks,
    request: Request,
    document: Document,
    user: User,
    replace_existing: bool,
) -> None:
    background_tasks.add_task(
        run_ingestion_job,
        document.id,
        user.id,
        request.app.state.embedding_model,
        request.app.state.qdrant,
        request.app.state.retriever,
        SessionLocal,
        replace_existing,
    )


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def upload_document(
    request: Request,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Accept a file and index it in the background.

    Returns 202 with the document in ``processing`` state. Poll
    ``GET /api/v1/documents/{id}`` (or the list) until it is ``indexed`` or
    ``failed``.
    """

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    display_name = _display_name(file.filename)
    extension = Path(display_name).suffix.lower()

    file_path, file_size = await save_uploaded_file(file)

    try:
        # Both calls do blocking I/O, so keep them off the event loop.
        await run_in_threadpool(
            validate_file_content,
            file_path,
            extension,
        )

        document = await run_in_threadpool(
            crud.create_document,
            db=db,
            filename=display_name,
            file_path=str(file_path.resolve()),
            file_type=extension.lstrip("."),
            file_size=file_size,
            user_id=current_user.id,
            status=PROCESSING,
        )

    except Exception:
        file_path.unlink(missing_ok=True)
        raise

    _schedule_indexing(
        background_tasks,
        request,
        document,
        current_user,
        replace_existing=False,
    )

    return document


@router.get(
    "/",
    response_model=list[DocumentResponse],
)
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return crud.get_documents_by_user(
        db=db,
        user_id=current_user.id,
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
)
def get_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return _get_owned_document(db, document_id, current_user.id)


@router.delete(
    "/{document_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_document(
    document_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    document = _get_owned_document(db, document_id, current_user.id)

    if is_busy(document):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This document is still being processed. "
                   "Try again in a moment.",
        )

    file_path = Path(document.file_path)

    try:
        delete_document_vectors(
            client=request.app.state.qdrant,
            document_id=document.id,
            user_id=current_user.id,
        )
    except Exception as exc:
        logger.exception("Could not delete vectors for document %s", document_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Could not remove the document from the search index. "
                   "Please try again.",
        ) from exc

    crud.delete_document(db=db, document=document)
    request.app.state.retriever.invalidate(current_user.id)

    try:
        file_path.unlink(missing_ok=True)
    except OSError:
        # The record and vectors are gone, so the document is deleted as far
        # as the user is concerned. A leftover file is only wasted disk.
        logger.warning("Could not delete stored file %s", file_path, exc_info=True)


@router.post(
    "/{document_id}/reindex",
    response_model=DocumentResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
def reindex_document(
    document_id: int,
    request: Request,
    background_tasks: BackgroundTasks,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    document = _get_owned_document(db, document_id, current_user.id)

    if is_busy(document):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This document is already being processed.",
        )

    if not Path(document.file_path).is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored document file not found.",
        )

    document.status = PROCESSING
    document.error_message = None
    db.commit()
    db.refresh(document)

    _schedule_indexing(
        background_tasks,
        request,
        document,
        current_user,
        replace_existing=True,
    )

    return document
