
from pathlib import Path

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.database.connection import get_db
from app.database import crud
from app.database.models import User
from app.core.dependencies import get_current_user
from app.core.storage import (
    save_uploaded_file,
    validate_file_content,
)
from app.schemas.document import DocumentResponse

from app.ingestion.parsers import parse_document
from app.ingestion.chunking import chunk_records
from app.ingestion.embeddings import generate_embeddings
from app.ingestion.qdrant_indexer import (
    index_document_chunks,
    delete_document_vectors,
    delete_stale_document_vectors,
)

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["Documents"],
)


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    extension = Path(file.filename).suffix.lower()

    file_path, file_size = await save_uploaded_file(file)

    document = None

    try:
        # 1. Validate uploaded file
        validate_file_content(file_path, extension)

        # 2. Create document record in PostgreSQL
        document = crud.create_document(
            db=db,
            filename=Path(file.filename).name,
            file_path=str(file_path.resolve()),
            file_type=extension.lstrip("."),
            file_size=file_size,
            user_id=current_user.id,
        )

        document.status = "processing"
        db.commit()
        db.refresh(document)

        # 3. Extract text
        records = parse_document(str(file_path))

        if not records:
            raise ValueError(
                "No extractable text found in the document."
            )

        # 4. Split extracted text into chunks
        chunks = chunk_records(records)

        if not chunks:
            raise ValueError(
                "No text chunks were generated."
            )

        # 5. Generate embeddings using the shared model
        embedding_model = request.app.state.embedding_model

        embedded_chunks = generate_embeddings(
            chunks,
            embedding_model,
        )

        # 6. Store vectors in Qdrant
        qdrant = request.app.state.qdrant

        indexed_count = index_document_chunks(
            client=qdrant,
            embedded_chunks=embedded_chunks,
            user_id=current_user.id,
            document_id=document.id,
            filename=document.filename,
        )

        if indexed_count != len(embedded_chunks):
            raise RuntimeError(
                "Not all document chunks were indexed."
            )

        # 7. Update PostgreSQL status
        document.status = "indexed"
        db.commit()
        db.refresh(document)

        return document

    except HTTPException:
        if document is None:
            file_path.unlink(missing_ok=True)
        else:
            document.status = "failed"
            db.commit()
        raise

    except Exception as exc:
        if document is None:
            file_path.unlink(missing_ok=True)
        else:
            db.rollback()
            document.status = "failed"
            db.commit()

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document processing failed: {str(exc)}",
        ) from exc

@router.get(
    "/",
    response_model=list[DocumentResponse],
)
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    documents = crud.get_documents_by_user(
        db=db,
        user_id=current_user.id,
    )

    return documents

@router.get(
    "/{document_id}",
    response_model=DocumentResponse,
)
def get_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    document = crud.get_document_by_id(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    return document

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
    # 1. Verify document ownership
    document = crud.get_document_by_id(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    # Preserve the file path before deleting the database record
    file_path = Path(document.file_path)

    # 2. Delete document vectors from Qdrant
    try:
        delete_document_vectors(
            client=request.app.state.qdrant,
            document_id=document.id,
            user_id=current_user.id,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to delete document vectors.",
        ) from exc

    crud.delete_document(
        db=db,
        document=document,
    )

    try:
        file_path.unlink(missing_ok=True)
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document was removed from the database, "
                   "but its physical file could not be deleted.",
        ) from exc


@router.post(
    "/{document_id}/reindex",
    response_model=DocumentResponse,
    status_code=status.HTTP_200_OK,
)
def reindex_document(
    document_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    # 1. Verify document ownership
    document = crud.get_document_by_id(
        db=db,
        document_id=document_id,
        user_id=current_user.id,
    )

    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    file_path = Path(document.file_path)

    # 2. Verify physical file exists
    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Stored document file not found.",
        )

    try:
        # 3. Update status
        document.status = "processing"
        db.commit()
        db.refresh(document)

        # 4. Extract text
        records = parse_document(str(file_path))

        if not records:
            raise ValueError("No extractable text found.")

        # 5. Generate chunks
        chunks = chunk_records(records)

        if not chunks:
            raise ValueError("No chunks generated.")

        # 6. Generate embeddings
        embedding_model = request.app.state.embedding_model

        embedded_chunks = generate_embeddings(
            chunks,
            embedding_model,
        )

        # 7. Upsert new vectors
        qdrant = request.app.state.qdrant

        indexed_count = index_document_chunks(
            client=qdrant,
            embedded_chunks=embedded_chunks,
            user_id=current_user.id,
            document_id=document.id,
            filename=document.filename,
        )

        if indexed_count != len(embedded_chunks):
            raise RuntimeError("Incomplete vector indexing.")

        # 8. Remove stale vectors
        delete_stale_document_vectors(
            client=qdrant,
            document_id=document.id,
            user_id=current_user.id,
            keep_chunk_count=len(embedded_chunks),
        )

        # 9. Update status
        document.status = "indexed"
        db.commit()
        db.refresh(document)

        return document

    except Exception as exc:
        db.rollback()

        document = crud.get_document_by_id(
            db=db,
            document_id=document_id,
            user_id=current_user.id,
        )

        if document is not None:
            document.status = "failed"
            db.commit()

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document reindexing failed: {str(exc)}",
        ) from exc