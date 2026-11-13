import zipfile
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

UPLOAD_DIR = Path(
    os.getenv(
        "UPLOAD_DIR",
        str(PROJECT_ROOT / "uploads"),
    )
).resolve()

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".docx",
    ".txt",
}

CHUNK_SIZE = 1024 * 1024  # 1 MB


from uuid import uuid4

from fastapi import UploadFile, HTTPException, status


async def save_uploaded_file(
    file: UploadFile,
) -> tuple[Path, int]:

    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF, DOCX and TXT files are supported.",
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    stored_filename = f"{uuid4().hex}{extension}"
    file_path = UPLOAD_DIR / stored_filename

    total_size = 0

    try:
        with file_path.open("wb") as destination:

            while chunk := await file.read(CHUNK_SIZE):

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail="Maximum file size is 10 MB.",
                    )

                destination.write(chunk)

        if total_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty.",
            )

        return file_path, total_size

    except Exception:
        file_path.unlink(missing_ok=True)
        raise

    finally:
        await file.close()


def validate_file_content(file_path: Path, extension: str) -> None:

    if extension == ".pdf":
        with file_path.open("rb") as uploaded_file:
            signature = uploaded_file.read(5)

        if signature != b"%PDF-":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid PDF file content.",
            )

    elif extension == ".docx":
        try:
            with zipfile.ZipFile(file_path) as document:
                file_names = set(document.namelist())

                if (
                    "[Content_Types].xml" not in file_names
                    or "word/document.xml" not in file_names
                ):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Invalid DOCX file content.",
                    )

        except zipfile.BadZipFile:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid DOCX file content.",
            )

    elif extension == ".txt":
        try:
            with file_path.open("r", encoding="utf-8-sig") as uploaded_file:
                for line in uploaded_file:
                    pass

        except UnicodeDecodeError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="TXT file must contain valid UTF-8 text.",
            )
