
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader
from docx import Document


def parse_pdf(file_path: str) -> list[dict]:
    path = Path(file_path)
    reader = PdfReader(str(path))
    records = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            records.append({
                "text": text.strip(),
                "source": path.name,
                "page": page_number,
                "file_type": "pdf",
            })

    return records


def parse_html(file_path: str) -> list[dict]:
    path = Path(file_path)
    html = path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "html.parser")

    for element in soup(["script", "style", "nav", "footer"]):
        element.decompose()

    text = soup.get_text(separator=" ", strip=True)

    return [{
        "text": text,
        "source": path.name,
        "page": None,
        "file_type": "html",
    }] if text else []


def parse_docx(file_path: str) -> list[dict]:
    path = Path(file_path)
    document = Document(str(path))

    text_parts = []

    # Extract paragraphs
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()

        if text:
            text_parts.append(text)

    # Extract tables
    for table in document.tables:
        for row in table.rows:
            row_text = [
                cell.text.strip()
                for cell in row.cells
                if cell.text.strip()
            ]

            if row_text:
                text_parts.append(" | ".join(row_text))

    text = "\n".join(text_parts)

    return [{
        "text": text,
        "source": path.name,
        "page": None,
        "file_type": "docx",
    }] if text else []


def parse_txt(file_path: str) -> list[dict]:
    path = Path(file_path)

    text = path.read_text(
        encoding="utf-8-sig"
    ).strip()

    return [{
        "text": text,
        "source": path.name,
        "page": None,
        "file_type": "txt",
    }] if text else []


def parse_document(file_path: str) -> list[dict]:
    path = Path(file_path)

    extension = path.suffix.lower()

    parsers = {
        ".pdf": parse_pdf,
        ".html": parse_html,
        ".docx": parse_docx,
        ".txt": parse_txt,
    }

    parser = parsers.get(extension)

    if parser is None:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    return parser(str(path))
