from app.generation.answer import validate_citations
from app.schemas.rag_response import Citation

CONTEXT = [
    "[Source: employee_handbook (1).pdf, chunk: 4]\n"
    "Employees receive 10 paid sick leave days per year."
]


def test_valid_citation():
    valid, message = validate_citations(
        [Citation(source="employee_handbook (1).pdf", chunk_index=4)],
        CONTEXT,
    )
    assert valid is True, message


def test_fabricated_chunk_is_rejected():
    valid, message = validate_citations(
        [Citation(source="employee_handbook (1).pdf", chunk_index=99)],
        CONTEXT,
    )
    assert valid is False
    assert "not found" in message.lower()


def test_fabricated_source_is_rejected():
    valid, _ = validate_citations(
        [Citation(source="invented.pdf", chunk_index=4)],
        CONTEXT,
    )
    assert valid is False


def test_every_citation_must_match():
    valid, _ = validate_citations(
        [
            Citation(source="employee_handbook (1).pdf", chunk_index=4),
            Citation(source="employee_handbook (1).pdf", chunk_index=5),
        ],
        CONTEXT,
    )
    assert valid is False


def test_filenames_with_commas_and_brackets_validate():
    context = ["[Source: Q3, final [v2].pdf, chunk: 0]\nText."]
    valid, message = validate_citations(
        [Citation(source="Q3, final [v2].pdf", chunk_index=0)],
        context,
    )
    assert valid is True, message
