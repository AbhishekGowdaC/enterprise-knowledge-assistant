
from pathlib import Path

from app.ingestion.parsers import parse_html
from app.ingestion.chunking import chunk_records
from app.ingestion.embeddings import (
    load_embedding_model,
    generate_embeddings,
)


BASE_DIR = Path(__file__).resolve().parents[3]

SAMPLE_FILE = (
    BASE_DIR
    / "data"
    / "test_documents"
    / "sample.html"
)


def test_embedding_pipeline():

    # 1. Extract document text
    records = parse_html(str(SAMPLE_FILE))

    # 2. Split extracted text into chunks
    chunks = chunk_records(
        records,
        chunk_size=800,
        chunk_overlap=120,
    )

    # 3. Load embedding model
    model = load_embedding_model()

    # 4. Generate embeddings
    embedded_chunks = generate_embeddings(
        chunks,
        model,
    )

    # 5. Validate results
    assert len(embedded_chunks) == len(chunks)

    for item in embedded_chunks:
        assert len(item["embedding"]) == 384
        assert item["text"]
        assert item["source"]
        assert "chunk_index" in item

    print("\nEmbedding pipeline: PASS")
    print("Number of chunks:", len(embedded_chunks))
    print(
        "Embedding dimension:",
        len(embedded_chunks[0]["embedding"])
    )

    print("\nFirst embedded chunk:")
    print(embedded_chunks[0]["text"])


if __name__ == "__main__":
    test_embedding_pipeline()
