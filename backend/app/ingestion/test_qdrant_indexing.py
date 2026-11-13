
from pathlib import Path

from qdrant_client import QdrantClient

from app.ingestion.parsers import parse_html
from app.ingestion.chunking import chunk_records
from app.ingestion.embeddings import (
    load_embedding_model,
    generate_embeddings,
)
from app.ingestion.qdrant_indexer import (
    index_document_chunks,
    COLLECTION_NAME,
)


BASE_DIR = Path(__file__).resolve().parents[3]

SAMPLE_FILE = (
    BASE_DIR
    / "data"
    / "test_documents"
    / "sample.html"
)


def test_qdrant_indexing():

    # 1. Extract text
    records = parse_html(str(SAMPLE_FILE))

    # 2. Create chunks
    chunks = chunk_records(
        records,
        chunk_size=800,
        chunk_overlap=120,
    )

    # 3. Generate embeddings
    model = load_embedding_model()
    embedded_chunks = generate_embeddings(chunks, model)

    # 4. Connect to Qdrant
    client = QdrantClient(url="http://localhost:6333")

    try:
        # Use test IDs rather than real user/document IDs.
        indexed_count = index_document_chunks(
            client=client,
            embedded_chunks=embedded_chunks,
            user_id=999999,
            document_id=999999,
            filename="sample.html",
        )

        print("\nIndexed vectors:", indexed_count)

        # 5. Verify stored points
        result = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter={
                "must": [
                    {
                        "key": "document_id",
                        "match": {"value": 999999},
                    },
                    {
                        "key": "user_id",
                        "match": {"value": 999999},
                    },
                ]
            },
            limit=100,
            with_payload=True,
            with_vectors=True,
        )

        points = result[0]

        assert len(points) == indexed_count
        assert all(point.payload["filename"] == "sample.html" for point in points)
        assert all(len(point.vector) == 384 for point in points)

        print("Stored vectors:", len(points))
        print("Vector dimension:", len(points[0].vector))
        print("Payload:", points[0].payload)
        print("\nQdrant indexing test: PASS")

    finally:
        client.close()


if __name__ == "__main__":
    test_qdrant_indexing()
