
import uuid

from qdrant_client import QdrantClient, models


COLLECTION_NAME = "enterprise_documents"
VECTOR_SIZE = 384
BATCH_SIZE = 64


def ensure_collection(client: QdrantClient):
    """Create the collection if it does not already exist."""

    if client.collection_exists(COLLECTION_NAME):
        collection = client.get_collection(COLLECTION_NAME)

        vector_config = collection.config.params.vectors

        if not isinstance(vector_config, models.VectorParams):
            raise ValueError(
                "Expected a collection with unnamed vectors."
            )

        if vector_config.size != VECTOR_SIZE:
            raise ValueError(
                f"Collection dimension is {vector_config.size}, "
                f"but expected {VECTOR_SIZE}."
            )

        if vector_config.distance != models.Distance.COSINE:
            raise ValueError(
                "Collection must use cosine distance."
            )

        return

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE,
        ),
    )


def index_document_chunks(
    client: QdrantClient,
    embedded_chunks: list[dict],
    user_id: int,
    document_id: int,
    filename: str,
):
    """Store document chunk embeddings and metadata in Qdrant."""

    if not embedded_chunks:
        return 0

    ensure_collection(client)

    points = []

    for chunk in embedded_chunks:

        embedding = chunk["embedding"]

        if len(embedding) != VECTOR_SIZE:
            raise ValueError(
                f"Invalid vector dimension: {len(embedding)}"
            )

        chunk_index = chunk["chunk_index"]

        # Stable IDs make reindexing the same document idempotent.
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                f"document:{document_id}:chunk:{chunk_index}",
            )
        )

        payload = {
            "user_id": user_id,
            "document_id": document_id,
            "filename": filename,
            "chunk_index": chunk_index,
            "text": chunk["text"],
            "file_type": chunk.get("file_type"),
            "page": chunk.get("page"),
        }

        points.append(
            models.PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload,
            )
        )

    # Insert vectors in batches.
    for start in range(0, len(points), BATCH_SIZE):
        batch = points[start:start + BATCH_SIZE]

        client.upsert(
            collection_name=COLLECTION_NAME,
            points=batch,
            wait=True,
        )

    return len(points)
def delete_document_vectors(
    client: QdrantClient,
    document_id: int,
    user_id: int,
) -> None:
    """Delete vectors belonging to a specific user's document."""

    document_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            ),
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(value=user_id),
            ),
        ]
    )

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=document_filter,
        ),
        wait=True,
    )
def delete_stale_document_vectors(
    client: QdrantClient,
    document_id: int,
    user_id: int,
    keep_chunk_count: int,
) -> None:
    """Delete old chunks beyond the current document's chunk count."""

    stale_filter = models.Filter(
        must=[
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            ),
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(value=user_id),
            ),
            models.FieldCondition(
                key="chunk_index",
                range=models.Range(gte=keep_chunk_count),
            ),
        ]
    )

    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=stale_filter,
        ),
        wait=True,
    )
