
from sentence_transformers import SentenceTransformer
import numpy as np


from app.core.settings import (
    EMBEDDING_MODEL as MODEL_NAME,
    VECTOR_SIZE as EXPECTED_VECTOR_SIZE,
)


def load_embedding_model():
    """Load the BGE embedding model."""
    model = SentenceTransformer(MODEL_NAME)

    dimension = model.get_embedding_dimension()

    if dimension != EXPECTED_VECTOR_SIZE:
        raise ValueError(
            f"Expected {EXPECTED_VECTOR_SIZE} dimensions, "
            f"but received {dimension}."
        )

    return model


def generate_embeddings(chunks, model):
    """Generate normalized embeddings for document chunks."""

    if not chunks:
        return []

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    )

    if embeddings.shape != (
        len(chunks),
        EXPECTED_VECTOR_SIZE,
    ):
        raise ValueError(
            f"Unexpected embedding shape: {embeddings.shape}"
        )

    results = []

    for chunk, embedding in zip(chunks, embeddings):
        results.append({
            **chunk,
            "embedding": embedding.tolist(),
        })

    return results
