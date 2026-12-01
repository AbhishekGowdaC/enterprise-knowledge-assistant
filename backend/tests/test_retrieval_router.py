"""Router behaviour with the search functions mocked out."""

from unittest.mock import MagicMock, patch

import pytest

from app.retrieval.router import RetrievalRouter

QUESTION = (
    "How many annual leave days do employees "
    "with less than 3 years of service receive?"
)

CHUNK = {
    "id": "chunk-2",
    "source": "employee_handbook (1).pdf",
    "chunk_index": 2,
    "text": (
        "Employees with less than 3 years of service "
        "receive 20 working days of annual leave."
    ),
    "dense_score": 0.91,
}


def make_router(mode, **kwargs):
    reranker = MagicMock()
    reranker.rerank.return_value = [CHUNK]
    return RetrievalRouter(
        MagicMock(),
        MagicMock(),
        mode=mode,
        reranker=reranker if mode == "hybrid" else None,
        **kwargs,
    )


def test_dense_retrieval_formats_source_aware_context():
    with patch(
        "app.retrieval.router.dense_search", return_value=[CHUNK]
    ) as dense_search, patch(
        "app.retrieval.router.load_chunks"
    ) as load_chunks:
        results = make_router("dense").retrieve_context(QUESTION, user_id=7)

    assert len(results) == 1
    assert results[0].startswith("[Source: employee_handbook (1).pdf, chunk: 2]")
    assert "20 working days" in results[0]
    load_chunks.assert_not_called()
    assert dense_search.call_args.kwargs["user_id"] == 7


def test_dense_retrieval_abstains_below_threshold():
    low = {**CHUNK, "dense_score": 0.20}

    with patch("app.retrieval.router.dense_search", return_value=[low]):
        router = make_router("dense", min_similarity=0.45)
        assert router.retrieve_context(QUESTION, user_id=1) == []


def test_hybrid_retrieval_is_scoped_and_reranked():
    with patch(
        "app.retrieval.router.visible_chunk_count", return_value=1
    ), patch(
        "app.retrieval.router.load_chunks", return_value=[CHUNK]
    ) as load_chunks, patch(
        "app.retrieval.router.BM25Okapi"
    ), patch(
        "app.retrieval.router.dense_search", return_value=[CHUNK]
    ) as dense_search, patch(
        "app.retrieval.router.bm25_search", return_value=[CHUNK]
    ), patch(
        "app.retrieval.router.exact_match_search", return_value=[]
    ), patch(
        "app.retrieval.router.reciprocal_rank_fusion", return_value=[CHUNK]
    ) as fusion:
        router = make_router("hybrid")
        results = router.retrieve_context(QUESTION, user_id=7)

    assert len(results) == 1
    assert "chunk: 2" in results[0]
    fusion.assert_called_once()
    router.reranker.rerank.assert_called_once()
    assert load_chunks.call_args.kwargs["user_id"] == 7
    assert dense_search.call_args.kwargs["user_id"] == 7


def test_hybrid_with_nothing_indexed_returns_no_context():
    """A new deployment has no documents yet; that is not an error."""
    with patch(
        "app.retrieval.router.visible_chunk_count", return_value=0
    ), patch("app.retrieval.router.load_chunks", return_value=[]):
        assert make_router("hybrid").retrieve_context(QUESTION, user_id=1) == []


def test_keyword_index_is_cached_until_chunk_count_changes():
    counts = iter([1, 1, 2])

    with patch(
        "app.retrieval.router.visible_chunk_count",
        side_effect=lambda *_: next(counts),
    ), patch(
        "app.retrieval.router.load_chunks", return_value=[CHUNK]
    ) as load_chunks, patch(
        "app.retrieval.router.BM25Okapi"
    ), patch(
        "app.retrieval.router.dense_search", return_value=[]
    ), patch(
        "app.retrieval.router.bm25_search", return_value=[]
    ), patch(
        "app.retrieval.router.exact_match_search", return_value=[]
    ), patch(
        "app.retrieval.router.reciprocal_rank_fusion", return_value=[]
    ):
        router = make_router("hybrid")
        router.retrieve_context(QUESTION, user_id=1)  # builds
        router.retrieve_context(QUESTION, user_id=1)  # cached
        router.retrieve_context(QUESTION, user_id=1)  # count changed: rebuild

    assert load_chunks.call_count == 2


def test_invalid_mode_is_rejected():
    with pytest.raises(ValueError):
        RetrievalRouter(MagicMock(), MagicMock(), mode="invalid")
