import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from app.core.settings import KEYWORD_INDEX_CACHE_SIZE
from app.retrieval.hybrid_search import (
    COLLECTION_NAME,
    TOP_K,
    load_chunks,
    visible_chunk_count,
    dense_search,
    bm25_search,
    exact_match_search,
    reciprocal_rank_fusion,
    tokenize,
)

from app.retrieval.reranker import CrossEncoderReranker

logger = logging.getLogger(__name__)


@dataclass
class KeywordIndex:
    """BM25 index over the chunks one user is allowed to see."""

    chunks: list[dict]
    bm25: BM25Okapi
    chunk_count: int


class RetrievalRouter:
    """
    Selects dense or hybrid retrieval, always scoped to one user.

    Every call to ``retrieve_context`` takes a ``user_id``. The user sees
    the shared (ownerless) corpus plus their own uploads, never anyone
    else's. With ``user_id=None`` only the shared corpus is searched.

    Hybrid mode keeps one BM25 index per user (shared + private chunks),
    built lazily and cached with an LRU limit. An index is rebuilt when the
    number of chunks the user can see changes, or when ``invalidate`` is
    called after an upload, re-index or delete.
    """

    def __init__(
        self,
        embedding_model,
        qdrant,
        mode="dense",
        top_k=TOP_K,
        min_similarity=0.45,
        reranker=None,
        max_cached_indexes=KEYWORD_INDEX_CACHE_SIZE,
    ):
        self.embedding_model = embedding_model
        self.qdrant = qdrant
        self.mode = mode.strip().lower()
        self.top_k = top_k
        self.min_similarity = min_similarity

        if self.mode not in ("dense", "hybrid"):
            raise ValueError(
                f"Unsupported retrieval mode: {self.mode}. "
                "Choose 'dense' or 'hybrid'."
            )

        self.reranker = reranker

        if self.mode == "hybrid" and self.reranker is None:
            self.reranker = CrossEncoderReranker(
                model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                device="cpu",
            )

        self._max_cached_indexes = max(1, max_cached_indexes)
        self._indexes: OrderedDict[int | None, KeywordIndex] = OrderedDict()
        self._lock = threading.Lock()

        if self.mode == "hybrid":
            logger.info(
                "Hybrid retrieval ready (collection: %s). "
                "Keyword indexes are built per user on first use.",
                COLLECTION_NAME,
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve_context(self, question, user_id=None):
        """Return formatted source-aware context chunks visible to a user."""

        if self.mode == "dense":
            results = self._dense_retrieve(question, user_id)
        else:
            results = self._hybrid_retrieve(question, user_id)

        context_parts = []

        for item in results[:self.top_k]:
            text = item.get("text", "").strip()

            if not text:
                continue

            source = item.get("source", "unknown")
            chunk_index = item.get("chunk_index", "unknown")

            context_parts.append(
                f"[Source: {source}, chunk: {chunk_index}]\n{text}"
            )

        return context_parts

    def invalidate(self, user_id=None):
        """Drop a user's cached keyword index (call after upload/delete)."""
        with self._lock:
            self._indexes.pop(user_id, None)

    # ------------------------------------------------------------------
    # Dense retrieval
    # ------------------------------------------------------------------

    def _dense_retrieve(self, question, user_id):
        """Use the existing dense-search configuration."""

        dense_results = dense_search(
            question,
            self.embedding_model,
            self.qdrant,
            user_id=user_id,
        )

        # Preserve the existing dense retrieval abstention threshold.
        if not dense_results:
            return []

        best_score = max(
            item["dense_score"] for item in dense_results
        )

        if best_score < self.min_similarity:
            return []

        return dense_results[:self.top_k]

    # ------------------------------------------------------------------
    # Hybrid retrieval
    # ------------------------------------------------------------------

    def _keyword_index(self, user_id):
        """Return an up-to-date BM25 index for the user, or None if empty."""

        current_count = visible_chunk_count(self.qdrant, user_id)

        with self._lock:
            cached = self._indexes.get(user_id)

            if cached is not None and cached.chunk_count == current_count:
                self._indexes.move_to_end(user_id)
                return cached

            chunks = load_chunks(self.qdrant, user_id=user_id)

            if not chunks:
                self._indexes.pop(user_id, None)
                return None

            index = KeywordIndex(
                chunks=chunks,
                bm25=BM25Okapi([tokenize(chunk["text"]) for chunk in chunks]),
                chunk_count=current_count,
            )

            self._indexes[user_id] = index
            self._indexes.move_to_end(user_id)

            while len(self._indexes) > self._max_cached_indexes:
                self._indexes.popitem(last=False)

            logger.info(
                "Built keyword index for user %s with %d chunks.",
                user_id,
                len(chunks),
            )

            return index

    def _hybrid_retrieve(self, question, user_id):
        """Hybrid retrieval followed by Cross-Encoder reranking."""

        index = self._keyword_index(user_id)

        if index is None:
            return []

        dense_results = dense_search(
            question,
            self.embedding_model,
            self.qdrant,
            user_id=user_id,
        )

        keyword_results = bm25_search(
            question,
            index.chunks,
            index.bm25,
        )

        exact_results = exact_match_search(
            question,
            index.chunks,
            index.bm25,
        )

        hybrid_results = reciprocal_rank_fusion(
            dense_results,
            keyword_results,
            question,
            exact_candidates=exact_results,
        )

        # Keep the top 30 candidates for reranking.
        candidates = hybrid_results[:30]

        # Rerank candidates using Cross-Encoder.
        return self.reranker.rerank(
            question=question,
            candidates=candidates,
            top_k=self.top_k,
        )
