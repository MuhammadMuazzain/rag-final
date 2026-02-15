"""
Multi-Stage Retriever — finds the best matching chunks for a query.

The retrieval happens in 3 stages:

  Stage 1: VECTOR SEARCH (fast, broad)
    - Convert the query to an embedding vector
    - Find the top-K most similar chunks using ChromaDB
    - This is fast but approximate

  Stage 2: METADATA FILTERING (narrow)
    - Apply any metadata filters the user specified
    - For example, only keep results from PDF files
    - Also apply date range filters if specified

  Stage 3: RERANKING (precise)
    - Use a cross-encoder model to re-score each result
    - The cross-encoder reads both the query and chunk text together
    - This gives much more accurate relevance scores
    - Keep only the top results after reranking
"""

import logging
import time
from typing import Optional

from app.config import settings
from app.indexing.embeddings import EmbeddingEngine
from app.indexing.vector_store import VectorStore
from app.retrieval.reranker import Reranker
from app.retrieval.filters import build_metadata_filters, post_filter_results

logger = logging.getLogger(__name__)


class MultiStageRetriever:
    """
    Orchestrates the full multi-stage retrieval process.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        embedding_engine: EmbeddingEngine,
        reranker: Reranker,
    ):
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine
        self.reranker = reranker

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        filters: Optional[dict] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        skip_rerank: bool = False,
    ) -> list[dict]:
        """
        Run the full multi-stage retrieval for a query.

        Args:
            query: The user's question.
            top_k: How many final results to return.
            filters: Metadata filters (e.g., {"doc_type": "pdf"}).
            date_from: Only include results after this date.
            date_to: Only include results before this date.
            skip_rerank: If True, skip the reranking stage (faster but less accurate).

        Returns:
            List of result dicts sorted by relevance, each with:
              - text: The chunk text
              - metadata: The chunk's metadata
              - score: The final relevance score
        """
        if top_k is None:
            top_k = settings.TOP_K_RERANK

        start_time = time.time()

        # ── Stage 1: Vector Search ────────────────────────────
        logger.info(f"Stage 1: Vector search for: '{query[:80]}...'")
        query_embedding = self.embedding_engine.embed_query(query)

        # Build metadata filters for ChromaDB
        chroma_filters = build_metadata_filters(
            doc_type=filters.get("doc_type") if filters else None,
            source_file=filters.get("source_file") if filters else None,
            custom_filters={k: v for k, v in (filters or {}).items()
                           if k not in ("doc_type", "source_file")},
        )

        # Fetch more results than needed (we'll narrow down later)
        initial_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=settings.TOP_K_RETRIEVAL,
            filters=chroma_filters,
        )

        logger.info(f"Stage 1 found {len(initial_results)} results")

        if not initial_results:
            return []

        # ── Stage 2: Post-Filtering ──────────────────────────
        logger.info("Stage 2: Applying filters...")
        filtered_results = post_filter_results(
            results=initial_results,
            date_from=date_from,
            date_to=date_to,
        )
        logger.info(f"Stage 2: {len(filtered_results)} results after filtering")

        if not filtered_results:
            return []

        # ── Stage 3: Reranking ───────────────────────────────
        if skip_rerank or len(filtered_results) <= 1:
            final_results = filtered_results[:top_k]
            logger.info(f"Skipping reranking, returning top {len(final_results)}")
        else:
            logger.info(f"Stage 3: Reranking {len(filtered_results)} results...")
            final_results = self.reranker.rerank(
                query=query,
                results=filtered_results,
                top_k=top_k,
            )
            logger.info(f"Stage 3: Kept top {len(final_results)} after reranking")

        elapsed = (time.time() - start_time) * 1000
        logger.info(f"Full retrieval took {elapsed:.1f}ms")

        return final_results
