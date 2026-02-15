"""
Reranker — re-scores search results for better accuracy.

How it works:
  The initial vector search is fast but approximate. The reranker is slower
  but much more accurate. It reads both the query AND each chunk together,
  and decides how well they actually match.

  Think of it like this:
    - Vector search = quickly scanning book titles to find relevant books
    - Reranking = actually reading the summaries to pick the best ones

We use a "cross-encoder" model that takes (query, text) pairs and gives
a relevance score. This runs locally on your machine.
"""

import logging
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


class Reranker:
    """
    Reranks search results using a cross-encoder model.
    """

    def __init__(self, model_name: str = None):
        """
        Args:
            model_name: Name of the cross-encoder model.
                        Defaults to settings.RERANKER_MODEL.
        """
        if model_name is None:
            model_name = settings.RERANKER_MODEL
        self.model_name = model_name
        self._model = None  # Lazy loading

    def _load_model(self):
        """Load the cross-encoder model (only happens once)."""
        if self._model is None:
            from sentence_transformers import CrossEncoder
            logger.info(f"Loading reranker model: {self.model_name}")
            self._model = CrossEncoder(self.model_name)
            logger.info("Reranker model loaded.")
        return self._model

    def rerank(
        self,
        query: str,
        results: list[dict],
        top_k: int = None,
    ) -> list[dict]:
        """
        Rerank search results based on how well they match the query.

        Args:
            query: The user's search query.
            results: List of result dicts (each must have a "text" key).
            top_k: How many top results to return after reranking.

        Returns:
            The top_k results sorted by reranker score (best first).
        """
        if top_k is None:
            top_k = settings.TOP_K_RERANK

        if not results:
            return []

        if len(results) <= 1:
            return results  # Nothing to rerank

        model = self._load_model()

        # Create (query, document) pairs for the cross-encoder
        pairs = [(query, result["text"]) for result in results]

        # Get reranker scores
        scores = model.predict(pairs)

        # Attach scores to results
        for i, result in enumerate(results):
            result["rerank_score"] = float(scores[i])

        # Sort by reranker score (highest = most relevant)
        results.sort(key=lambda x: x["rerank_score"], reverse=True)

        # Return only the top-k
        top_results = results[:top_k]

        logger.debug(
            f"Reranked {len(results)} results -> top {len(top_results)}. "
            f"Best score: {top_results[0]['rerank_score']:.4f}"
        )

        return top_results
