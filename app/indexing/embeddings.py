"""
Embedding Engine — turns text into numbers (vectors) that capture meaning.

How it works:
  - We use a "sentence transformer" model that runs locally on your machine.
  - It reads a piece of text and converts it into a list of numbers (a vector).
  - Similar texts will have similar vectors (close together in space).
  - This is what allows us to find relevant chunks when someone asks a question.

The default model is "all-MiniLM-L6-v2" which is:
  - Small and fast (runs on CPU)
  - Produces 384-dimensional vectors
  - Good quality for English text
"""

import logging
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


class EmbeddingEngine:
    """
    Generates embedding vectors from text using a sentence-transformer model.
    The model is loaded once and reused for all requests.
    """

    def __init__(self, model_name: str = None):
        """
        Load the embedding model.

        Args:
            model_name: Name of the sentence-transformer model.
                        Defaults to settings.EMBEDDING_MODEL.
        """
        if model_name is None:
            model_name = settings.EMBEDDING_MODEL

        self.model_name = model_name
        self._model = None  # Lazy loading — only load when first needed

    def _load_model(self):
        """Load the model into memory (only happens once)."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Embedding model loaded. Dimension: {self._model.get_sentence_embedding_dimension()}")
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        Convert a list of texts into embedding vectors.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (each is a list of floats).
        """
        if not texts:
            return []

        model = self._load_model()
        logger.debug(f"Embedding {len(texts)} texts...")

        # The model returns numpy arrays, we convert to plain lists
        embeddings = model.encode(
            texts,
            show_progress_bar=False,
            batch_size=64,
            normalize_embeddings=True,  # Normalize so we can use cosine similarity
        )

        return embeddings.tolist()

    def embed_query(self, query: str) -> list[float]:
        """
        Convert a single query text into an embedding vector.

        Args:
            query: The search query.

        Returns:
            A single embedding vector.
        """
        model = self._load_model()
        embedding = model.encode(
            [query],
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return embedding[0].tolist()

    @property
    def dimension(self) -> int:
        """Return the dimension of the embedding vectors."""
        model = self._load_model()
        return model.get_sentence_embedding_dimension()
