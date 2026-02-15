"""
Vector Store — stores and searches document chunks using ChromaDB.

ChromaDB is a vector database that:
  - Stores text chunks along with their embedding vectors
  - Lets you search for similar chunks by comparing vectors
  - Persists data to disk so nothing is lost when the server restarts
  - Supports metadata filtering (e.g., find chunks only from a specific PDF)
"""

import logging
import uuid
from typing import Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import settings

logger = logging.getLogger(__name__)


class VectorStore:
    """
    Wrapper around ChromaDB for storing and retrieving document chunks.
    """

    def __init__(self):
        """Set up the ChromaDB client and collection."""
        logger.info(f"Initializing ChromaDB at: {settings.CHROMA_PERSIST_DIR}")

        self._client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
        )

        # Get or create the collection (like a table in a regular database)
        self._collection = self._client.get_or_create_collection(
            name=settings.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},  # Use cosine similarity
        )

        logger.info(
            f"ChromaDB ready. Collection '{settings.COLLECTION_NAME}' "
            f"has {self._collection.count()} chunks."
        )

    def add_documents(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        source_file: str,
    ) -> None:
        """
        Add document chunks to the vector store.

        Args:
            texts: The text content of each chunk.
            embeddings: The embedding vector for each chunk.
            metadatas: Metadata dict for each chunk.
            source_file: Name of the source file (used to generate unique IDs).
        """
        # Generate unique IDs for each chunk
        ids = [f"{source_file}_{i}_{uuid.uuid4().hex[:8]}" for i in range(len(texts))]

        # Clean metadata — ChromaDB only accepts str, int, float, bool values
        clean_metadatas = []
        for meta in metadatas:
            clean = {}
            for key, value in meta.items():
                if isinstance(value, (str, int, float, bool)):
                    clean[key] = value
                elif isinstance(value, list):
                    clean[key] = str(value)  # Convert lists to strings
                elif value is not None:
                    clean[key] = str(value)
            clean_metadatas.append(clean)

        # Add to ChromaDB in batches (ChromaDB has a batch size limit)
        batch_size = 500
        for start in range(0, len(texts), batch_size):
            end = min(start + batch_size, len(texts))
            self._collection.add(
                ids=ids[start:end],
                documents=texts[start:end],
                embeddings=embeddings[start:end],
                metadatas=clean_metadatas[start:end],
            )

        logger.info(f"Added {len(texts)} chunks to vector store for '{source_file}'")

    def search(
        self,
        query_embedding: list[float],
        top_k: int = None,
        filters: Optional[dict] = None,
    ) -> list[dict]:
        """
        Search for the most similar chunks to a query.

        Args:
            query_embedding: The embedding vector of the search query.
            top_k: How many results to return.
            filters: Optional metadata filters (e.g., {"doc_type": "pdf"}).

        Returns:
            List of result dicts, each with:
              - text: The chunk text
              - metadata: The chunk's metadata
              - score: Similarity score (higher = more relevant)
        """
        if top_k is None:
            top_k = settings.TOP_K_RETRIEVAL

        # Build ChromaDB where filter from our filter dict
        where_filter = None
        if filters:
            where_filter = self._build_where_filter(filters)

        try:
            results = self._collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, self._collection.count()) if self._collection.count() > 0 else top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error(f"Search error: {e}")
            return []

        # Convert ChromaDB results to a cleaner format
        output = []
        if results and results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                # ChromaDB returns distances (lower = better), convert to similarity scores
                distance = results["distances"][0][i] if results["distances"] else 0
                score = max(0, 1 - distance)  # Convert distance to similarity

                output.append({
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": score,
                })

        return output

    def _build_where_filter(self, filters: dict) -> Optional[dict]:
        """
        Convert a simple filter dict into ChromaDB's where-filter format.
        """
        conditions = []
        for key, value in filters.items():
            if value is not None and value != "":
                conditions.append({key: {"$eq": value}})

        if not conditions:
            return None
        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def delete_by_source(self, source_file: str) -> int:
        """
        Delete all chunks from a specific source file.
        Returns the number of chunks deleted.
        """
        try:
            # Get IDs of chunks from this source
            results = self._collection.get(
                where={"source_file": {"$eq": source_file}},
                include=[],
            )
            if results and results["ids"]:
                self._collection.delete(ids=results["ids"])
                count = len(results["ids"])
                logger.info(f"Deleted {count} chunks for '{source_file}'")
                return count
            return 0
        except Exception as e:
            logger.error(f"Error deleting chunks for '{source_file}': {e}")
            return 0

    def get_all_sources(self) -> list[dict]:
        """
        Get a list of all unique source files in the database.
        """
        try:
            results = self._collection.get(
                include=["metadatas"],
            )
            if not results or not results["metadatas"]:
                return []

            # Group by source file
            sources = {}
            for meta in results["metadatas"]:
                source = meta.get("source_file", "unknown")
                if source not in sources:
                    sources[source] = {
                        "filename": source,
                        "doc_type": meta.get("doc_type", "unknown"),
                        "num_chunks": 0,
                        "ingested_at": meta.get("ingested_at", ""),
                    }
                sources[source]["num_chunks"] += 1

            return list(sources.values())
        except Exception as e:
            logger.error(f"Error listing sources: {e}")
            return []

    @property
    def total_chunks(self) -> int:
        """Return total number of chunks in the store."""
        return self._collection.count()
