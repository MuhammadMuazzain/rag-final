"""
Ingestion Pipeline — the main orchestrator that ties everything together.

When a document is uploaded, this pipeline:
  1. Parses the document (extracts text from PDF/DOCX/TXT)
  2. Chunks the text into meaningful pieces
  3. Extracts metadata from the document
  4. Generates embeddings for each chunk
  5. Stores everything in the vector database
"""

import logging
import os
import shutil
from pathlib import Path
from datetime import datetime

from app.config import settings
from app.ingestion.parsers import parse_document
from app.ingestion.chunking import chunk_pages
from app.ingestion.metadata import extract_document_metadata, enrich_chunk_metadata
from app.models.schemas import IngestionResponse

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    Handles the full process of turning a document into searchable knowledge.
    """

    def __init__(self, vector_store, embedding_engine):
        """
        Args:
            vector_store: The vector database handler (ChromaDB wrapper).
            embedding_engine: The embedding model handler.
        """
        self.vector_store = vector_store
        self.embedding_engine = embedding_engine

    async def ingest_file(self, file_path: str, original_filename: str = None) -> IngestionResponse:
        """
        Process a single file through the full pipeline.

        Args:
            file_path: Path to the file on disk.
            original_filename: The original name of the uploaded file.

        Returns:
            IngestionResponse with details about what was processed.
        """
        if original_filename is None:
            original_filename = Path(file_path).name

        doc_type = Path(original_filename).suffix.lower().lstrip(".")
        logger.info(f"Starting ingestion of '{original_filename}' (type: {doc_type})")

        # Step 1: Parse the document — extract text from each page
        logger.info("Step 1: Parsing document...")
        pages = parse_document(file_path)

        if not pages:
            raise ValueError(f"No text content found in '{original_filename}'")

        # Step 2: Chunk the pages — split into meaningful pieces
        logger.info("Step 2: Chunking text...")
        chunks = chunk_pages(pages, source_file=original_filename, doc_type=doc_type)

        if not chunks:
            raise ValueError(f"No chunks created from '{original_filename}'")

        # Step 3: Extract metadata from the document
        logger.info("Step 3: Extracting metadata...")
        doc_metadata = extract_document_metadata(file_path)

        # Enrich each chunk with document-level metadata
        chunks = [enrich_chunk_metadata(chunk, doc_metadata) for chunk in chunks]

        # Step 4: Generate embeddings for each chunk
        logger.info("Step 4: Generating embeddings...")
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedding_engine.embed_texts(texts)

        # Step 5: Store in vector database
        logger.info("Step 5: Storing in vector database...")
        self.vector_store.add_documents(
            texts=texts,
            embeddings=embeddings,
            metadatas=[chunk["metadata"] for chunk in chunks],
            source_file=original_filename,
        )

        logger.info(f"Successfully ingested '{original_filename}': {len(chunks)} chunks")

        return IngestionResponse(
            filename=original_filename,
            num_chunks=len(chunks),
            doc_type=doc_type,
            message=f"Successfully processed '{original_filename}' into {len(chunks)} searchable chunks.",
            ingested_at=datetime.utcnow(),
        )

    async def ingest_text(self, text: str, source_name: str = "direct_input") -> IngestionResponse:
        """
        Ingest raw text directly (not from a file).
        Useful for pasting content or processing extracted text from images.
        """
        from app.ingestion.chunking import semantic_chunk

        logger.info(f"Ingesting raw text ({len(text)} chars) as '{source_name}'")

        # Chunk the text
        text_chunks = semantic_chunk(text)

        if not text_chunks:
            raise ValueError("No content to ingest")

        # Create chunk documents with metadata
        chunks = []
        for i, chunk_text in enumerate(text_chunks):
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "source_file": source_name,
                    "doc_type": "text",
                    "chunk_index": i,
                    "char_count": len(chunk_text),
                    "ingested_at": datetime.utcnow().isoformat(),
                }
            })

        # Generate embeddings
        texts = [c["text"] for c in chunks]
        embeddings = self.embedding_engine.embed_texts(texts)

        # Store in vector database
        self.vector_store.add_documents(
            texts=texts,
            embeddings=embeddings,
            metadatas=[c["metadata"] for c in chunks],
            source_file=source_name,
        )

        return IngestionResponse(
            filename=source_name,
            num_chunks=len(chunks),
            doc_type="text",
            message=f"Successfully ingested text into {len(chunks)} searchable chunks.",
            ingested_at=datetime.utcnow(),
        )
