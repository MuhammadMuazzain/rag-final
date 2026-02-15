"""
Metadata Extraction — pull useful info from documents.

Metadata helps us filter and find the right chunks later.
For example, we can filter by document type, date, or section headings.
"""

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def extract_file_metadata(file_path: str) -> dict:
    """
    Extract metadata from the file itself (name, size, type, dates).
    """
    path = Path(file_path)

    metadata = {
        "source_file": path.name,
        "doc_type": path.suffix.lower().lstrip("."),
        "file_size_bytes": path.stat().st_size if path.exists() else 0,
        "ingested_at": datetime.utcnow().isoformat(),
    }

    return metadata


def extract_pdf_metadata(file_path: str) -> dict:
    """
    Extract metadata from a PDF file (title, author, creation date, etc.).
    """
    try:
        import pdfplumber

        with pdfplumber.open(file_path) as pdf:
            info = pdf.metadata or {}
            return {
                "pdf_title": info.get("Title", ""),
                "pdf_author": info.get("Author", ""),
                "pdf_creator": info.get("Creator", ""),
                "pdf_producer": info.get("Producer", ""),
                "pdf_creation_date": info.get("CreationDate", ""),
                "total_pages": len(pdf.pages),
            }
    except Exception as e:
        logger.warning(f"Could not extract PDF metadata: {e}")
        return {}


def extract_document_metadata(file_path: str) -> dict:
    """
    Extract all available metadata for any supported document type.
    Combines file-level metadata with document-specific metadata.
    """
    metadata = extract_file_metadata(file_path)

    extension = Path(file_path).suffix.lower()
    if extension == ".pdf":
        pdf_meta = extract_pdf_metadata(file_path)
        metadata.update(pdf_meta)

    return metadata


def enrich_chunk_metadata(chunk: dict, doc_metadata: dict) -> dict:
    """
    Add document-level metadata to each chunk.
    This way every chunk knows which document it came from and when it was added.
    """
    enriched = chunk.copy()
    enriched_meta = {**doc_metadata, **chunk.get("metadata", {})}
    enriched["metadata"] = enriched_meta
    return enriched
