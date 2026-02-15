"""
Semantic Chunking — split documents into meaningful pieces.

Instead of blindly cutting text every N characters, we:
  1. Split by natural boundaries (paragraphs, sections, sentences)
  2. Merge small pieces together so each chunk is meaningful
  3. Keep some overlap between chunks so we don't lose context at boundaries
  4. Attach metadata to each chunk (page number, position, etc.)
"""

import logging
import re
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


def _split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using regex."""
    # Split on period/question mark/exclamation followed by space or newline
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


def _split_into_paragraphs(text: str) -> list[str]:
    """Split text into paragraphs (separated by blank lines)."""
    paragraphs = re.split(r'\n\s*\n', text)
    return [p.strip() for p in paragraphs if p.strip()]


def _estimate_tokens(text: str) -> int:
    """Rough estimate: 1 token ≈ 4 characters (works for English text)."""
    return len(text) // 4


def semantic_chunk(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> list[str]:
    """
    Split text into semantically meaningful chunks.

    Strategy:
      1. First split by paragraphs (natural boundaries)
      2. If a paragraph is too big, split it by sentences
      3. Merge small consecutive pieces until they reach chunk_size
      4. Add overlap between chunks

    Args:
        text: The full text to chunk.
        chunk_size: Max tokens per chunk (default from settings).
        chunk_overlap: Token overlap between chunks (default from settings).

    Returns:
        List of text chunks.
    """
    if chunk_size is None:
        chunk_size = settings.CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = settings.CHUNK_OVERLAP

    if not text.strip():
        return []

    # Step 1: Split into paragraphs
    paragraphs = _split_into_paragraphs(text)

    # Step 2: Break large paragraphs into sentences
    pieces = []
    for para in paragraphs:
        if _estimate_tokens(para) > chunk_size:
            # This paragraph is too big, split by sentences
            sentences = _split_into_sentences(para)
            pieces.extend(sentences)
        else:
            pieces.append(para)

    # Step 3: Merge small pieces into chunks
    chunks = []
    current_chunk_parts = []
    current_size = 0

    for piece in pieces:
        piece_size = _estimate_tokens(piece)

        # If adding this piece would exceed the limit, save current chunk and start new one
        if current_size + piece_size > chunk_size and current_chunk_parts:
            chunk_text = "\n\n".join(current_chunk_parts)
            chunks.append(chunk_text)

            # Keep some overlap: take the last part(s) that fit within overlap size
            overlap_parts = []
            overlap_size = 0
            for part in reversed(current_chunk_parts):
                part_size = _estimate_tokens(part)
                if overlap_size + part_size <= chunk_overlap:
                    overlap_parts.insert(0, part)
                    overlap_size += part_size
                else:
                    break

            current_chunk_parts = overlap_parts
            current_size = overlap_size

        current_chunk_parts.append(piece)
        current_size += piece_size

    # Don't forget the last chunk
    if current_chunk_parts:
        chunk_text = "\n\n".join(current_chunk_parts)
        chunks.append(chunk_text)

    logger.info(f"Created {len(chunks)} chunks from {len(text)} chars of text")
    return chunks


def chunk_pages(
    pages: list[dict],
    source_file: str,
    doc_type: str,
) -> list[dict]:
    """
    Take parsed pages and turn them into chunks with full metadata.

    Args:
        pages: List of page dicts from the parser (each has 'text', 'page_number', 'metadata').
        source_file: Name of the source file.
        doc_type: Type of document (pdf, docx, txt).

    Returns:
        List of chunk dicts ready for indexing:
        {
            "text": "chunk content...",
            "metadata": {
                "source_file": "manual.pdf",
                "doc_type": "pdf",
                "page_number": 3,
                "chunk_index": 7,
                ...
            }
        }
    """
    all_chunks = []
    chunk_index = 0

    for page in pages:
        text = page["text"]
        page_number = page.get("page_number", 1)
        page_metadata = page.get("metadata", {})

        # Chunk this page's text
        text_chunks = semantic_chunk(text)

        for chunk_text in text_chunks:
            chunk_doc = {
                "text": chunk_text,
                "metadata": {
                    "source_file": source_file,
                    "doc_type": doc_type,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "char_count": len(chunk_text),
                    "token_estimate": _estimate_tokens(chunk_text),
                    **page_metadata,
                }
            }
            all_chunks.append(chunk_doc)
            chunk_index += 1

    logger.info(f"Chunked '{source_file}' into {len(all_chunks)} total chunks")
    return all_chunks
