"""
Document Parsers — read content from different file types.

Supports:
  - PDF files (using pdfplumber)
  - DOCX files (using python-docx)
  - Plain text / Markdown files

Each parser returns a list of "pages" where each page is a dict:
  { "text": "...", "page_number": 1, "metadata": {...} }
"""

import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def parse_pdf(file_path: str) -> list[dict]:
    """
    Extract text from a PDF file, page by page.
    Uses pdfplumber which is very good at extracting clean text from PDFs.
    """
    import pdfplumber

    pages = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                if text.strip():  # Skip empty pages
                    pages.append({
                        "text": text.strip(),
                        "page_number": i + 1,
                        "metadata": {
                            "total_pages": len(pdf.pages),
                        }
                    })
        logger.info(f"Parsed PDF '{file_path}': {len(pages)} pages with content")
    except Exception as e:
        logger.error(f"Error parsing PDF '{file_path}': {e}")
        raise ValueError(f"Could not parse PDF file: {e}")

    return pages


def parse_docx(file_path: str) -> list[dict]:
    """
    Extract text from a Word document (.docx).
    Treats the whole document as one "page" since DOCX doesn't have page breaks.
    """
    from docx import Document

    try:
        doc = Document(file_path)
        paragraphs = []
        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text.strip())

        full_text = "\n\n".join(paragraphs)
        if not full_text.strip():
            return []

        pages = [{
            "text": full_text,
            "page_number": 1,
            "metadata": {
                "total_paragraphs": len(paragraphs),
            }
        }]
        logger.info(f"Parsed DOCX '{file_path}': {len(paragraphs)} paragraphs")
        return pages

    except Exception as e:
        logger.error(f"Error parsing DOCX '{file_path}': {e}")
        raise ValueError(f"Could not parse DOCX file: {e}")


def parse_text(file_path: str) -> list[dict]:
    """
    Read a plain text or markdown file.
    """
    try:
        path = Path(file_path)
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            return []

        pages = [{
            "text": text.strip(),
            "page_number": 1,
            "metadata": {}
        }]
        logger.info(f"Parsed text file '{file_path}': {len(text)} characters")
        return pages

    except UnicodeDecodeError:
        # Try with latin-1 encoding as fallback
        text = Path(file_path).read_text(encoding="latin-1")
        return [{"text": text.strip(), "page_number": 1, "metadata": {}}] if text.strip() else []
    except Exception as e:
        logger.error(f"Error parsing text file '{file_path}': {e}")
        raise ValueError(f"Could not parse text file: {e}")


def parse_document(file_path: str) -> list[dict]:
    """
    Auto-detect file type and parse it.
    Returns a list of page dicts with 'text', 'page_number', and 'metadata'.
    """
    path = Path(file_path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return parse_pdf(file_path)
    elif extension == ".docx":
        return parse_docx(file_path)
    elif extension in (".txt", ".md", ".text", ".rst"):
        return parse_text(file_path)
    else:
        raise ValueError(f"Unsupported file type: {extension}")
