"""
Filters — narrow down search results based on metadata.

Filters let users say things like:
  - "Only search in PDF files"
  - "Only look at documents uploaded after January 2024"
  - "Only search in 'user_manual.pdf'"
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


def build_metadata_filters(
    doc_type: Optional[str] = None,
    source_file: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    custom_filters: Optional[dict] = None,
) -> Optional[dict]:
    """
    Build a metadata filter dict from individual filter parameters.

    Args:
        doc_type: Filter by document type ("pdf", "docx", "txt").
        source_file: Filter by source filename.
        date_from: Only include docs ingested after this date (ISO format).
        date_to: Only include docs ingested before this date (ISO format).
        custom_filters: Any additional key-value filters.

    Returns:
        A filter dict that can be passed to the vector store, or None if no filters.
    """
    filters = {}

    if doc_type:
        filters["doc_type"] = doc_type

    if source_file:
        filters["source_file"] = source_file

    # Custom filters override the above if they have the same keys
    if custom_filters:
        for key, value in custom_filters.items():
            if value is not None and value != "":
                filters[key] = value

    return filters if filters else None


def post_filter_results(
    results: list[dict],
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> list[dict]:
    """
    Apply date-based filtering after retrieval.
    (ChromaDB doesn't support date range queries natively, so we filter in Python.)

    Args:
        results: List of result dicts with metadata.
        date_from: Only keep results ingested after this date.
        date_to: Only keep results ingested before this date.

    Returns:
        Filtered list of results.
    """
    if not date_from and not date_to:
        return results

    filtered = []
    for result in results:
        ingested_at = result.get("metadata", {}).get("ingested_at", "")

        if not ingested_at:
            filtered.append(result)  # Keep if no date info
            continue

        # Simple string comparison works for ISO dates
        if date_from and ingested_at < date_from:
            continue
        if date_to and ingested_at > date_to:
            continue

        filtered.append(result)

    logger.debug(f"Date filter: {len(results)} -> {len(filtered)} results")
    return filtered
