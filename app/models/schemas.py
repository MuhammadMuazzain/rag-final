"""
Pydantic models (schemas) that define the shape of requests and responses.
Think of these as "contracts" — they say exactly what data goes in and comes out.
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────
# REQUEST MODELS (what the user sends TO us)
# ─────────────────────────────────────────────────────────

class TextQueryRequest(BaseModel):
    """User sends a plain text question."""
    query: str = Field(..., min_length=1, description="The question to ask")
    top_k: int = Field(5, ge=1, le=50, description="Number of results to return")
    filters: Optional[dict] = Field(None, description="Optional metadata filters")
    stream: bool = Field(False, description="Whether to stream the response")


class DocumentFilterRequest(BaseModel):
    """Filters for narrowing down search results."""
    doc_type: Optional[str] = Field(None, description="Filter by document type (pdf, docx, txt)")
    source_file: Optional[str] = Field(None, description="Filter by source filename")
    date_from: Optional[str] = Field(None, description="Filter docs uploaded after this date")
    date_to: Optional[str] = Field(None, description="Filter docs uploaded before this date")


# ─────────────────────────────────────────────────────────
# RESPONSE MODELS (what we send BACK to the user)
# ─────────────────────────────────────────────────────────

class ChunkResult(BaseModel):
    """A single chunk of text that was retrieved from the knowledge base."""
    text: str = Field(..., description="The actual text content of the chunk")
    source_file: str = Field(..., description="Which file this chunk came from")
    page_number: Optional[int] = Field(None, description="Page number (for PDFs)")
    chunk_index: int = Field(..., description="Position of this chunk in the document")
    relevance_score: float = Field(..., description="How relevant this chunk is (0 to 1)")
    metadata: dict = Field(default_factory=dict, description="Extra info about this chunk")


class QueryResponse(BaseModel):
    """The full response to a user query."""
    answer: str = Field(..., description="The generated answer to the question")
    sources: list[ChunkResult] = Field(default_factory=list, description="Chunks used to build the answer")
    query: str = Field(..., description="The original question")
    processing_time_ms: float = Field(..., description="How long it took to process (milliseconds)")


class IngestionResponse(BaseModel):
    """Response after uploading and processing a document."""
    filename: str = Field(..., description="Name of the uploaded file")
    num_chunks: int = Field(..., description="How many chunks were created")
    doc_type: str = Field(..., description="Type of document (pdf, docx, txt)")
    message: str = Field(..., description="Status message")
    ingested_at: datetime = Field(default_factory=datetime.utcnow)


class DocumentInfo(BaseModel):
    """Information about a document stored in the system."""
    filename: str
    doc_type: str
    num_chunks: int
    ingested_at: Optional[str] = None
    file_size_bytes: Optional[int] = None


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "1.0.0"
    total_documents: int = 0
    total_chunks: int = 0


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: Optional[str] = None
