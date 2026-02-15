"""
API Routes — all the endpoints users can call.

Endpoints:
  POST /api/v1/query              - Search with a text question
  POST /api/v1/query/stream       - Search with streaming response
  POST /api/v1/query/image        - Search using an image
  POST /api/v1/query/document     - Search using an uploaded document
  POST /api/v1/query/speech       - Search using an audio recording
  POST /api/v1/ingest             - Upload and process a document
  GET  /api/v1/documents          - List all ingested documents
  DELETE /api/v1/documents/{name} - Delete a document
  GET  /health                    - Health check
"""

import base64
import json
import logging
import os
import time

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, Query
from fastapi.responses import StreamingResponse

from app.config import settings
from app.models.schemas import (
    TextQueryRequest,
    QueryResponse,
    ChunkResult,
    IngestionResponse,
    DocumentInfo,
    HealthResponse,
)
from app.utils.helpers import (
    save_upload_file,
    validate_file_extension,
    validate_file_size,
    bytes_to_base64,
    Timer,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# ─── These will be set by main.py at startup ─────────────────────
_pipeline = None
_retriever = None
_generator = None
_vector_store = None
_transcriber = None


def set_dependencies(pipeline, retriever, generator, vector_store, transcriber):
    """Called by main.py to inject the shared components."""
    global _pipeline, _retriever, _generator, _vector_store, _transcriber
    _pipeline = pipeline
    _retriever = retriever
    _generator = generator
    _vector_store = vector_store
    _transcriber = transcriber


# ═════════════════════════════════════════════════════════════════
# HEALTH CHECK
# ═════════════════════════════════════════════════════════════════

@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Check if the system is running and healthy."""
    sources = _vector_store.get_all_sources() if _vector_store else []
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        total_documents=len(sources),
        total_chunks=_vector_store.total_chunks if _vector_store else 0,
    )


# ═════════════════════════════════════════════════════════════════
# TEXT QUERY — Ask a question using text
# ═════════════════════════════════════════════════════════════════

@router.post("/api/v1/query", response_model=QueryResponse, tags=["Search"])
async def query_text(request: TextQueryRequest):
    """
    Ask a question and get an answer based on your documents.

    The system will:
    1. Search through all your documents for relevant information
    2. Re-rank the results for accuracy
    3. Generate a grounded answer using AI

    Example:
        {"query": "What is the maximum pressure rating?", "top_k": 5}
    """
    timer = Timer().start()

    try:
        # Step 1 & 2: Retrieve and rerank relevant chunks
        results = _retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            filters=request.filters,
        )

        if not results:
            timer.stop()
            return QueryResponse(
                answer="I couldn't find any relevant information in the documents to answer your question. "
                       "Please make sure documents have been uploaded and try rephrasing your question.",
                sources=[],
                query=request.query,
                processing_time_ms=timer.elapsed_ms,
            )

        # Step 3: Generate grounded answer
        answer = await _generator.generate_answer(
            query=request.query,
            context_chunks=results,
        )

        timer.stop()

        # Build source references
        sources = [
            ChunkResult(
                text=r["text"][:500],  # Truncate long chunks in response
                source_file=r.get("metadata", {}).get("source_file", "Unknown"),
                page_number=r.get("metadata", {}).get("page_number"),
                chunk_index=r.get("metadata", {}).get("chunk_index", 0),
                relevance_score=r.get("rerank_score", r.get("score", 0)),
                metadata=r.get("metadata", {}),
            )
            for r in results
        ]

        return QueryResponse(
            answer=answer,
            sources=sources,
            query=request.query,
            processing_time_ms=timer.elapsed_ms,
        )

    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════
# STREAMING QUERY — Same as above but streams the answer in real-time
# ═════════════════════════════════════════════════════════════════

@router.post("/api/v1/query/stream", tags=["Search"])
async def query_text_stream(request: TextQueryRequest):
    """
    Ask a question and get a streaming response (words appear one by one).
    Uses Server-Sent Events (SSE) for real-time streaming.

    The response is a stream of JSON objects:
      - {"type": "source", "data": {...}}  — source chunks
      - {"type": "token", "data": "word"}  — answer tokens
      - {"type": "done", "data": {...}}    — completion signal
    """
    try:
        # Step 1 & 2: Retrieve relevant chunks
        results = _retriever.retrieve(
            query=request.query,
            top_k=request.top_k,
            filters=request.filters,
        )

        async def event_stream():
            # First, send the source chunks
            for r in results:
                source_data = {
                    "type": "source",
                    "data": {
                        "text": r["text"][:500],
                        "source_file": r.get("metadata", {}).get("source_file", "Unknown"),
                        "page_number": r.get("metadata", {}).get("page_number"),
                        "relevance_score": r.get("rerank_score", r.get("score", 0)),
                    }
                }
                yield f"data: {json.dumps(source_data)}\n\n"

            # Then stream the answer token by token
            if results:
                async for token in _generator.generate_answer_stream(
                    query=request.query,
                    context_chunks=results,
                ):
                    token_data = {"type": "token", "data": token}
                    yield f"data: {json.dumps(token_data)}\n\n"

            # Signal completion
            yield f"data: {json.dumps({'type': 'done', 'data': {'query': request.query}})}\n\n"

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    except Exception as e:
        logger.error(f"Streaming query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════
# IMAGE QUERY — Search using an uploaded image
# ═════════════════════════════════════════════════════════════════

@router.post("/api/v1/query/image", response_model=QueryResponse, tags=["Search"])
async def query_image(
    image: UploadFile = File(..., description="Image file to search with"),
    top_k: int = Query(5, ge=1, le=50, description="Number of results"),
):
    """
    Search using an image. The system will:
    1. Analyze the image to understand what it shows
    2. Convert the image content into a text query
    3. Search the documents and generate an answer

    Supports: PNG, JPG, JPEG, GIF, BMP, WEBP
    """
    timer = Timer().start()

    # Validate the image file
    if not validate_file_extension(image.filename, settings.ALLOWED_IMAGE_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format. Allowed: {settings.ALLOWED_IMAGE_EXTENSIONS}",
        )

    try:
        # Read the image and convert to base64
        image_bytes = await image.read()
        image_base64 = bytes_to_base64(image_bytes)

        # Use AI vision to describe the image
        description = await _generator.describe_image(image_base64)
        logger.info(f"Image described as: {description[:100]}...")

        # Use the description as a search query
        results = _retriever.retrieve(query=description, top_k=top_k)

        if not results:
            timer.stop()
            return QueryResponse(
                answer=f"Image analysis: {description}\n\n"
                       "However, I couldn't find relevant information in the documents.",
                sources=[],
                query=f"[Image: {description[:100]}...]",
                processing_time_ms=timer.elapsed_ms,
            )

        # Generate answer
        answer = await _generator.generate_answer(
            query=f"Based on this image content: {description}",
            context_chunks=results,
        )

        timer.stop()

        sources = [
            ChunkResult(
                text=r["text"][:500],
                source_file=r.get("metadata", {}).get("source_file", "Unknown"),
                page_number=r.get("metadata", {}).get("page_number"),
                chunk_index=r.get("metadata", {}).get("chunk_index", 0),
                relevance_score=r.get("rerank_score", r.get("score", 0)),
                metadata=r.get("metadata", {}),
            )
            for r in results
        ]

        return QueryResponse(
            answer=answer,
            sources=sources,
            query=f"[Image query: {description[:200]}]",
            processing_time_ms=timer.elapsed_ms,
        )

    except Exception as e:
        logger.error(f"Image query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════
# DOCUMENT QUERY — Search using an uploaded document
# ═════════════════════════════════════════════════════════════════

@router.post("/api/v1/query/document", response_model=QueryResponse, tags=["Search"])
async def query_document(
    document: UploadFile = File(..., description="Document to search with"),
    top_k: int = Query(5, ge=1, le=50, description="Number of results"),
):
    """
    Upload a document and search for answers based on its content.
    The system will extract the text from the document and use it as a query.

    Supports: PDF, DOCX, TXT, MD
    """
    timer = Timer().start()

    if not validate_file_extension(document.filename, settings.ALLOWED_DOC_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {settings.ALLOWED_DOC_EXTENSIONS}",
        )

    try:
        # Save uploaded file temporarily
        content = await document.read()
        file_path = save_upload_file(content, document.filename)

        # Parse the document to extract text
        from app.ingestion.parsers import parse_document
        pages = parse_document(file_path)
        full_text = "\n\n".join(p["text"] for p in pages)

        # Use the document text as the query (take first 2000 chars for the query)
        query_text = full_text[:2000]

        # Search for relevant information
        results = _retriever.retrieve(query=query_text, top_k=top_k)

        if not results:
            timer.stop()
            return QueryResponse(
                answer="No relevant information found in the knowledge base for this document.",
                sources=[],
                query=f"[Document: {document.filename}]",
                processing_time_ms=timer.elapsed_ms,
            )

        # Generate answer based on the document query and retrieved context
        answer = await _generator.generate_answer(
            query=f"Based on this document content, provide relevant information:\n\n{query_text[:1000]}",
            context_chunks=results,
        )

        timer.stop()

        # Clean up temporary file
        try:
            os.remove(file_path)
        except Exception:
            pass

        sources = [
            ChunkResult(
                text=r["text"][:500],
                source_file=r.get("metadata", {}).get("source_file", "Unknown"),
                page_number=r.get("metadata", {}).get("page_number"),
                chunk_index=r.get("metadata", {}).get("chunk_index", 0),
                relevance_score=r.get("rerank_score", r.get("score", 0)),
                metadata=r.get("metadata", {}),
            )
            for r in results
        ]

        return QueryResponse(
            answer=answer,
            sources=sources,
            query=f"[Document: {document.filename}]",
            processing_time_ms=timer.elapsed_ms,
        )

    except Exception as e:
        logger.error(f"Document query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════
# SPEECH QUERY — Search using voice/audio
# ═════════════════════════════════════════════════════════════════

@router.post("/api/v1/query/speech", response_model=QueryResponse, tags=["Search"])
async def query_speech(
    audio: UploadFile = File(..., description="Audio file with your question"),
    top_k: int = Query(5, ge=1, le=50, description="Number of results"),
):
    """
    Ask a question using voice. Upload an audio recording and the system will:
    1. Transcribe the audio to text
    2. Search the documents
    3. Generate an answer

    Supports: MP3, WAV, M4A, OGG, FLAC, WEBM
    """
    timer = Timer().start()

    if not validate_file_extension(audio.filename, settings.ALLOWED_AUDIO_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio format. Allowed: {settings.ALLOWED_AUDIO_EXTENSIONS}",
        )

    try:
        # Save audio file temporarily
        content = await audio.read()
        file_path = save_upload_file(content, audio.filename)

        # Transcribe audio to text
        transcribed_text = await _transcriber.transcribe(file_path)
        logger.info(f"Transcribed speech: '{transcribed_text[:100]}...'")

        if not transcribed_text.strip():
            raise HTTPException(status_code=400, detail="Could not understand the audio.")

        # Search using the transcribed text
        results = _retriever.retrieve(query=transcribed_text, top_k=top_k)

        if not results:
            timer.stop()
            return QueryResponse(
                answer=f"Transcribed question: \"{transcribed_text}\"\n\n"
                       "No relevant information found in the documents.",
                sources=[],
                query=transcribed_text,
                processing_time_ms=timer.elapsed_ms,
            )

        # Generate answer
        answer = await _generator.generate_answer(
            query=transcribed_text,
            context_chunks=results,
        )

        timer.stop()

        # Clean up temporary file
        try:
            os.remove(file_path)
        except Exception:
            pass

        sources = [
            ChunkResult(
                text=r["text"][:500],
                source_file=r.get("metadata", {}).get("source_file", "Unknown"),
                page_number=r.get("metadata", {}).get("page_number"),
                chunk_index=r.get("metadata", {}).get("chunk_index", 0),
                relevance_score=r.get("rerank_score", r.get("score", 0)),
                metadata=r.get("metadata", {}),
            )
            for r in results
        ]

        return QueryResponse(
            answer=answer,
            sources=sources,
            query=transcribed_text,
            processing_time_ms=timer.elapsed_ms,
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Speech query error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════
# DOCUMENT INGESTION — Upload and process documents
# ═════════════════════════════════════════════════════════════════

@router.post("/api/v1/ingest", response_model=IngestionResponse, tags=["Documents"])
async def ingest_document(
    file: UploadFile = File(..., description="Document to upload and process"),
):
    """
    Upload a document to add it to the knowledge base.

    The system will:
    1. Parse the document (extract text)
    2. Split it into meaningful chunks
    3. Generate embeddings (number representations)
    4. Store everything in the vector database

    After this, the document's content will be searchable.
    Supports: PDF, DOCX, TXT, MD
    """
    # Validate file type
    if not validate_file_extension(file.filename, settings.ALLOWED_DOC_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.filename}. "
                   f"Allowed: {settings.ALLOWED_DOC_EXTENSIONS}",
        )

    # Read and validate file size
    content = await file.read()
    if not validate_file_size(len(content)):
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size: {settings.MAX_FILE_SIZE_MB}MB",
        )

    try:
        # Save file to disk
        file_path = save_upload_file(content, file.filename)

        # Run the ingestion pipeline
        result = await _pipeline.ingest_file(file_path, file.filename)
        return result

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Ingestion error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


# ═════════════════════════════════════════════════════════════════
# DOCUMENT MANAGEMENT — List and delete documents
# ═════════════════════════════════════════════════════════════════

@router.get("/api/v1/documents", response_model=list[DocumentInfo], tags=["Documents"])
async def list_documents():
    """List all documents that have been ingested into the system."""
    sources = _vector_store.get_all_sources()
    return [
        DocumentInfo(
            filename=s["filename"],
            doc_type=s["doc_type"],
            num_chunks=s["num_chunks"],
            ingested_at=s.get("ingested_at"),
        )
        for s in sources
    ]


@router.delete("/api/v1/documents/{filename}", tags=["Documents"])
async def delete_document(filename: str):
    """
    Delete a document and all its chunks from the knowledge base.
    """
    count = _vector_store.delete_by_source(filename)
    if count == 0:
        raise HTTPException(status_code=404, detail=f"Document '{filename}' not found.")

    return {
        "message": f"Deleted '{filename}' ({count} chunks removed)",
        "filename": filename,
        "chunks_deleted": count,
    }
