"""
Main Application — the entry point that starts everything up.

This file:
  1. Creates the FastAPI application
  2. Initializes all components (embedding engine, vector store, etc.)
  3. Adds middleware (rate limiting, CORS, logging)
  4. Registers all API routes
  5. Starts the server
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    This runs when the server starts up and shuts down.
    We initialize all the heavy components here (models, databases, etc.)
    so they're ready when the first request comes in.
    """
    logger.info("=" * 60)
    logger.info(f"  Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    logger.info("=" * 60)

    # ── Initialize Components ────────────────────────────
    logger.info("Loading embedding model...")
    from app.indexing.embeddings import EmbeddingEngine
    embedding_engine = EmbeddingEngine()
    # Pre-load the model so the first request isn't slow
    embedding_engine.embed_query("warmup")
    logger.info("Embedding model ready.")

    logger.info("Connecting to vector database...")
    from app.indexing.vector_store import VectorStore
    vector_store = VectorStore()
    logger.info(f"Vector database ready. {vector_store.total_chunks} chunks stored.")

    logger.info("Loading reranker model...")
    from app.retrieval.reranker import Reranker
    reranker = Reranker()
    logger.info("Reranker ready.")

    logger.info("Setting up answer generator...")
    from app.reasoning.generator import AnswerGenerator
    generator = AnswerGenerator()

    logger.info("Setting up speech transcriber...")
    from app.speech.transcriber import SpeechTranscriber
    transcriber = SpeechTranscriber()

    logger.info("Setting up ingestion pipeline...")
    from app.ingestion.pipeline import IngestionPipeline
    pipeline = IngestionPipeline(
        vector_store=vector_store,
        embedding_engine=embedding_engine,
    )

    logger.info("Setting up retriever...")
    from app.retrieval.retriever import MultiStageRetriever
    retriever = MultiStageRetriever(
        vector_store=vector_store,
        embedding_engine=embedding_engine,
        reranker=reranker,
    )

    # ── Inject dependencies into routes ──────────────────
    from app.api.routes import set_dependencies
    set_dependencies(
        pipeline=pipeline,
        retriever=retriever,
        generator=generator,
        vector_store=vector_store,
        transcriber=transcriber,
    )

    logger.info("=" * 60)
    logger.info("  All systems ready! Server is accepting requests.")
    logger.info("=" * 60)

    yield  # Server is running

    # Shutdown
    logger.info("Shutting down...")


# ── Create the FastAPI app ───────────────────────────────
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "An intelligent document query system that retrieves and generates "
        "accurate answers from manuals, regulations, and technical documents. "
        "Supports searching with text, images, documents, and speech."
    ),
    lifespan=lifespan,
)

# ── Add Middleware ───────────────────────────────────────

# CORS — allow browsers to call our API from any domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # In production, list specific domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Rate Limiting — prevent abuse
from app.api.middleware import RateLimitMiddleware, RequestLoggingMiddleware
app.add_middleware(RateLimitMiddleware)
app.add_middleware(RequestLoggingMiddleware)

# ── Register Routes ──────────────────────────────────────
from app.api.routes import router
app.include_router(router)


# ── Root endpoint ────────────────────────────────────────
@app.get("/", tags=["System"])
async def root():
    """Welcome page — confirms the API is running."""
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
        "message": "Welcome! Visit /docs for the interactive API documentation.",
    }
