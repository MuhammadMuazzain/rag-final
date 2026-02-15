"""
Configuration settings for the RAG system.
All settings can be changed using environment variables or a .env file.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings


# Base directory of the project
BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """All configuration for the RAG system lives here."""

    # ── App ──────────────────────────────────────────────
    APP_NAME: str = "RAG Document Intelligence System"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # ── OpenAI ───────────────────────────────────────────
    OPENAI_API_KEY: str = ""
    LLM_MODEL: str = "gpt-4o-mini"          # Model used for answer generation
    VISION_MODEL: str = "gpt-4o-mini"        # Model used for image understanding
    WHISPER_MODEL: str = "whisper-1"         # Model used for speech-to-text

    # ── Embedding Model ──────────────────────────────────
    # This runs locally on your machine (free, no API key needed)
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384           # Dimension for all-MiniLM-L6-v2

    # ── Reranker Model ───────────────────────────────────
    # Also runs locally (free)
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ── ChromaDB (Vector Database) ───────────────────────
    CHROMA_PERSIST_DIR: str = str(BASE_DIR / "data" / "vectordb")
    COLLECTION_NAME: str = "documents"

    # ── Chunking Settings ────────────────────────────────
    CHUNK_SIZE: int = 512                    # Max tokens per chunk
    CHUNK_OVERLAP: int = 50                  # Overlap between chunks

    # ── Retrieval Settings ───────────────────────────────
    TOP_K_RETRIEVAL: int = 20                # How many chunks to fetch initially
    TOP_K_RERANK: int = 5                    # How many to keep after reranking

    # ── Rate Limiting ────────────────────────────────────
    RATE_LIMIT_PER_MINUTE: int = 30          # Max requests per minute per IP

    # ── File Upload ──────────────────────────────────────
    UPLOAD_DIR: str = str(BASE_DIR / "data" / "documents")
    MAX_FILE_SIZE_MB: int = 50

    # ── Allowed File Types ───────────────────────────────
    ALLOWED_DOC_EXTENSIONS: list[str] = [".pdf", ".docx", ".txt", ".md"]
    ALLOWED_IMAGE_EXTENSIONS: list[str] = [".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"]
    ALLOWED_AUDIO_EXTENSIONS: list[str] = [".mp3", ".wav", ".m4a", ".ogg", ".flac", ".webm"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Create one settings object used everywhere
settings = Settings()

# Make sure upload and vectordb directories exist
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
