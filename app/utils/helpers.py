"""
Helper utilities used across the application.
"""

import base64
import logging
import os
import time
import uuid
from pathlib import Path
from typing import Optional

from app.config import settings

logger = logging.getLogger(__name__)


def save_upload_file(file_content: bytes, filename: str) -> str:
    """
    Save an uploaded file to the upload directory.

    Args:
        file_content: Raw bytes of the uploaded file.
        filename: Original filename.

    Returns:
        Path to the saved file on disk.
    """
    # Create a unique filename to avoid collisions
    unique_name = f"{uuid.uuid4().hex[:8]}_{filename}"
    file_path = os.path.join(settings.UPLOAD_DIR, unique_name)

    with open(file_path, "wb") as f:
        f.write(file_content)

    logger.info(f"Saved uploaded file: {file_path} ({len(file_content)} bytes)")
    return file_path


def validate_file_extension(filename: str, allowed_extensions: list[str]) -> bool:
    """Check if a file has an allowed extension."""
    ext = Path(filename).suffix.lower()
    return ext in allowed_extensions


def validate_file_size(file_size: int) -> bool:
    """Check if file size is within the limit."""
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    return file_size <= max_bytes


def image_to_base64(image_path: str) -> str:
    """Convert an image file to base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def bytes_to_base64(data: bytes) -> str:
    """Convert raw bytes to base64 string."""
    return base64.b64encode(data).decode("utf-8")


class Timer:
    """Simple timer for measuring how long things take."""

    def __init__(self):
        self.start_time = None
        self.end_time = None

    def start(self):
        self.start_time = time.time()
        return self

    def stop(self):
        self.end_time = time.time()
        return self

    @property
    def elapsed_ms(self) -> float:
        """Return elapsed time in milliseconds."""
        if self.start_time is None:
            return 0
        end = self.end_time or time.time()
        return (end - self.start_time) * 1000
