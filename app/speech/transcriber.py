"""
Speech Transcriber — converts audio to text.

Uses OpenAI's Whisper API to convert speech into text, which can then
be used as a search query. This enables voice-based searching.

Supported audio formats: mp3, wav, m4a, ogg, flac, webm
"""

import logging
import os
from pathlib import Path

from openai import AsyncOpenAI

from app.config import settings

logger = logging.getLogger(__name__)


class SpeechTranscriber:
    """
    Transcribes audio files to text using OpenAI Whisper.
    """

    def __init__(self):
        self._client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    async def transcribe(self, audio_file_path: str) -> str:
        """
        Transcribe an audio file to text.

        Args:
            audio_file_path: Path to the audio file on disk.

        Returns:
            The transcribed text.
        """
        path = Path(audio_file_path)

        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_file_path}")

        # Check file extension
        if path.suffix.lower() not in settings.ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format: {path.suffix}. "
                f"Supported: {settings.ALLOWED_AUDIO_EXTENSIONS}"
            )

        # Check file size
        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > 25:  # Whisper API limit is 25MB
            raise ValueError(
                f"Audio file too large ({file_size_mb:.1f}MB). "
                f"Whisper API limit is 25MB."
            )

        try:
            with open(audio_file_path, "rb") as audio_file:
                response = await self._client.audio.transcriptions.create(
                    model=settings.WHISPER_MODEL,
                    file=audio_file,
                    response_format="text",
                )

            text = str(response).strip()
            logger.info(f"Transcribed audio ({file_size_mb:.1f}MB): '{text[:100]}...'")
            return text

        except Exception as e:
            logger.error(f"Transcription error: {e}")
            raise RuntimeError(f"Failed to transcribe audio: {e}")
