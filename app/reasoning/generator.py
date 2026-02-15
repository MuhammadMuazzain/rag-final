"""
Answer Generator — uses an LLM to create grounded answers from retrieved context.

How it works:
  1. Takes the user's question and the retrieved context chunks
  2. Builds a prompt telling the LLM to answer based ONLY on the context
  3. Sends it to OpenAI's API
  4. Returns the generated answer (with optional streaming)

The key principle is "grounding" — the answer must come from the actual documents,
not from the model's general knowledge. This prevents hallucination (making things up).
"""

import logging
from typing import AsyncGenerator, Optional

from openai import AsyncOpenAI

from app.config import settings
from app.reasoning.prompts import SYSTEM_PROMPT, build_qa_prompt

logger = logging.getLogger(__name__)


class AnswerGenerator:
    """
    Generates grounded answers using OpenAI's chat models.
    Supports both regular and streaming responses.
    """

    def __init__(self):
        """Initialize the OpenAI client."""
        if not settings.OPENAI_API_KEY:
            logger.warning(
                "OPENAI_API_KEY is not set! Answer generation will not work. "
                "Set it in your .env file."
            )
        self._client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)

    async def generate_answer(
        self,
        query: str,
        context_chunks: list[dict],
        model: str = None,
    ) -> str:
        """
        Generate a complete answer (non-streaming).

        Args:
            query: The user's question.
            context_chunks: Retrieved document chunks.
            model: Which LLM to use (defaults to settings.LLM_MODEL).

        Returns:
            The generated answer as a string.
        """
        if model is None:
            model = settings.LLM_MODEL

        user_prompt = build_qa_prompt(query, context_chunks)

        try:
            response = await self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,       # Low temperature = more factual, less creative
                max_tokens=2000,
                top_p=0.9,
            )

            answer = response.choices[0].message.content
            logger.info(f"Generated answer ({len(answer)} chars) for query: '{query[:60]}...'")
            return answer

        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            raise RuntimeError(f"Failed to generate answer: {e}")

    async def generate_answer_stream(
        self,
        query: str,
        context_chunks: list[dict],
        model: str = None,
    ) -> AsyncGenerator[str, None]:
        """
        Generate an answer with streaming (tokens arrive one by one).
        This gives the user immediate feedback instead of waiting.

        Args:
            query: The user's question.
            context_chunks: Retrieved document chunks.
            model: Which LLM to use.

        Yields:
            One token (word piece) at a time.
        """
        if model is None:
            model = settings.LLM_MODEL

        user_prompt = build_qa_prompt(query, context_chunks)

        try:
            stream = await self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=2000,
                top_p=0.9,
                stream=True,           # Enable streaming
            )

            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            logger.error(f"Error in streaming generation: {e}")
            yield f"\n\n[Error generating answer: {e}]"

    async def describe_image(self, image_base64: str) -> str:
        """
        Use a vision model to describe an image.
        This is used when the user searches with an image.

        Args:
            image_base64: Base64-encoded image data.

        Returns:
            A text description of the image.
        """
        from app.reasoning.prompts import IMAGE_DESCRIPTION_PROMPT

        try:
            response = await self._client.chat.completions.create(
                model=settings.VISION_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": IMAGE_DESCRIPTION_PROMPT},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{image_base64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ],
                max_tokens=1000,
            )

            description = response.choices[0].message.content
            logger.info(f"Image description: {description[:100]}...")
            return description

        except Exception as e:
            logger.error(f"Error describing image: {e}")
            raise RuntimeError(f"Failed to describe image: {e}")

    async def transcribe_audio(self, audio_file_path: str) -> str:
        """
        Transcribe an audio file to text using OpenAI Whisper.

        Args:
            audio_file_path: Path to the audio file.

        Returns:
            The transcribed text.
        """
        try:
            with open(audio_file_path, "rb") as audio_file:
                response = await self._client.audio.transcriptions.create(
                    model=settings.WHISPER_MODEL,
                    file=audio_file,
                    response_format="text",
                )

            logger.info(f"Transcribed audio: '{str(response)[:100]}...'")
            return str(response)

        except Exception as e:
            logger.error(f"Error transcribing audio: {e}")
            raise RuntimeError(f"Failed to transcribe audio: {e}")
