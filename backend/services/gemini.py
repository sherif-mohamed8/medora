"""Gemini LLM client wrapper for the Medical AI Assistant.

Provides helpers to stream text responses, build content parts (text and
image), and construct content objects for the Google Generative AI SDK.
All API key and model configuration is loaded from backend.config.

The client is lazily initialized on first use so that importing this module
does not fail when GEMINI_API_KEY is absent (e.g. during test collection
in CI). The key is validated at application startup (see backend.main.lifespan).
"""

from google import genai
from google.genai import types

from backend.config import GEMINI_API_KEY, GEMINI_MODEL

_client = None


def _get_client() -> genai.Client:
    """Return the shared Gemini client, creating it on first call."""
    global _client
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def stream_text(contents, system_prompt: str = None) -> str:
    """Stream a Gemini text generation request and return the full response.

    Args:
        contents: A Content object or list of Content objects forming the prompt.
        system_prompt: Optional system instruction to guide the model.

    Returns:
        The concatenated text of all streamed chunks.
    """
    # Accept both a single Content object and a list of Content objects
    if isinstance(contents, list):
        contents = contents

    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(include_thoughts=False),
        system_instruction=system_prompt,
    )
    full = ""
    for chunk in _get_client().models.generate_content_stream(
        model=GEMINI_MODEL, contents=contents, config=config
    ):
        if chunk.text:
            full += chunk.text
    return full


def make_text_part(text: str) -> types.Part:
    """Create a text Part for Gemini content."""
    return types.Part.from_text(text=text)


def make_image_part(image_bytes: bytes, mime_type: str = "image/jpeg") -> types.Part:
    """Create an image Part for Gemini content from raw bytes."""
    return types.Part.from_bytes(data=image_bytes, mime_type=mime_type)


def make_content(parts: list, role: str = "user") -> types.Content:
    """Assemble a Content object from a list of parts."""
    return types.Content(role=role, parts=parts)
