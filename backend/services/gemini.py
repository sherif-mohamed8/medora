"""Gemini LLM client wrapper for the Medical AI Assistant.

Provides helpers to stream text responses, build content parts (text and
image), and construct content objects for the Google Generative AI SDK.
All API key and model configuration is loaded from backend.config.

GEMINI_API_KEY is validated at application startup (see backend.main.lifespan)
so this module can safely assume it is set when these functions are called.
"""

from google import genai
from google.genai import types

from backend.config import GEMINI_API_KEY, GEMINI_MODEL

client = genai.Client(api_key=GEMINI_API_KEY)


def stream_text(contents: list, system_prompt: str = None) -> str:
    """Stream a Gemini text generation request and return the full response.

    Args:
        contents: A list of Content objects forming the prompt.
        system_prompt: Optional system instruction to guide the model.

    Returns:
        The concatenated text of all streamed chunks.
    """
    config = types.GenerateContentConfig(
        thinking_config=types.ThinkingConfig(thinking_budget=-1),
        system_instruction=system_prompt,
    )
    full = ""
    for chunk in client.models.generate_content_stream(
        model=GEMINI_MODEL, contents=contents, config=config
    ):
        if chunk.text:
            full += chunk.text
    return full


def make_text_part(text: str) -> types.Part:
    """Create a text Part for Gemini content.

    Args:
        text: The text string to include.

    Returns:
        A types.Part wrapping the provided text.
    """
    return types.Part.from_text(text=text)


def make_image_part(image_bytes: bytes, mime_type: str = "image/jpeg") -> types.Part:
    """Create an image Part for Gemini content from raw bytes.

    Args:
        image_bytes: Raw image data in bytes.
        mime_type: MIME type of the image (default: image/jpeg).

    Returns:
        A types.Part wrapping the provided image data.
    """
    return types.Part.from_bytes(data=image_bytes, mime_type=mime_type)


def make_content(parts: list, role: str = "user") -> types.Content:
    """Assemble a Content object from a list of parts.

    Args:
        parts: List of types.Part objects (text, image, etc.).
        role: The role for the content block (default: "user").

    Returns:
        A types.Content ready to send to the Gemini API.
    """
    return types.Content(role=role, parts=parts)
