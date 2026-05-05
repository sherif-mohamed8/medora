"""LangChain-native LLM service wrapping Google Gemini."""

from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import GEMINI_API_KEY, GEMINI_MODEL


def get_llm(temperature: float = 0.7) -> ChatGoogleGenerativeAI:
    """Return a configured ChatGoogleGenerativeAI instance."""
    return ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        google_api_key=GEMINI_API_KEY,
        temperature=temperature,
    )
