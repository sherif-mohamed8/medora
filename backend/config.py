"""
Centralized configuration for the Medical AI Assistant.
All settings are loaded from environment variables / .env file.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from project root
_env_path = Path(__file__).resolve().parent.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path)

# Database
DATABASE_URL: str = os.environ.get(
    "DATABASE_URL", "postgresql+asyncpg://postgres:secret@localhost:5432/medical_ai"
)

# Gemini
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

# Tavily (web search)
TAVILY_API_KEY: str = os.environ.get("TAVILY_API_KEY", "")

# API
API_HOST: str = os.environ.get("API_HOST", "0.0.0.0")
API_PORT: int = int(os.environ.get("API_PORT", "8000"))
CORS_ORIGINS: list = os.environ.get("CORS_ORIGINS", "*").split(",")

# Rate limiting
GEMINI_SLEEP_SECONDS: int = int(os.environ.get("GEMINI_SLEEP_SECONDS", "2"))

# Profile
INTERACTION_LIMIT: int = int(os.environ.get("INTERACTION_LIMIT", "20"))
