"""Tests for the centralized configuration module."""

import os

import pytest

from backend.config import (
    API_HOST,
    API_PORT,
    CORS_ORIGINS,
    DATABASE_URL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    GEMINI_SLEEP_SECONDS,
    INTERACTION_LIMIT,
)


class TestConfig:
    def test_database_url_is_set(self):
        assert DATABASE_URL is not None
        assert "postgresql" in DATABASE_URL

    @pytest.mark.skipif(
        not os.environ.get("GEMINI_API_KEY"),
        reason="GEMINI_API_KEY not set — skipping key validation",
    )
    def test_gemini_api_key_loaded(self):
        assert GEMINI_API_KEY != ""
        assert GEMINI_API_KEY != "your_key_here"

    def test_gemini_model_default(self):
        assert GEMINI_MODEL == "gemini-2.5-flash"

    def test_api_defaults(self):
        assert API_HOST == "0.0.0.0"
        assert API_PORT == 8000

    def test_cors_origins(self):
        assert isinstance(CORS_ORIGINS, list)

    def test_rate_limit_default(self):
        assert GEMINI_SLEEP_SECONDS == 2

    def test_interaction_limit_default(self):
        assert INTERACTION_LIMIT == 20
