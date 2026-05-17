"""Integration tests for FastAPI endpoints via the running server.

These tests require the backend to be running on localhost:8000.
Start it with: uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

If the server is not running, these tests are skipped.
"""

import httpx
import pytest

API_BASE = "http://localhost:8000"


def _server_available() -> bool:
    try:
        r = httpx.get(f"{API_BASE}/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _server_available(), reason="Backend server not running on :8000"
)


class TestHealthEndpoint:
    @pytest.mark.asyncio
    async def test_health_returns_ok(self):
        async with httpx.AsyncClient(base_url=API_BASE) as client:
            response = await client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestProfileEndpoints:
    @pytest.mark.asyncio
    async def test_get_profile_for_existing_user(self):
        async with httpx.AsyncClient(base_url=API_BASE) as client:
            response = await client.get("/users/1/profile")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "insights" in data

    @pytest.mark.asyncio
    async def test_get_profile_for_nonexistent_user(self):
        async with httpx.AsyncClient(base_url=API_BASE) as client:
            response = await client.get("/users/9999/profile")
        assert response.status_code == 404

    @pytest.mark.asyncio
    async def test_get_memory_entries(self):
        async with httpx.AsyncClient(base_url=API_BASE) as client:
            response = await client.get("/users/1/profile/memory")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    @pytest.mark.asyncio
    async def test_get_interactions(self):
        async with httpx.AsyncClient(base_url=API_BASE) as client:
            response = await client.get("/users/1/profile/interactions")
        assert response.status_code == 200
        assert isinstance(response.json(), list)

    @pytest.mark.asyncio
    async def test_get_insights(self):
        async with httpx.AsyncClient(base_url=API_BASE) as client:
            response = await client.get("/users/1/profile/insights")
        assert response.status_code == 200
        data = response.json()
        assert "diseases" in data


class TestChatEndpoint:
    @pytest.mark.asyncio
    async def test_chat_text_message(self):
        """Test chat with a simple medical question (live Gemini call)."""
        async with httpx.AsyncClient(base_url=API_BASE, timeout=120) as client:
            response = await client.post(
                "/chat",
                data={"user_id": 1, "message": "What are common cold symptoms?"},
            )
        assert response.status_code == 200
        data = response.json()
        assert data["agent_used"] in (
            "search_medical_information",
            "analyze_medical_image",
            "analyze_medical_report",
            "get_patient_context",
            "direct",
            "blocked",
            "error",
        )
        assert "response" in data
        assert data["warning"] == "AI-generated. Not a diagnosis."
