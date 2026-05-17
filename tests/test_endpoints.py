"""Comprehensive integration tests for FastAPI backend endpoints.

Uses FastAPI's TestClient with mocked dependencies so that no real
Gemini API calls or database connections are required. All external
services (LLM, DB, agent) are replaced with lightweight fakes.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage

from backend.agents.coordinator import _extract_tool_names

# ---------------------------------------------------------------------------
# Helpers to build a TestClient without triggering the real lifespan
# ---------------------------------------------------------------------------


def _make_test_app():
    """Import and patch the app so the lifespan does not require GEMINI_API_KEY or DB."""
    with (
        patch("backend.main.GEMINI_API_KEY", "fake-key-for-testing"),
        patch("backend.main.engine") as mock_engine,
    ):
        # Make engine.begin() return an async context manager that succeeds
        mock_conn = MagicMock()
        mock_conn.run_sync = AsyncMock()

        @asynccontextmanager
        async def fake_begin():
            yield mock_conn

        mock_engine.begin = fake_begin
        mock_engine.connect = fake_begin

        from backend.main import app  # import after patching

        return app


def _get_client() -> TestClient:
    """Return a TestClient wired to the patched app with DB dependency overridden."""
    app = _make_test_app()

    async def _override_get_db():
        """Yield a mock async session that does nothing."""
        mock_session = AsyncMock()
        mock_session.execute = AsyncMock(return_value=MagicMock())
        mock_session.commit = AsyncMock()
        mock_session.add = MagicMock()
        mock_session.refresh = AsyncMock()
        yield mock_session

    app.dependency_overrides["backend.services.db.get_db"] = None  # clear first
    from backend.services.db import get_db

    app.dependency_overrides[get_db] = _override_get_db
    return TestClient(app)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client():
    """Module-scoped test client (app is stateless between requests)."""
    c = _get_client()
    yield c


@pytest.fixture()
def mock_process_chat():
    """Patch process_chat in the chat router to avoid real Gemini calls."""
    with patch("backend.routes.chat.process_chat", new_callable=AsyncMock) as m:
        yield m


@pytest.fixture()
def mock_profile_service():
    """Patch all profile-service functions to avoid real DB queries."""
    with (
        patch("backend.routes.profile.get_full_profile", new_callable=AsyncMock) as full,
        patch("backend.routes.profile.get_memory_entries", new_callable=AsyncMock) as memory,
        patch("backend.routes.profile.get_interactions", new_callable=AsyncMock) as interactions,
        patch("backend.routes.profile.get_insights", new_callable=AsyncMock) as insights,
    ):
        yield {
            "full": full,
            "memory": memory,
            "interactions": interactions,
            "insights": insights,
        }


# ===================================================================
# 1. Health endpoint
# ===================================================================


class TestHealthEndpoint:
    """Tests for GET /health."""

    def test_health_returns_200(self, client):
        with patch("backend.main.engine") as mock_engine:
            mock_conn = MagicMock()
            mock_conn.execute = AsyncMock(return_value=MagicMock())

            @asynccontextmanager
            async def fake_connect():
                yield mock_conn

            mock_engine.connect = fake_connect
            response = client.get("/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["database"] == "connected"

    def test_health_returns_503_when_db_unavailable(self, client):
        with patch("backend.main.engine") as mock_engine:
            mock_engine.connect = MagicMock(side_effect=Exception("DB down"))
            response = client.get("/health")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "degraded"
        assert body["database"] == "unavailable"


# ===================================================================
# 2. Chat endpoint
# ===================================================================


class TestChatEndpoint:
    """Tests for POST /chat."""

    def test_text_only_message(self, client, mock_process_chat):
        mock_process_chat.return_value = {
            "response": "Common cold symptoms include runny nose and sore throat.",
            "agent_used": "search_medical_information",
            "insights_saved": 0,
            "warning": "AI-generated. Not a diagnosis.",
        }
        response = client.post("/chat", data={"user_id": "1", "message": "What are cold symptoms?"})
        assert response.status_code == 200
        data = response.json()
        assert data["response"] == "Common cold symptoms include runny nose and sore throat."
        assert data["agent_used"] == "search_medical_information"
        assert data["insights_saved"] == 0
        assert data["warning"] == "AI-generated. Not a diagnosis."

    def test_message_with_image_upload(self, client, mock_process_chat):
        mock_process_chat.return_value = {
            "response": "The image shows a skin condition that may require attention.",
            "agent_used": "analyze_medical_image",
            "insights_saved": 1,
            "warning": "AI-generated. Not a diagnosis.",
        }
        fake_image = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100  # minimal PNG header
        response = client.post(
            "/chat",
            data={"user_id": "2", "message": "Analyze this skin image"},
            files={"file": ("photo.png", fake_image, "image/png")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["agent_used"] == "analyze_medical_image"
        assert "skin condition" in data["response"]
        mock_process_chat.assert_called_once()
        call_args = mock_process_chat.call_args
        # process_chat is called with positional args: (user_id, message, file_bytes, file_type, db)
        assert call_args[0][3] == "image/png"

    def test_message_with_pdf_upload(self, client, mock_process_chat):
        mock_process_chat.return_value = {
            "response": "The lab results show slightly elevated glucose.",
            "agent_used": "analyze_medical_report",
            "insights_saved": 2,
            "warning": "AI-generated. Not a diagnosis.",
        }
        fake_pdf = b"%PDF-1.4" + b"\x00" * 100  # minimal PDF header
        response = client.post(
            "/chat",
            data={"user_id": "3", "message": "Analyze this lab report"},
            files={"file": ("report.pdf", fake_pdf, "application/pdf")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["agent_used"] == "analyze_medical_report"
        assert data["insights_saved"] == 2

    def test_missing_user_id_returns_422(self, client, mock_process_chat):
        response = client.post("/chat", data={"message": "Hello"})
        assert response.status_code == 422

    def test_missing_message_returns_422(self, client, mock_process_chat):
        response = client.post("/chat", data={"user_id": "1"})
        assert response.status_code == 422

    def test_missing_both_fields_returns_422(self, client, mock_process_chat):
        response = client.post("/chat", data={})
        assert response.status_code == 422

    def test_error_handling_when_agent_fails(self, client, mock_process_chat):
        mock_process_chat.side_effect = RuntimeError("Gemini API quota exceeded")
        response = client.post("/chat", data={"user_id": "1", "message": "What is diabetes?"})
        assert response.status_code == 200
        data = response.json()
        assert data["agent_used"] == "error"
        assert "error" in data["response"].lower() or "Error" in data["response"]
        assert data["insights_saved"] == 0

    def test_chat_response_model_fields(self, client, mock_process_chat):
        mock_process_chat.return_value = {
            "response": "Test response",
            "agent_used": "direct",
            "insights_saved": 0,
            "warning": "AI-generated. Not a diagnosis.",
        }
        response = client.post("/chat", data={"user_id": "1", "message": "Hi"})
        data = response.json()
        # Validate the response matches ChatResponse schema
        assert set(data.keys()) == {"response", "agent_used", "insights_saved", "warning"}


# ===================================================================
# 3. Profile endpoints
# ===================================================================


class TestProfileEndpoints:
    """Tests for GET /users/{user_id}/profile/* endpoints."""

    def test_get_full_profile(self, client, mock_profile_service):
        mock_profile_service["full"].return_value = {
            "name": "Test Patient",
            "age": 45,
            "gender": "male",
            "blood_type": "O+",
            "interaction_count": 3,
            "last_seen": "2025-01-01T00:00:00",
            "memory_summary": "Patient has diabetes.",
            "insights": {
                "diseases": [
                    {
                        "value": "Type 2 diabetes",
                        "detail": None,
                        "confidence": "high",
                        "source": None,
                        "created_at": None,
                    }
                ],
                "findings": [],
                "medications": [],
            },
        }
        response = client.get("/users/1/profile")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "Test Patient"
        assert data["age"] == 45
        assert "insights" in data

    def test_get_profile_not_found(self, client, mock_profile_service):
        mock_profile_service["full"].return_value = None
        response = client.get("/users/9999/profile")
        assert response.status_code == 404
        assert response.json()["detail"] == "User not found"

    def test_get_memory_entries(self, client, mock_profile_service):
        mock_profile_service["memory"].return_value = [
            {
                "summary": "Memory 1",
                "conditions": ["diabetes"],
                "findings": ["elevated HbA1c"],
                "timestamp": "2025-01-01T00:00:00",
            },
        ]
        response = client.get("/users/1/profile/memory")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["summary"] == "Memory 1"

    def test_get_memory_entries_empty(self, client, mock_profile_service):
        mock_profile_service["memory"].return_value = []
        response = client.get("/users/1/profile/memory")
        assert response.status_code == 200
        assert response.json() == []

    def test_get_interactions(self, client, mock_profile_service):
        mock_profile_service["interactions"].return_value = [
            {
                "message_snippet": "What is diabetes?",
                "agent_used": "retrieval",
                "response_snippet": "Diabetes is...",
                "timestamp": "2025-01-01T00:00:00",
            },
        ]
        response = client.get("/users/1/profile/interactions")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0]["agent_used"] == "retrieval"

    def test_get_insights(self, client, mock_profile_service):
        mock_profile_service["insights"].return_value = {
            "diseases": [
                {
                    "value": "Hypertension",
                    "detail": "BP 160/100",
                    "confidence": "high",
                    "source": "report",
                    "created_at": "2025-01-01T00:00:00",
                }
            ],
            "findings": [],
            "medications": [],
        }
        response = client.get("/users/1/profile/insights")
        assert response.status_code == 200
        data = response.json()
        assert "diseases" in data
        assert data["diseases"][0]["value"] == "Hypertension"


# ===================================================================
# 4. Tool routing / coordinator content-building scenarios
# ===================================================================


class TestCoordinatorRouting:
    """Test that the coordinator builds correct user content based on file type.

    These tests patch the internal steps of process_chat so we can verify
    how file type influences the message sent to the agent.
    """

    @patch("backend.agents.coordinator.save_memory", new_callable=AsyncMock)
    @patch("backend.agents.coordinator.save_insights", new_callable=AsyncMock, return_value=0)
    @patch("backend.agents.coordinator.extract_insights", new_callable=AsyncMock, return_value={})
    @patch(
        "backend.agents.coordinator.filter_response",
        new_callable=AsyncMock,
        return_value="Filtered response",
    )
    @patch("backend.agents.coordinator.get_manager_agent")
    @patch("backend.agents.coordinator.get_memory", new_callable=AsyncMock, return_value="")
    @patch("backend.agents.coordinator.save_chat_message", new_callable=AsyncMock)
    @patch("backend.agents.coordinator.load_chat_history", new_callable=AsyncMock, return_value=[])
    @patch("backend.agents.coordinator.validate", new_callable=AsyncMock, return_value=True)
    async def test_text_only_builds_plain_message(
        self,
        mock_validate,
        mock_load_history,
        mock_save_chat,
        mock_get_memory,
        mock_get_agent,
        mock_filter,
        mock_extract,
        mock_save_insights,
        mock_save_memory,
    ):
        """Text-only messages should not include file-upload instructions."""
        mock_agent = MagicMock()
        mock_agent.ainvoke = AsyncMock(
            return_value={"messages": [MagicMock(content="Agent reply", tool_calls=[])]}
        )
        mock_get_agent.return_value = mock_agent

        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(
            return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=MagicMock()))
        )
        mock_db.commit = AsyncMock()
        mock_db.add = MagicMock()

        from backend.agents.coordinator import process_chat

        await process_chat(1, "What is diabetes?", None, None, mock_db)

        # The last message sent to the agent should be a HumanMessage with plain text
        agent_call_args = mock_agent.ainvoke.call_args
        messages = agent_call_args[0][0]["messages"]
        last_msg = messages[-1]
        assert isinstance(last_msg, HumanMessage)
        assert "uploaded" not in last_msg.content.lower()
        assert last_msg.content == "What is diabetes?"

    @patch("backend.agents.coordinator.save_memory", new_callable=AsyncMock)
    @patch("backend.agents.coordinator.save_insights", new_callable=AsyncMock, return_value=0)
    @patch("backend.agents.coordinator.extract_insights", new_callable=AsyncMock, return_value={})
    @patch(
        "backend.agents.coordinator.filter_response",
        new_callable=AsyncMock,
        return_value="Filtered response",
    )
    @patch("backend.agents.coordinator.get_manager_agent")
    @patch("backend.agents.coordinator.get_memory", new_callable=AsyncMock, return_value="")
    @patch("backend.agents.coordinator.save_chat_message", new_callable=AsyncMock)
    @patch("backend.agents.coordinator.load_chat_history", new_callable=AsyncMock, return_value=[])
    @patch("backend.agents.coordinator.validate", new_callable=AsyncMock, return_value=True)
    async def test_image_file_builds_image_message(
        self,
        mock_validate,
        mock_load_history,
        mock_save_chat,
        mock_get_memory,
        mock_get_agent,
        mock_filter,
        mock_extract,
        mock_save_insights,
        mock_save_memory,
    ):
        """Image uploads should produce a message mentioning 'image' and the MIME type."""
        mock_agent = MagicMock()
        mock_agent.ainvoke = AsyncMock(
            return_value={"messages": [MagicMock(content="Image analysis", tool_calls=[])]}
        )
        mock_get_agent.return_value = mock_agent

        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(
            return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=MagicMock()))
        )
        mock_db.commit = AsyncMock()
        mock_db.add = MagicMock()

        from backend.agents.coordinator import process_chat

        await process_chat(1, "Analyze this X-ray", b"\x89PNG...", "image/png", mock_db)

        agent_call_args = mock_agent.ainvoke.call_args
        messages = agent_call_args[0][0]["messages"]
        last_msg = messages[-1]
        assert isinstance(last_msg, HumanMessage)
        assert "image" in last_msg.content.lower()
        assert "image/png" in last_msg.content

    @patch("backend.agents.coordinator.save_memory", new_callable=AsyncMock)
    @patch("backend.agents.coordinator.save_insights", new_callable=AsyncMock, return_value=0)
    @patch("backend.agents.coordinator.extract_insights", new_callable=AsyncMock, return_value={})
    @patch(
        "backend.agents.coordinator.filter_response",
        new_callable=AsyncMock,
        return_value="Filtered response",
    )
    @patch("backend.agents.coordinator.get_manager_agent")
    @patch("backend.agents.coordinator.get_memory", new_callable=AsyncMock, return_value="")
    @patch("backend.agents.coordinator.save_chat_message", new_callable=AsyncMock)
    @patch("backend.agents.coordinator.load_chat_history", new_callable=AsyncMock, return_value=[])
    @patch("backend.agents.coordinator.validate", new_callable=AsyncMock, return_value=True)
    async def test_pdf_file_builds_pdf_message(
        self,
        mock_validate,
        mock_load_history,
        mock_save_chat,
        mock_get_memory,
        mock_get_agent,
        mock_filter,
        mock_extract,
        mock_save_insights,
        mock_save_memory,
    ):
        """PDF uploads should produce a message mentioning 'PDF document' and the MIME type."""
        mock_agent = MagicMock()
        mock_agent.ainvoke = AsyncMock(
            return_value={"messages": [MagicMock(content="Report analysis", tool_calls=[])]}
        )
        mock_get_agent.return_value = mock_agent

        mock_db = AsyncMock()
        mock_db.execute = AsyncMock(
            return_value=MagicMock(scalar_one_or_none=MagicMock(return_value=MagicMock()))
        )
        mock_db.commit = AsyncMock()
        mock_db.add = MagicMock()

        from backend.agents.coordinator import process_chat

        await process_chat(1, "Analyze this report", b"%PDF-1.4", "application/pdf", mock_db)

        agent_call_args = mock_agent.ainvoke.call_args
        messages = agent_call_args[0][0]["messages"]
        last_msg = messages[-1]
        assert isinstance(last_msg, HumanMessage)
        assert "PDF document" in last_msg.content
        assert "application/pdf" in last_msg.content

    @patch("backend.agents.coordinator.validate", new_callable=AsyncMock, return_value=False)
    async def test_blocked_message_returns_blocked_agent(
        self,
        mock_validate,
    ):
        """If the validator blocks the message, agent_used should be 'blocked'."""
        mock_db = AsyncMock()

        from backend.agents.coordinator import process_chat

        result = await process_chat(1, "Harmful request", None, None, mock_db)
        assert result["agent_used"] == "blocked"
        assert (
            "rephrase" in result["response"].lower()
            or "couldn't process" in result["response"].lower()
        )


# ===================================================================
# 5. _extract_tool_names helper
# ===================================================================


class TestExtractToolNamesExtended:
    """Extended tests for the _extract_tool_names helper."""

    def test_empty_list(self):
        assert _extract_tool_names([]) == []

    def test_no_tool_calls_attribute(self):
        class Msg:
            pass

        assert _extract_tool_names([Msg()]) == []

    def test_none_tool_calls(self):
        class Msg:
            tool_calls = None

        assert _extract_tool_names([Msg()]) == []

    def test_empty_tool_calls_list(self):
        class Msg:
            tool_calls = []

        assert _extract_tool_names([Msg()]) == []

    def test_single_tool_call(self):
        class Msg:
            tool_calls = [{"name": "search_medical_information"}]

        assert _extract_tool_names([Msg()]) == ["search_medical_information"]

    def test_multiple_tools_in_one_message(self):
        class Msg:
            tool_calls = [{"name": "analyze_medical_image"}, {"name": "get_patient_context"}]

        result = _extract_tool_names([Msg()])
        assert result == ["analyze_medical_image", "get_patient_context"]

    def test_deduplication_across_messages(self):
        class Msg1:
            tool_calls = [{"name": "search_medical_information"}]

        class Msg2:
            tool_calls = [{"name": "search_medical_information"}, {"name": "analyze_medical_image"}]

        result = _extract_tool_names([Msg1(), Msg2()])
        assert result == ["analyze_medical_image", "search_medical_information"]

    def test_all_four_tools(self):
        class Msg:
            tool_calls = [
                {"name": "search_medical_information"},
                {"name": "analyze_medical_image"},
                {"name": "analyze_medical_report"},
                {"name": "get_patient_context"},
            ]

        result = _extract_tool_names([Msg()])
        assert result == [
            "analyze_medical_image",
            "analyze_medical_report",
            "get_patient_context",
            "search_medical_information",
        ]

    def test_results_are_sorted(self):
        class Msg:
            tool_calls = [{"name": "get_patient_context"}, {"name": "analyze_medical_image"}]

        result = _extract_tool_names([Msg()])
        assert result == sorted(result)

    def test_mixed_messages_with_and_without_tool_calls(self):
        class MsgWithTools:
            tool_calls = [{"name": "search_medical_information"}]

        class MsgWithoutTools:
            pass

        result = _extract_tool_names([MsgWithoutTools(), MsgWithTools()])
        assert result == ["search_medical_information"]


# ===================================================================
# 6. Middleware and edge cases
# ===================================================================


class TestMiddleware:
    """Test middleware behavior on responses."""

    def test_request_id_header_present(self, client):
        with patch("backend.main.engine") as mock_engine:
            mock_conn = MagicMock()
            mock_conn.execute = AsyncMock(return_value=MagicMock())

            @asynccontextmanager
            async def fake_connect():
                yield mock_conn

            mock_engine.connect = fake_connect
            response = client.get("/health")
        assert "x-request-id" in response.headers
        # Should be a UUID-like string
        request_id = response.headers["x-request-id"]
        assert len(request_id) == 36  # UUID format: 8-4-4-4-12

    def test_cors_headers_present(self, client, mock_process_chat):
        mock_process_chat.return_value = {
            "response": "Test",
            "agent_used": "direct",
            "insights_saved": 0,
            "warning": "AI-generated. Not a diagnosis.",
        }
        response = client.options(
            "/chat",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" in response.headers
