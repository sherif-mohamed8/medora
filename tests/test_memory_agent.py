"""Tests for the memory agent (get_memory / save_memory)."""

import pytest

from backend.agents.memory_agent import get_memory, save_memory


class TestGetMemory:
    @pytest.mark.asyncio
    async def test_returns_empty_when_no_context(self, db_session, seed_user):
        result = await get_memory(seed_user.id, db_session)
        assert result == ""

    @pytest.mark.asyncio
    async def test_returns_memory_summary(self, db_session, seed_user, seed_memory):
        result = await get_memory(seed_user.id, db_session)
        assert "Type 2 diabetes" in result
        assert "personalized" in result.lower()

    @pytest.mark.asyncio
    async def test_includes_insights(self, db_session, seed_user, seed_insight):
        result = await get_memory(seed_user.id, db_session)
        assert "Type 2 diabetes" in result
        assert "confidence: high" in result.lower()


class TestSaveMemory:
    @pytest.mark.asyncio
    async def test_saves_memory_entry(self, db_session, seed_user):
        await save_memory(
            seed_user.id,
            summary="New memory entry",
            conditions=["Hypertension"],
            findings=["Elevated BP"],
            db=db_session,
        )
        result = await get_memory(seed_user.id, db_session)
        assert "New memory entry" in result

    @pytest.mark.asyncio
    async def test_updates_last_seen(self, db_session, seed_user):
        await save_memory(
            seed_user.id,
            summary="Check last_seen update",
            conditions=[],
            findings=[],
            db=db_session,
        )
        await db_session.refresh(seed_user)
        assert seed_user.last_seen is not None
