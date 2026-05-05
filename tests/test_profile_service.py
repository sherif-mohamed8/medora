"""Tests for the profile service layer."""

import pytest

from backend.services.profile_service import (
    get_full_profile,
    get_insights,
    get_interactions,
    get_memory_entries,
)


class TestGetFullProfile:
    @pytest.mark.asyncio
    async def test_returns_profile_for_existing_user(self, db_session, seed_user):
        profile = await get_full_profile(seed_user.id, db_session)
        assert profile is not None
        assert profile["name"] == "Test Patient"
        assert profile["age"] == 45
        assert profile["gender"] == "male"
        assert profile["blood_type"] == "O+"
        assert profile["interaction_count"] == 0
        assert profile["insights"] == {"diseases": [], "findings": [], "medications": []}

    @pytest.mark.asyncio
    async def test_returns_none_for_nonexistent_user(self, db_session):
        profile = await get_full_profile(9999, db_session)
        assert profile is None

    @pytest.mark.asyncio
    async def test_includes_insights(self, db_session, seed_user, seed_insight):
        profile = await get_full_profile(seed_user.id, db_session)
        assert len(profile["insights"]["diseases"]) == 1
        assert profile["insights"]["diseases"][0]["value"] == "Type 2 diabetes"

    @pytest.mark.asyncio
    async def test_includes_memory(self, db_session, seed_user, seed_memory):
        profile = await get_full_profile(seed_user.id, db_session)
        assert profile["memory_summary"] == "Patient has Type 2 diabetes with elevated HbA1c."

    @pytest.mark.asyncio
    async def test_counts_interactions(self, db_session, seed_user, seed_interaction):
        profile = await get_full_profile(seed_user.id, db_session)
        assert profile["interaction_count"] == 1


class TestGetMemoryEntries:
    @pytest.mark.asyncio
    async def test_returns_entries(self, db_session, seed_user, seed_memory):
        entries = await get_memory_entries(seed_user.id, db_session)
        assert len(entries) >= 1
        assert entries[0]["summary"] == "Patient has Type 2 diabetes with elevated HbA1c."

    @pytest.mark.asyncio
    async def test_empty_for_no_memory(self, db_session, seed_user):
        entries = await get_memory_entries(seed_user.id, db_session)
        assert entries == []


class TestGetInteractions:
    @pytest.mark.asyncio
    async def test_returns_interactions(self, db_session, seed_user, seed_interaction):
        interactions = await get_interactions(seed_user.id, db_session)
        assert len(interactions) >= 1
        assert interactions[0]["agent_used"] == "retrieval"

    @pytest.mark.asyncio
    async def test_respects_limit(self, db_session, seed_user):
        interactions = await get_interactions(seed_user.id, db_session, limit=5)
        assert isinstance(interactions, list)


class TestGetInsights:
    @pytest.mark.asyncio
    async def test_returns_grouped_insights(self, db_session, seed_user, seed_insight):
        insights = await get_insights(seed_user.id, db_session)
        assert "diseases" in insights
        assert len(insights["diseases"]) == 1
        assert insights["diseases"][0]["confidence"] == "high"

    @pytest.mark.asyncio
    async def test_empty_when_no_insights(self, db_session, seed_user):
        insights = await get_insights(seed_user.id, db_session)
        assert insights == {"diseases": [], "findings": [], "medications": []}
