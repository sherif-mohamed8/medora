"""Tests for SQLAlchemy ORM models."""

import uuid

import pytest

from backend.models.interaction import Interaction
from backend.models.memory import MedicalMemory
from backend.models.profile_insight import ProfileInsight
from backend.models.user import User


def _unique_name() -> str:
    return f"Test_{uuid.uuid4().hex[:8]}"


class TestUserModel:
    @pytest.mark.asyncio
    async def test_create_user(self, db_session):
        name = _unique_name()
        user = User(name=name, age=30, gender="female", blood_type="A-")
        db_session.add(user)
        await db_session.commit()
        await db_session.refresh(user)

        assert user.name == name
        assert user.age == 30
        assert user.gender == "female"
        assert user.blood_type == "A-"
        assert user.created_at is not None

    @pytest.mark.asyncio
    async def test_user_minimal_fields(self, db_session):
        name = _unique_name()
        user = User(name=name)
        db_session.add(user)
        await db_session.commit()
        await db_session.refresh(user)

        assert user.age is None
        assert user.gender is None
        assert user.blood_type is None

    @pytest.mark.asyncio
    async def test_user_last_seen_auto_set(self, seed_user):
        assert seed_user.last_seen is not None


class TestInteractionModel:
    @pytest.mark.asyncio
    async def test_create_interaction(self, db_session, seed_user):
        interaction = Interaction(
            user_id=seed_user.id,
            message_snippet="Hello doctor",
            agent_used="retrieval",
            response_snippet="Hi there",
        )
        db_session.add(interaction)
        await db_session.commit()
        await db_session.refresh(interaction)

        assert interaction.message_snippet == "Hello doctor"
        assert interaction.agent_used == "retrieval"
        assert interaction.timestamp is not None


class TestMedicalMemoryModel:
    @pytest.mark.asyncio
    async def test_create_memory(self, db_session, seed_user):
        memory = MedicalMemory(
            user_id=seed_user.id,
            summary="Test summary",
            conditions=["diabetes"],
            findings=["elevated glucose"],
        )
        db_session.add(memory)
        await db_session.commit()
        await db_session.refresh(memory)

        assert memory.summary == "Test summary"
        assert memory.conditions == ["diabetes"]
        assert memory.findings == ["elevated glucose"]

    @pytest.mark.asyncio
    async def test_memory_defaults(self, db_session, seed_user):
        memory = MedicalMemory(user_id=seed_user.id)
        db_session.add(memory)
        await db_session.commit()
        await db_session.refresh(memory)

        assert memory.conditions == []
        assert memory.findings == []


class TestProfileInsightModel:
    @pytest.mark.asyncio
    async def test_create_insight(self, db_session, seed_user):
        value = f"Hypertension_{uuid.uuid4().hex[:6]}"
        insight = ProfileInsight(
            user_id=seed_user.id,
            category="disease",
            value=value,
            detail="BP 160/100 mmHg",
            source="chat",
            confidence="medium",
        )
        db_session.add(insight)
        await db_session.commit()
        await db_session.refresh(insight)

        assert insight.category == "disease"
        assert insight.detail == "BP 160/100 mmHg"
        assert insight.source == "chat"
        assert insight.confidence == "medium"
        assert insight.created_at is not None
