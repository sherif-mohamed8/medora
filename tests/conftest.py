"""Shared fixtures for the Medical AI Assistant test suite."""

from collections.abc import AsyncGenerator

import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from backend.models.interaction import Interaction
from backend.models.memory import MedicalMemory
from backend.models.profile_insight import ProfileInsight
from backend.models.user import User

TEST_DATABASE_URL = "postgresql+asyncpg://postgres:secret@localhost:5432/medical_ai_test"


@pytest_asyncio.fixture
async def test_engine():
    """Create a fresh engine for each test to avoid event-loop conflicts."""
    engine = create_async_engine(
        TEST_DATABASE_URL,
        echo=False,
        pool_size=2,
        max_overflow=0,
    )
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(test_engine) -> AsyncGenerator[AsyncSession, None]:
    session_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with session_factory() as session:
        yield session


@pytest_asyncio.fixture
async def seed_user(db_session: AsyncSession) -> User:
    user = User(name="Test Patient", age=45, gender="male", blood_type="O+")
    db_session.add(user)
    await db_session.commit()
    await db_session.refresh(user)
    return user


@pytest_asyncio.fixture
async def seed_interaction(db_session: AsyncSession, seed_user: User) -> Interaction:
    interaction = Interaction(
        user_id=seed_user.id,
        message_snippet="What is diabetes?",
        agent_used="retrieval",
        response_snippet="Diabetes is a metabolic condition...",
    )
    db_session.add(interaction)
    await db_session.commit()
    await db_session.refresh(interaction)
    return interaction


@pytest_asyncio.fixture
async def seed_insight(db_session: AsyncSession, seed_user: User) -> ProfileInsight:
    insight = ProfileInsight(
        user_id=seed_user.id,
        category="disease",
        value="Type 2 diabetes",
        detail="HbA1c 8.2%",
        source="report",
        confidence="high",
    )
    db_session.add(insight)
    await db_session.commit()
    await db_session.refresh(insight)
    return insight


@pytest_asyncio.fixture
async def seed_memory(db_session: AsyncSession, seed_user: User) -> MedicalMemory:
    memory = MedicalMemory(
        user_id=seed_user.id,
        summary="Patient has Type 2 diabetes with elevated HbA1c.",
        conditions=["Type 2 diabetes"],
        findings=["Elevated HbA1c"],
    )
    db_session.add(memory)
    await db_session.commit()
    await db_session.refresh(memory)
    return memory
