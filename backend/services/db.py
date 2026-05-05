"""Database engine, session factory, and base model for the Medical AI Assistant.

Initializes the async SQLAlchemy engine from the centralized config,
provides a session dependency for FastAPI, and declares the declarative
base class used by all ORM models.
"""

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from backend.config import DATABASE_URL

engine = create_async_engine(DATABASE_URL, echo=False)
async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    """SQLAlchemy declarative base shared by all ORM models."""

    pass


async def get_db():
    """Yield an async database session for use as a FastAPI dependency.

    Yields:
        AsyncSession: A scoped database session that is automatically
            closed after the request finishes.
    """
    async with async_session() as session:
        yield session
