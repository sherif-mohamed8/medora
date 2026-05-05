"""Pydantic schemas for the profile endpoint."""

from datetime import datetime

from pydantic import BaseModel


class InsightEntry(BaseModel):
    """A single extracted medical insight with metadata."""

    value: str
    detail: str | None
    confidence: str | None
    source: str | None
    created_at: datetime | None


class ProfileResponse(BaseModel):
    """Full user profile including demographics, interaction stats, and insights."""

    name: str
    age: int | None
    gender: str | None
    blood_type: str | None
    interaction_count: int
    last_seen: datetime | None
    memory_summary: str | None
    insights: dict[str, list[InsightEntry]]
