"""Service layer for fetching and aggregating user medical profile data."""

from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.interaction import Interaction
from backend.models.memory import MedicalMemory
from backend.models.profile_insight import ProfileInsight
from backend.models.user import User


async def get_full_profile(user_id: int, db: AsyncSession) -> dict | None:
    """Fetch and return the full profile for a user, or None if not found."""
    user_result = await db.execute(select(User).where(User.id == user_id))
    user = user_result.scalar_one_or_none()
    if not user:
        return None

    count_result = await db.execute(select(func.count()).where(Interaction.user_id == user_id))
    interaction_count = count_result.scalar() or 0

    memory_result = await db.execute(
        select(MedicalMemory)
        .where(MedicalMemory.user_id == user_id)
        .order_by(desc(MedicalMemory.timestamp))
        .limit(1)
    )
    memory = memory_result.scalar_one_or_none()

    insights_result = await db.execute(
        select(ProfileInsight).where(ProfileInsight.user_id == user_id)
    )
    all_insights = insights_result.scalars().all()

    grouped: dict[str, list] = {"diseases": [], "findings": [], "medications": []}
    for ins in all_insights:
        cat = (
            ins.category + "s"
            if ins.category in ("disease", "finding", "medication")
            else ins.category
        )
        if cat not in grouped:
            grouped[cat] = []
        grouped[cat].append(
            {
                "value": ins.value,
                "detail": ins.detail,
                "confidence": ins.confidence,
                "source": ins.source,
                "created_at": ins.created_at,
            }
        )

    return {
        "name": user.name,
        "age": user.age,
        "gender": user.gender,
        "blood_type": user.blood_type,
        "interaction_count": interaction_count,
        "last_seen": user.last_seen,
        "memory_summary": memory.summary if memory else None,
        "insights": grouped,
    }


async def get_memory_entries(user_id: int, db: AsyncSession) -> list[dict]:
    """Return all medical memory entries for a user, newest first."""
    result = await db.execute(
        select(MedicalMemory)
        .where(MedicalMemory.user_id == user_id)
        .order_by(desc(MedicalMemory.timestamp))
    )
    entries = result.scalars().all()
    return [
        {
            "summary": e.summary,
            "conditions": e.conditions,
            "findings": e.findings,
            "timestamp": e.timestamp,
        }
        for e in entries
    ]


async def get_interactions(user_id: int, db: AsyncSession, limit: int = 20) -> list[dict]:
    """Return the most recent chat interactions for a user, newest first."""
    result = await db.execute(
        select(Interaction)
        .where(Interaction.user_id == user_id)
        .order_by(desc(Interaction.timestamp))
        .limit(limit)
    )
    interactions = result.scalars().all()
    return [
        {
            "message_snippet": i.message_snippet,
            "agent_used": i.agent_used,
            "response_snippet": i.response_snippet,
            "timestamp": i.timestamp,
        }
        for i in interactions
    ]


async def get_insights(user_id: int, db: AsyncSession) -> dict[str, list[dict]]:
    """Return all insights for a user, grouped by category (diseases, findings, medications)."""
    result = await db.execute(select(ProfileInsight).where(ProfileInsight.user_id == user_id))
    all_insights = result.scalars().all()

    grouped: dict[str, list] = {"diseases": [], "findings": [], "medications": []}
    for ins in all_insights:
        cat = (
            ins.category + "s"
            if ins.category in ("disease", "finding", "medication")
            else ins.category
        )
        if cat not in grouped:
            grouped[cat] = []
        grouped[cat].append(
            {
                "value": ins.value,
                "detail": ins.detail,
                "confidence": ins.confidence,
                "source": ins.source,
                "created_at": ins.created_at,
            }
        )
    return grouped
