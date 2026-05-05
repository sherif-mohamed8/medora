"""Profile routes that expose user medical profiles, memory, interactions, and insights."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from backend.schemas.profile import ProfileResponse
from backend.services.db import get_db
from backend.services.profile_service import (
    get_full_profile,
    get_insights,
    get_interactions,
    get_memory_entries,
)

router = APIRouter(prefix="/users", tags=["profile"])


@router.get("/{user_id}/profile", response_model=ProfileResponse)
async def profile(user_id: int, db: AsyncSession = Depends(get_db)):
    """Return the full medical profile for a given user."""
    data = await get_full_profile(user_id, db)
    if not data:
        raise HTTPException(status_code=404, detail="User not found")
    return data


@router.get("/{user_id}/profile/memory")
async def memory(user_id: int, db: AsyncSession = Depends(get_db)):
    """Return all medical memory entries for a given user."""
    entries = await get_memory_entries(user_id, db)
    return entries


@router.get("/{user_id}/profile/interactions")
async def interactions(user_id: int, db: AsyncSession = Depends(get_db)):
    """Return recent chat interactions for a given user."""
    result = await get_interactions(user_id, db)
    return result


@router.get("/{user_id}/profile/insights")
async def insights(user_id: int, db: AsyncSession = Depends(get_db)):
    """Return all extracted medical insights for a given user, grouped by category."""
    data = await get_insights(user_id, db)
    return data
