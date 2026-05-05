"""Chat route that accepts user messages and optional file uploads."""

import traceback

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.coordinator import process_chat
from backend.schemas.chat import ChatResponse
from backend.services.db import get_db

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    user_id: int = Form(...),
    message: str = Form(...),
    file: UploadFile | None = File(None),
    db: AsyncSession = Depends(get_db),
):
    """Process a chat message and optional file, returning the agent's response."""
    file_bytes = None
    file_type = None
    if file:
        file_bytes = await file.read()
        file_type = file.content_type

    try:
        result = await process_chat(user_id, message, file_bytes, file_type, db)
    except Exception as e:
        traceback.print_exc()
        return ChatResponse(
            response=f"I encountered an error processing your request. Please try again. Error: {e}",
            agent_used="error",
            insights_saved=0,
            warning="AI-generated. Not a diagnosis.",
        )

    return ChatResponse(**result)
