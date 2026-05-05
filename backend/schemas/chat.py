"""Pydantic schemas for the chat endpoint."""

from pydantic import BaseModel


class ChatRequest(BaseModel):
    """Request body for sending a chat message."""

    user_id: int
    message: str


class ChatResponse(BaseModel):
    """Response body returned after processing a chat message."""

    response: str
    agent_used: str
    insights_saved: int
    warning: str
