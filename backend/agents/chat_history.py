"""Chat history persistence for multi-turn conversation context.

Loads the last N turns of user/assistant messages from the database
and returns them as LangChain message objects ready for the agent.
Saves new messages after each agent turn.
"""

from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.chat_message import ChatMessage

MAX_HISTORY_TURNS = 20


async def load_chat_history(user_id: int, db: AsyncSession) -> list:
    """Load the last MAX_HISTORY_TURNS turns of chat history as LangChain messages.

    Returns a list of HumanMessage/AIMessage objects, oldest first.
    """
    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.user_id == user_id)
        .order_by(ChatMessage.id.desc())
        .limit(MAX_HISTORY_TURNS * 2)
    )
    rows = result.scalars().all()
    rows.reverse()

    history = []
    for msg in rows:
        if msg.role == "user":
            history.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            history.append(AIMessage(content=msg.content))
    return history


async def save_chat_message(user_id: int, role: str, content: str, db: AsyncSession) -> None:
    """Persist a single chat message to the database."""
    db.add(ChatMessage(user_id=user_id, role=role, content=content))
