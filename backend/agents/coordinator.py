"""Manager agent coordinator that routes via LangGraph ReAct agent.

Validates input, runs the manager agent (which decides which tools
to call based on the user's message content), applies guardrails,
extracts insights, and persists the interaction.
"""

import asyncio

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.context import request_context
from backend.agents.guardrail import filter_response
from backend.agents.manager import get_manager_agent
from backend.agents.memory_agent import get_memory, save_memory
from backend.agents.profile_extractor import extract_insights, save_insights
from backend.agents.validator import validate
from backend.models.interaction import Interaction
from backend.models.user import User


def _extract_tool_names(messages: list) -> list[str]:
    """Extract unique tool names from the agent's message history."""
    names = set()
    for msg in messages:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                names.add(tc["name"])
    return sorted(names)


async def process_chat(
    user_id: int,
    message: str,
    file_bytes: bytes | None,
    file_type: str | None,
    db: AsyncSession,
) -> dict:
    """End-to-end processing of a single chat turn via the manager agent.

    Args:
        user_id: ID of the user making the request.
        message: The user's text message.
        file_bytes: Raw bytes of the uploaded file, or None.
        file_type: MIME type of the uploaded file, or None.
        db: Async database session.

    Returns:
        A dict with keys: response, agent_used, insights_saved, warning.
    """
    # 0. Ensure user exists
    existing = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if not existing:
        db.add(User(id=user_id, name=f"Patient {user_id}"))
        await db.commit()

    # 1. Validate input
    is_safe = await validate(message)
    if not is_safe:
        return {
            "response": "I'm only able to help with medical and health-related questions. Could you rephrase your question so I can assist you better?",
            "agent_used": "blocked",
            "insights_saved": 0,
            "warning": "AI-generated. Not a diagnosis.",
        }

    # 2. Pre-fetch memory context for tools
    memory_context = await get_memory(user_id, db)

    # 3. Set request context for tools to access
    request_context.set(
        {
            "db": db,
            "user_id": user_id,
            "file_bytes": file_bytes,
            "file_type": file_type,
            "memory_context": memory_context,
        }
    )

    # 4. Build the user message for the agent
    user_content = message
    if file_bytes and file_type:
        file_desc = "image" if file_type.startswith("image/") else "PDF document"
        user_content = f"{message}\n\n[User uploaded a {file_desc} file of type: {file_type}. Use the appropriate tool to analyze it.]"

    # 5. Run the manager agent
    agent = get_manager_agent()
    try:
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": user_content}]},
        )
    except Exception as e:
        return {
            "response": f"I encountered an error while processing your request. "
            f"Please try again or rephrase your question. Error: {e}",
            "agent_used": "error",
            "insights_saved": 0,
            "warning": "AI-generated. Not a diagnosis.",
        }

    raw_content = result["messages"][-1].content
    # LangGraph content can be a string or a list of content blocks
    # (e.g. when Gemini returns thinking + text, content is a list of dicts)
    if isinstance(raw_content, str):
        agent_response = raw_content
    elif isinstance(raw_content, list):
        # Extract text from content blocks, skip thinking/other parts
        text_parts = []
        for part in raw_content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(part.get("text", ""))
            elif isinstance(part, str):
                text_parts.append(part)
        agent_response = "\n".join(text_parts).strip()
    else:
        agent_response = str(raw_content)

    # 6. Determine which tools were used
    tool_names = _extract_tool_names(result["messages"])
    agent_used = "+".join(tool_names) if tool_names else "direct"

    # 7. Guardrail
    await asyncio.sleep(2)
    safe_response = await filter_response(agent_response)

    # 8. Extract insights
    insights = {}
    insights_count = 0
    try:
        insights = await extract_insights(safe_response, agent_used)
        insights_count = await save_insights(user_id, insights, agent_used, db)
    except Exception:
        pass

    # 9. Save memory
    conditions = insights.get("diseases", []) if insights_count else []
    findings_list = insights.get("findings", []) if insights_count else []
    await save_memory(
        user_id,
        summary=safe_response[:500],
        conditions=[d.get("value", "") for d in conditions],
        findings=[f.get("value", "") for f in findings_list],
        db=db,
    )

    # 10. Log interaction
    interaction = Interaction(
        user_id=user_id,
        message_snippet=message[:100],
        agent_used=agent_used,
        response_snippet=safe_response[:100],
    )
    db.add(interaction)
    await db.commit()

    return {
        "response": safe_response,
        "agent_used": agent_used,
        "insights_saved": insights_count,
        "warning": "AI-generated. Not a diagnosis.",
    }
