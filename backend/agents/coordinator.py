"""Chat orchestration agent that routes messages to specialist agents.

Validates input, retrieves memory context, dispatches to the appropriate
specialist (image, report, or retrieval), extracts profile insights,
applies guardrails, and persists the interaction.
"""

import time

from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.guardrail import filter_response
from backend.models.user import User
from backend.agents.image_agent import analyze_image
from backend.agents.memory_agent import get_memory, save_memory
from backend.agents.profile_extractor import extract_insights, save_insights
from backend.agents.report_agent import analyze_report
from backend.agents.retrieval_agent import search_and_answer
from backend.agents.validator import validate
from backend.models.interaction import Interaction


def detect_agent(file_type: str | None, message: str) -> str:
    """Determine which specialist agent should handle the request.

    Args:
        file_type: MIME type of the uploaded file, or None.
        message: The user's text message.

    Returns:
        One of "image", "report", or "retrieval".
    """
    if file_type and file_type.startswith("image/"):
        return "image"
    if file_type and file_type == "application/pdf":
        return "report"
    return "retrieval"


async def process_chat(
    user_id: int,
    message: str,
    file_bytes: bytes | None,
    file_type: str | None,
    db: AsyncSession,
) -> dict:
    """End-to-end processing of a single chat turn.

    Validates the message, retrieves memory context, routes to the
    appropriate specialist agent, extracts insights, applies safety
    guardrails, persists memory, and logs the interaction.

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
    from sqlalchemy import select

    existing = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if not existing:
        db.add(User(id=user_id, name=f"Patient {user_id}"))
        await db.commit()

    # 1. Validate
    is_safe = await validate(message)
    if not is_safe:
        return {
            "response": "Sorry, I cannot process this request. Please rephrase your medical question.",
            "agent_used": "blocked",
            "insights_saved": 0,
            "warning": "AI-generated. Not a diagnosis.",
        }

    # 2. Get memory context
    memory_context = await get_memory(user_id, db)

    # 3. Detect intent and route
    agent_name = detect_agent(file_type, message)

    # Rate limit: 2s between Gemini calls (free tier)
    time.sleep(2)

    # 4. Run specialist agent
    if agent_name == "image" and file_bytes:
        agent_response = await analyze_image(file_bytes, message, file_type)
        source = "image"
    elif agent_name == "report" and file_bytes:
        agent_response = await analyze_report(file_bytes, message)
        source = "report"
    else:
        # Inject memory context into retrieval queries
        enriched_message = message
        if memory_context:
            enriched_message = f"{memory_context}\n\n## Current Question\n{message}"
        agent_response = await search_and_answer(enriched_message)
        source = "chat"

    # 5. Extract insights (fire-and-forget style, but we await for consistency)
    time.sleep(2)
    insights = {}
    insights_count = 0
    try:
        insights = await extract_insights(agent_response, source)
        insights_count = await save_insights(user_id, insights, source, db)
    except Exception:
        pass  # Non-critical — don't block the response

    # 6. Guardrail
    time.sleep(2)
    safe_response = await filter_response(agent_response)

    # 7. Save memory
    conditions = insights.get("diseases", []) if insights_count else []
    findings_list = insights.get("findings", []) if insights_count else []
    await save_memory(
        user_id,
        summary=safe_response[:500],
        conditions=[d.get("value", "") for d in conditions],
        findings=[f.get("value", "") for f in findings_list],
        db=db,
    )

    # 8. Log interaction
    interaction = Interaction(
        user_id=user_id,
        message_snippet=message[:100],
        agent_used=agent_name,
        response_snippet=safe_response[:100],
    )
    db.add(interaction)
    await db.commit()

    return {
        "response": safe_response,
        "agent_used": agent_name,
        "insights_saved": insights_count,
        "warning": "AI-generated. Not a diagnosis.",
    }
