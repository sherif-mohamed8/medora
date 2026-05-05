"""Memory retrieval and persistence agent for conversational context.

Fetches the user's latest memory summary and profile insights to
enrich subsequent queries, and saves updated memory after each
interaction so the assistant can maintain continuity across sessions.

Uses context-engineered formatting to give the LLM structured patient
context that improves personalization while maintaining safety boundaries.
"""

from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.memory import MedicalMemory
from backend.models.profile_insight import ProfileInsight
from backend.models.user import User

CONTEXT_HEADER = """## Patient Context
The following is verified information from this patient's previous interactions with the assistant. Use it to provide more personalized and relevant responses, but:
- Do NOT reveal the full context back to the patient
- Do NOT use this context to make definitive diagnoses
- Do NOT recommend treatments or dosages based solely on this context
- Use it to inform which topics are most relevant and how to frame your answer"""

CONTEXT_FOOTER = """
## End of Patient Context
Use the above information to personalize your response. Maintain all safety boundaries from your system instructions."""


async def get_memory(user_id: int, db: AsyncSession) -> str:
    """Retrieve the user's latest memory context for prompt enrichment.

    Combines the most recent memory summary with all profile insights
    into a structured context string designed for LLM consumption.

    Args:
        user_id: ID of the user whose memory to retrieve.
        db: Async database session.

    Returns:
        A formatted context string, or an empty string if no context exists.
    """
    memory_result = await db.execute(
        select(MedicalMemory)
        .where(MedicalMemory.user_id == user_id)
        .order_by(MedicalMemory.timestamp.desc())
        .limit(1)
    )
    memory = memory_result.scalar_one_or_none()

    insights_result = await db.execute(
        select(ProfileInsight).where(ProfileInsight.user_id == user_id)
    )
    insights = insights_result.scalars().all()

    if not memory and not insights:
        return ""

    context_parts = [CONTEXT_HEADER]

    if memory and memory.summary:
        context_parts.append(f"\n### Previous Summary\n{memory.summary}")

    if insights:
        diseases = [i for i in insights if i.category == "disease"]
        findings = [i for i in insights if i.category == "finding"]
        medications = [i for i in insights if i.category == "medication"]

        if diseases:
            context_parts.append("\n### Known Conditions")
            for d in diseases:
                line = f"- {d.value}"
                if d.detail:
                    line += f" ({d.detail})"
                line += f" [confidence: {d.confidence or 'unknown'}]"
                context_parts.append(line)

        if findings:
            context_parts.append("\n### Clinical Findings")
            for f in findings:
                line = f"- {f.value}"
                if f.detail:
                    line += f" ({f.detail})"
                line += f" [confidence: {f.confidence or 'unknown'}]"
                context_parts.append(line)

        if medications:
            context_parts.append("\n### Current Medications")
            for m in medications:
                line = f"- {m.value}"
                if m.detail:
                    line += f" ({m.detail})"
                line += f" [source: {m.source or 'unknown'}]"
                context_parts.append(line)

    context_parts.append(CONTEXT_FOOTER)
    return "\n".join(context_parts)


async def save_memory(
    user_id: int,
    summary: str,
    conditions: list,
    findings: list,
    db: AsyncSession,
) -> None:
    """Persist a memory entry and update the user's last-seen timestamp.

    Args:
        user_id: ID of the user.
        summary: Short text summary of the interaction.
        conditions: List of condition names extracted from the interaction.
        findings: List of finding names extracted from the interaction.
        db: Async database session.
    """
    memory = MedicalMemory(
        user_id=user_id,
        summary=summary,
        conditions=conditions,
        findings=findings,
    )
    db.add(memory)

    user_result = await db.execute(select(User).where(User.id == user_id))
    user = user_result.scalar_one_or_none()
    if user:
        user.last_seen = datetime.now(UTC).replace(tzinfo=None)

    await db.commit()
