"""Manager agent coordinator with two-tier routing and chat history.

Tier 1 (fast path): Simple messages — greetings, thanks, acknowledgments —
get an instant direct response without calling any LLM.

Tier 2 (agent path): Medical questions go through the LangGraph manager agent
with full conversation history, which decides which specialist tools to call.
"""

import asyncio
import random

from langchain_core.messages import HumanMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.chat_history import load_chat_history, save_chat_message
from backend.agents.context import request_context
from backend.agents.guardrail import filter_response
from backend.agents.manager import get_manager_agent
from backend.agents.memory_agent import get_memory, save_memory
from backend.agents.profile_extractor import extract_insights, save_insights
from backend.agents.validator import validate
from backend.models.interaction import Interaction
from backend.models.user import User

# ── Simple message patterns (no LLM needed) ──────────────────────────────────

GREETING_PATTERNS = [
    "hi",
    "hello",
    "hey",
    "hola",
    "مرحبا",
    "اهلا",
    "السلام عليكم",
    "صباح الخير",
    "مساء الخير",
    "howdy",
    "greetings",
    "yo",
    "salaam",
    "asalamu",
    "ahlan",
]
THANKS_PATTERNS = [
    "thanks",
    "thank you",
    "شكرا",
    "شكراً",
    "جزاك الله",
    "مشكور",
    "appreciate it",
    "thx",
    "ty",
]
ACK_PATTERNS = [
    "ok",
    "okay",
    "got it",
    "understood",
    "sure",
    "نعم",
    "تمام",
    "حسنا",
    "good",
    "great",
    "nice",
    "cool",
    "right",
    "ممتاز",
]
BYE_PATTERNS = [
    "bye",
    "goodbye",
    "see you",
    "مع السلامة",
    "الله معك",
    "take care",
    "later",
]


def _classify_simple(message: str) -> str | None:
    """Return a category if the message is simple, or None if it needs the agent."""
    stripped = message.strip().lower()
    clean = stripped.rstrip("!?.،")

    if not clean:
        return "greeting"

    for pattern in GREETING_PATTERNS:
        if clean == pattern or clean.startswith(pattern + " ") or clean.startswith(pattern + ","):
            return "greeting"
    for pattern in THANKS_PATTERNS:
        if clean == pattern or clean.startswith(pattern + " ") or clean.startswith(pattern + ","):
            return "thanks"
    for pattern in ACK_PATTERNS:
        if clean == pattern:
            return "ack"
    for pattern in BYE_PATTERNS:
        if clean == pattern or clean.startswith(pattern + " "):
            return "bye"

    if len(clean) <= 10 and not any(
        kw in clean
        for kw in [
            "pain",
            "hurt",
            "sick",
            "doctor",
            "hospital",
            "medicine",
            "rash",
            "fever",
            "blood",
            "headache",
            "cough",
            "symptom",
            "ألم",
            "وجع",
            "مرض",
            "طبيب",
            "مستشفى",
            "دواء",
            "حمى",
            "صداع",
            "سعال",
            "عرض",
        ]
    ):
        return "ack"

    return None


_SIMPLE_RESPONSES = {
    "greeting": [
        "Hello! How can I help you with your health questions today?",
        "Hi there! I'm Medora — ask me anything about medical or health topics.",
        "Hey! Feel free to ask me any health or medical question.",
        "مرحباً! كيف يمكنني مساعدتك في أسئلتك الصحية اليوم؟",
    ],
    "thanks": [
        "You're welcome! Let me know if you have any more health questions.",
        "Happy to help! Feel free to ask anything else.",
        "على الرحب والسعة! لا تتردد في السؤال عن أي شيء آخر.",
    ],
    "ack": [
        "Got it! Let me know if you have any medical questions.",
        "Understood. I'm here whenever you need health information.",
    ],
    "bye": [
        "Take care! Don't hesitate to come back if you have health questions.",
        "Goodbye! Stay healthy and reach out anytime you need medical info.",
    ],
}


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
    """End-to-end processing of a single chat turn.

    Tier 1: Simple messages (greetings, thanks) get instant direct responses.
    Tier 2: Medical questions go through the LangGraph manager agent with chat history.
    """
    # 0. Ensure user exists
    existing = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if not existing:
        db.add(User(id=user_id, name=f"Patient {user_id}"))
        await db.commit()

    # 1. Validate input (prompt-injection check only)
    is_safe = await validate(message)
    if not is_safe:
        return {
            "response": "I couldn't process that request. Please try rephrasing your question.",
            "agent_used": "blocked",
            "insights_saved": 0,
            "warning": "AI-generated. Not a diagnosis.",
        }

    # 2. Fast path: simple messages don't need the agent or chat history
    simple_category = _classify_simple(message) if not file_bytes else None
    if simple_category:
        responses = _SIMPLE_RESPONSES[simple_category]
        direct_response = random.choice(responses)
        has_arabic = any("؀" <= c <= "ۿ" for c in message)
        if has_arabic:
            arabic_options = [r for r in responses if any("؀" <= c <= "ۿ" for c in r)]
            if arabic_options:
                direct_response = random.choice(arabic_options)

        interaction = Interaction(
            user_id=user_id,
            message_snippet=message[:100],
            agent_used="direct",
            response_snippet=direct_response[:100],
        )
        db.add(interaction)
        await db.commit()

        return {
            "response": direct_response,
            "agent_used": "direct",
            "insights_saved": 0,
            "warning": "",
        }

    # 3. Pre-fetch memory context for tools
    memory_context = await get_memory(user_id, db)

    # 4. Set request context for tools to access
    request_context.set(
        {
            "db": db,
            "user_id": user_id,
            "file_bytes": file_bytes,
            "file_type": file_type,
            "memory_context": memory_context,
        }
    )

    # 5. Load conversation history
    chat_history = await load_chat_history(user_id, db)

    # 6. Build the user message for the agent
    user_content = message
    if file_bytes and file_type:
        file_desc = "image" if file_type.startswith("image/") else "PDF document"
        user_content = f"{message}\n\n[User uploaded a {file_desc} file of type: {file_type}. Use the appropriate tool to analyze it.]"

    # 7. Save the user message to chat history
    await save_chat_message(user_id, "user", message, db)

    # 8. Run the manager agent with full conversation history
    messages = chat_history + [HumanMessage(content=user_content)]
    agent = get_manager_agent()
    try:
        result = await agent.ainvoke({"messages": messages})
    except Exception as e:
        return {
            "response": f"I encountered an error while processing your request. "
            f"Please try again or rephrase your question. Error: {e}",
            "agent_used": "error",
            "insights_saved": 0,
            "warning": "AI-generated. Not a diagnosis.",
        }

    raw_content = result["messages"][-1].content
    if isinstance(raw_content, str):
        agent_response = raw_content
    elif isinstance(raw_content, list):
        text_parts = []
        for part in raw_content:
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(part.get("text", ""))
            elif isinstance(part, str):
                text_parts.append(part)
        agent_response = "\n".join(text_parts).strip()
    else:
        agent_response = str(raw_content)

    # 9. Determine which tools were used
    tool_names = _extract_tool_names(result["messages"])
    agent_used = "+".join(tool_names) if tool_names else "direct"

    # 10. Guardrail
    await asyncio.sleep(2)
    safe_response = await filter_response(agent_response)

    # 11. Save assistant response to chat history
    await save_chat_message(user_id, "assistant", safe_response, db)

    # 12. Extract insights
    insights = {}
    insights_count = 0
    try:
        insights = await extract_insights(safe_response, agent_used)
        insights_count = await save_insights(user_id, insights, agent_used, db)
    except Exception:
        pass

    # 13. Save memory
    conditions = insights.get("diseases", []) if insights_count else []
    findings_list = insights.get("findings", []) if insights_count else []
    await save_memory(
        user_id,
        summary=safe_response[:500],
        conditions=[d.get("value", "") for d in conditions],
        findings=[f.get("value", "") for f in findings_list],
        db=db,
    )

    # 14. Log interaction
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
