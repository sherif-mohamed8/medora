"""Extracts and persists medical profile insights from agent output.

Uses context-engineered prompts with strict extraction rules, explicit
confidence grading, and a structured JSON schema to reliably extract
diseases, findings, and medications from medical AI responses.
"""

import json

from sqlalchemy.ext.asyncio import AsyncSession

from backend.models.profile_insight import ProfileInsight
from backend.services.gemini import make_content, make_text_part, stream_text

EXTRACTION_PROMPT = """## Role
You are a medical data extractor. Your job is to read AI-generated medical analysis text and extract ONLY the explicitly stated medical facts into structured JSON data.

## Extraction Rules — follow these strictly
1. **Extract ONLY what is explicitly stated** — do NOT infer, deduce, or guess
2. **Do NOT extract** any of the following:
   - The AI disclaimer text
   - General educational information not specific to this patient
   - Recommendations to "consult a doctor" (these are not medical findings)
   - Duplicate or redundant entries
3. **Confidence grading**:
   - "high" — the text explicitly names the condition/finding/medication (e.g., "HbA1c of 8.2% indicates Type 2 diabetes")
   - "medium" — the text suggests it with uncertainty language (e.g., "may indicate hypertension", "could suggest anemia")
   - "low" — the text mentions it only as a possibility among others (e.g., "could be related to several conditions including...")
4. **Detail field** — include the specific value or context (e.g., "HbA1c 8.2%", "BP 160/100 mmHg", "Listed in discharge summary")
5. **If nothing is found** — return empty lists, do NOT fabricate entries

## Category Definitions
- **diseases**: Named conditions, diagnoses, or diseases (e.g., "Type 2 diabetes", "hypertension")
- **findings**: Observable clinical findings, lab abnormalities, or symptoms (e.g., "elevated LDL", "glucose 180 mg/dL", "febrile")
- **medications**: Named drugs or supplements mentioned (e.g., "metformin", "lisinopril 10mg")

## Output Format
Return ONLY valid JSON matching this exact schema, with no other text, no markdown fences, and no commentary:

{
  "diseases": [
    {"value": "disease name", "detail": "specific evidence or value", "confidence": "high"}
  ],
  "findings": [
    {"value": "finding name", "detail": "specific evidence or value", "confidence": "high"}
  ],
  "medications": [
    {"value": "medication name", "detail": "dosage or context if mentioned", "confidence": "high"}
  ]
}

## Analysis Output to Process:
{agent_output}"""


def parse_json_response(text: str) -> dict:
    """Strip markdown fences and parse a JSON string into a dict."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())


async def extract_insights(agent_output: str, source: str) -> dict:
    """Send agent output to Gemini and return extracted structured insights."""
    prompt = EXTRACTION_PROMPT.format(agent_output=agent_output)
    contents = make_content([make_text_part(prompt)])
    raw = stream_text(contents, system_prompt=None)
    return parse_json_response(raw)


async def save_insights(user_id: int, insights: dict, source: str, db: AsyncSession) -> int:
    """Persist extracted insights to the database and return the count saved."""
    count = 0
    for category in ("diseases", "findings", "medications"):
        for item in insights.get(category, []):
            insight = ProfileInsight(
                user_id=user_id,
                category=category.rstrip("s"),
                value=item.get("value", ""),
                detail=item.get("detail"),
                source=source,
                confidence=item.get("confidence"),
            )
            db.add(insight)
            count += 1
    await db.commit()
    return count
