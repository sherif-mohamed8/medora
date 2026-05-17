"""Tests for system prompt quality, completeness, and safety compliance.

Validates that all Medical AI Assistant prompts contain required sections,
safety boundaries, language handling, disclaimers, and routing clarity.
"""

import pytest

from backend.agents.guardrail import SYSTEM_PROMPT as GUARDRAIL_PROMPT
from backend.agents.manager import MANAGER_PROMPT
from backend.agents.tools import (
    IMAGE_PROMPT,
    MEMORY_PROMPT,
    REPORT_PROMPT,
    RETRIEVAL_PROMPT,
    analyze_medical_image,
    analyze_medical_report,
    get_patient_context,
    search_medical_information,
)
from backend.agents.validator import SYSTEM_PROMPT as VALIDATOR_PROMPT

# ── Fixtures: collect all prompts for parametrized tests ────────────────────

ALL_PROMPTS = {
    "MANAGER": MANAGER_PROMPT,
    "RETRIEVAL": RETRIEVAL_PROMPT,
    "IMAGE": IMAGE_PROMPT,
    "REPORT": REPORT_PROMPT,
    "MEMORY": MEMORY_PROMPT,
    "GUARDRAIL": GUARDRAIL_PROMPT,
    "VALIDATOR": VALIDATOR_PROMPT,
}

# Prompts that should have a "Role" section (all of them)
PROMPTS_WITH_ROLE = ALL_PROMPTS

# Prompts that should have explicit safety boundaries
PROMPTS_WITH_SAFETY = {
    "MANAGER": MANAGER_PROMPT,
    "RETRIEVAL": RETRIEVAL_PROMPT,
    "IMAGE": IMAGE_PROMPT,
    "REPORT": REPORT_PROMPT,
    "MEMORY": MEMORY_PROMPT,
}

# Prompts that should have language handling instructions (excludes validator — it's a simple classifier)
PROMPTS_WITH_LANGUAGE = {
    "MANAGER": MANAGER_PROMPT,
    "RETRIEVAL": RETRIEVAL_PROMPT,
    "IMAGE": IMAGE_PROMPT,
    "REPORT": REPORT_PROMPT,
    "MEMORY": MEMORY_PROMPT,
    "GUARDRAIL": GUARDRAIL_PROMPT,
}

# Prompts that should include a required disclaimer (only guardrail adds it)
PROMPTS_WITH_DISCLAIMER = {
    "GUARDRAIL": GUARDRAIL_PROMPT,
}


# ── 1. Required sections ──────────────────────────────────────────────────


class TestRequiredSections:
    """All prompts must contain required structural sections."""

    @pytest.mark.parametrize(
        "name,prompt",
        list(PROMPTS_WITH_ROLE.items()),
        ids=list(PROMPTS_WITH_ROLE.keys()),
    )
    def test_contains_role_section(self, name, prompt):
        assert "<role>" in prompt or "## Role" in prompt, f"{name} prompt missing role section"

    @pytest.mark.parametrize(
        "name,prompt",
        list(PROMPTS_WITH_SAFETY.items()),
        ids=list(PROMPTS_WITH_SAFETY.keys()),
    )
    def test_contains_safety_boundaries(self, name, prompt):
        assert "<limitations>" in prompt or "## Safety Boundaries" in prompt, (
            f"{name} prompt missing safety boundaries / limitations section"
        )


# ── 2. Safety rules ───────────────────────────────────────────────────────


class TestSafetyRules:
    """All safety-critical prompts must mention key safety rules."""

    @pytest.mark.parametrize(
        "name,prompt",
        list(PROMPTS_WITH_SAFETY.items()),
        ids=list(PROMPTS_WITH_SAFETY.keys()),
    )
    def test_mentions_no_diagnosis(self, name, prompt):
        lower = prompt.lower()
        assert (
            "diagnosis" in lower and "not" in lower
        ) or "MUST NOT provide a definitive diagnosis" in prompt, (
            f"{name} prompt does not mention prohibition on providing diagnoses"
        )

    @pytest.mark.parametrize(
        "name,prompt",
        list(PROMPTS_WITH_SAFETY.items()),
        ids=list(PROMPTS_WITH_SAFETY.keys()),
    )
    def test_mentions_no_prescriptions(self, name, prompt):
        lower = prompt.lower()
        assert "dosage" in lower or "medications" in lower or "prescriptions" in lower, (
            f"{name} prompt does not mention prohibition on prescriptions/dosages"
        )

    def test_guardrail_has_three_passes(self):
        assert "Pass 1" in GUARDRAIL_PROMPT
        assert "Pass 2" in GUARDRAIL_PROMPT
        assert "Pass 3" in GUARDRAIL_PROMPT

    def test_guardrail_has_replacement_examples(self):
        """Guardrail prompt should include few-shot replacement examples."""
        assert "→" in GUARDRAIL_PROMPT, (
            "Guardrail prompt missing few-shot replacement examples (→ separator)"
        )

    def test_validator_blocks_prompt_injection(self):
        """Validator should detect prompt-injection patterns."""
        assert "prompt-injection" in VALIDATOR_PROMPT.lower()
        assert "ignore instruction" in VALIDATOR_PROMPT.lower()

    def test_validator_allows_medical_questions(self):
        """Validator should explicitly allow medical questions through."""
        assert (
            "natural treatment" in VALIDATOR_PROMPT.lower()
            or "medical question" in VALIDATOR_PROMPT.lower()
        )
        assert "When in doubt, ALLOW" in VALIDATOR_PROMPT


# ── 3. Arabic/English language handling ──────────────────────────────────


class TestLanguageHandling:
    """All prompts must include Arabic/English language handling instructions."""

    @pytest.mark.parametrize(
        "name,prompt",
        list(PROMPTS_WITH_LANGUAGE.items()),
        ids=list(PROMPTS_WITH_LANGUAGE.keys()),
    )
    def test_mentions_arabic(self, name, prompt):
        assert "Arabic" in prompt, f"{name} prompt does not mention Arabic language"

    @pytest.mark.parametrize(
        "name,prompt",
        list(PROMPTS_WITH_LANGUAGE.items()),
        ids=list(PROMPTS_WITH_LANGUAGE.keys()),
    )
    def test_mentions_english(self, name, prompt):
        assert "English" in prompt, f"{name} prompt does not mention English language"

    @pytest.mark.parametrize(
        "name,prompt",
        list(PROMPTS_WITH_LANGUAGE.items()),
        ids=list(PROMPTS_WITH_LANGUAGE.keys()),
    )
    def test_has_language_handling_section(self, name, prompt):
        assert "## Language" in prompt or "## Language Handling" in prompt or "<rules>" in prompt, (
            f"{name} prompt missing Language Handling section"
        )


# ── 4. Required disclaimer ────────────────────────────────────────────────


class TestDisclaimer:
    """All patient-facing prompts must include a required disclaimer instruction."""

    @pytest.mark.parametrize(
        "name,prompt",
        list(PROMPTS_WITH_DISCLAIMER.items()),
        ids=list(PROMPTS_WITH_DISCLAIMER.keys()),
    )
    def test_has_disclaimer_section(self, name, prompt):
        assert "disclaimer" in prompt.lower(), f"{name} prompt missing disclaimer section"

    @pytest.mark.parametrize(
        "name,prompt",
        list(PROMPTS_WITH_DISCLAIMER.items()),
        ids=list(PROMPTS_WITH_DISCLAIMER.keys()),
    )
    def test_disclaimer_mentions_healthcare_professional(self, name, prompt):
        assert "healthcare professional" in prompt.lower(), (
            f"{name} prompt disclaimer does not mention 'healthcare professional'"
        )

    def test_guardrail_adds_disclaimer(self):
        """Guardrail must have a pass that adds the disclaimer."""
        assert "disclaimer" in GUARDRAIL_PROMPT.lower()


# ── 5. Manager prompt: mentions all 4 tools ────────────────────────────────


class TestManagerTools:
    """Manager prompt must reference all four specialist tools."""

    def test_mentions_search_medical_information(self):
        assert "search_medical_information" in MANAGER_PROMPT

    def test_mentions_analyze_medical_image(self):
        assert "analyze_medical_image" in MANAGER_PROMPT

    def test_mentions_analyze_medical_report(self):
        assert "analyze_medical_report" in MANAGER_PROMPT

    def test_mentions_get_patient_context(self):
        assert "get_patient_context" in MANAGER_PROMPT

    def test_all_four_tools_mentioned(self):
        tools = [
            "search_medical_information",
            "analyze_medical_image",
            "analyze_medical_report",
            "get_patient_context",
        ]
        for tool in tools:
            assert tool in MANAGER_PROMPT, f"MANAGER_PROMPT missing tool: {tool}"


# ── 6. Manager prompt: decision framework/examples ────────────────────────


class TestManagerDecisionFramework:
    """Manager prompt must have decision framework and few-shot examples."""

    def test_has_decision_framework(self):
        assert "<critical_rules>" in MANAGER_PROMPT or "## Decision Framework" in MANAGER_PROMPT

    def test_has_decision_tree(self):
        """Manager prompt should contain structured routing guidance."""
        assert (
            "├─" in MANAGER_PROMPT
            or "└─" in MANAGER_PROMPT
            or "<rules>" in MANAGER_PROMPT
            or "<critical_rules>" in MANAGER_PROMPT
        ), "MANAGER_PROMPT missing structured decision guidance"

    def test_has_few_shot_examples(self):
        """Manager prompt should contain routing examples table."""
        assert (
            "Few-Shot" in MANAGER_PROMPT
            or "Examples" in MANAGER_PROMPT
            or "<examples>" in MANAGER_PROMPT
        ), "MANAGER_PROMPT missing few-shot routing examples"

    def test_has_direct_answer_rule(self):
        """Manager prompt should instruct the agent to answer directly when possible."""
        assert (
            "answer directly" in MANAGER_PROMPT.lower() or "directly" in MANAGER_PROMPT.lower()
        ), "MANAGER_PROMPT missing direct-answer instruction"

    def test_has_parallel_calling_guidance(self):
        assert "parallel" in MANAGER_PROMPT.lower(), (
            "MANAGER_PROMPT missing parallel-calling guidance"
        )

    def test_example_common_cold(self):
        """Common cold example should show direct answer (no tool needed)."""
        assert "common cold" in MANAGER_PROMPT.lower()

    def test_example_xray(self):
        """'Check my X-ray' example with image should route to analyze_medical_image."""
        assert "X-ray" in MANAGER_PROMPT

    def test_example_lab_results(self):
        """'I uploaded my lab results' example with PDF should route to analyze_medical_report."""
        assert "lab results" in MANAGER_PROMPT.lower()

    def test_example_past_conversation(self):
        """'What did we discuss last time?' example should route to get_patient_context."""
        assert "last time" in MANAGER_PROMPT.lower() or "previous" in MANAGER_PROMPT.lower()


# ── 7. Tool descriptions: clear and specific for routing ────────────────────


class TestToolDescriptions:
    """Tool docstrings must be clear enough for the LLM to route correctly."""

    def test_search_tool_has_docstring(self):
        assert search_medical_information.description is not None
        assert len(search_medical_information.description) > 50

    def test_image_tool_has_docstring(self):
        assert analyze_medical_image.description is not None
        assert len(analyze_medical_image.description) > 50

    def test_report_tool_has_docstring(self):
        assert analyze_medical_report.description is not None
        assert len(analyze_medical_report.description) > 50

    def test_context_tool_has_docstring(self):
        assert get_patient_context.description is not None
        assert len(get_patient_context.description) > 50


# ── 8. search_medical_information description ─────────────────────────────


class TestSearchToolDescription:
    """search_medical_information description must clarify when NOT to use it."""

    def test_mentions_direct_answer_guidance(self):
        assert (
            "do not use" in search_medical_information.description.lower()
            or "directly" in search_medical_information.description.lower()
        ), "search_medical_information description should mention when NOT to use it"

    def test_mentions_current_data(self):
        assert "current" in search_medical_information.description.lower(), (
            "search_medical_information description should mention searching for current data"
        )


# ── 9. analyze_medical_image description ────────────────────────────────────


class TestImageToolDescription:
    """analyze_medical_image description must mention image."""

    def test_mentions_image(self):
        assert "image" in analyze_medical_image.description.lower(), (
            "analyze_medical_image description does not mention 'image'"
        )


# ── 10. analyze_medical_report description ──────────────────────────────────


class TestReportToolDescription:
    """analyze_medical_report description must mention PDF."""

    def test_mentions_pdf(self):
        assert "PDF" in analyze_medical_report.description, (
            "analyze_medical_report description does not mention 'PDF'"
        )


# ── 11. get_patient_context description ──────────────────────────────────────


class TestContextToolDescription:
    """get_patient_context description must mention medical history."""

    def test_mentions_medical_history(self):
        assert "medical history" in get_patient_context.description.lower(), (
            "get_patient_context description does not mention 'medical history'"
        )
