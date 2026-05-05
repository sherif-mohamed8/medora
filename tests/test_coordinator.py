"""Tests for the manager agent architecture.

The old detect_agent() function is removed — routing is now handled
by the LangGraph ReAct manager agent. These tests verify the tool
definitions and the coordinator's structure.
"""

from backend.agents.coordinator import _extract_tool_names
from backend.agents.manager import ALL_TOOLS, MANAGER_PROMPT
from backend.agents.tools import (
    analyze_medical_image,
    analyze_medical_report,
    get_patient_context,
    search_medical_information,
)


class TestToolDefinitions:
    """Verify that all four tools are defined and have proper descriptions."""

    def test_four_tools_defined(self):
        assert len(ALL_TOOLS) == 4

    def test_tool_names(self):
        names = {t.name for t in ALL_TOOLS}
        assert names == {
            "search_medical_information",
            "analyze_medical_image",
            "analyze_medical_report",
            "get_patient_context",
        }

    def test_search_tool_has_description(self):
        assert "medical" in search_medical_information.description.lower()

    def test_image_tool_has_description(self):
        assert "image" in analyze_medical_image.description.lower()

    def test_report_tool_has_description(self):
        assert "report" in analyze_medical_report.description.lower()

    def test_context_tool_has_description(self):
        assert "medical history" in get_patient_context.description.lower()


class TestManagerPrompt:
    """Verify the manager prompt contains key safety instructions."""

    def test_prompt_contains_safety_rules(self):
        assert "NEVER" in MANAGER_PROMPT
        assert "diagnosis" in MANAGER_PROMPT.lower()

    def test_prompt_lists_all_tools(self):
        for tool_name in [
            "search_medical_information",
            "analyze_medical_image",
            "analyze_medical_report",
            "get_patient_context",
        ]:
            assert tool_name in MANAGER_PROMPT


class TestExtractToolNames:
    """Test the _extract_tool_names helper from the coordinator."""

    def test_empty_messages_returns_empty(self):
        assert _extract_tool_names([]) == []

    def test_messages_without_tool_calls(self):
        class FakeMsg:
            pass

        assert _extract_tool_names([FakeMsg()]) == []

    def test_messages_with_tool_calls(self):
        class FakeMsg:
            tool_calls = [{"name": "search_medical_information"}, {"name": "get_patient_context"}]

        result = _extract_tool_names([FakeMsg()])
        assert result == ["get_patient_context", "search_medical_information"]

    def test_multiple_messages_deduplicates(self):
        class FakeMsg1:
            tool_calls = [{"name": "search_medical_information"}]

        class FakeMsg2:
            tool_calls = [{"name": "search_medical_information"}, {"name": "analyze_medical_image"}]

        result = _extract_tool_names([FakeMsg1(), FakeMsg2()])
        assert result == ["analyze_medical_image", "search_medical_information"]
