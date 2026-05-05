"""Tests for the coordinator (agent routing logic)."""

from backend.agents.coordinator import detect_agent


class TestDetectAgent:
    def test_image_file_routes_to_image_agent(self):
        assert detect_agent("image/jpeg", "check this X-ray") == "image"
        assert detect_agent("image/png", "skin condition") == "image"

    def test_pdf_file_routes_to_report_agent(self):
        assert detect_agent("application/pdf", "analyze this report") == "report"

    def test_no_file_routes_to_retrieval(self):
        assert detect_agent(None, "What is diabetes?") == "retrieval"

    def test_non_image_non_pdf_file_routes_to_retrieval(self):
        assert detect_agent("text/plain", "some text file") == "retrieval"

    def test_none_file_type_routes_to_retrieval(self):
        assert detect_agent(None, "general question") == "retrieval"
