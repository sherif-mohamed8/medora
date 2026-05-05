"""Tests for the profile extractor (JSON parsing and insight saving)."""

import pytest

from backend.agents.profile_extractor import parse_json_response, save_insights


class TestParseJsonResponse:
    def test_parses_clean_json(self):
        text = '{"diseases": [], "findings": [], "medications": []}'
        result = parse_json_response(text)
        assert result == {"diseases": [], "findings": [], "medications": []}

    def test_strips_markdown_fences(self):
        text = '```json\n{"diseases": [], "findings": [], "medications": []}\n```'
        result = parse_json_response(text)
        assert result == {"diseases": [], "findings": [], "medications": []}

    def test_strips_fences_without_json_prefix(self):
        text = '```\n{"diseases": [], "findings": [], "medications": []}\n```'
        result = parse_json_response(text)
        assert result == {"diseases": [], "findings": [], "medications": []}

    def test_parses_with_data(self):
        text = '{"diseases": [{"value": "Diabetes", "detail": "Type 2", "confidence": "high"}], "findings": [], "medications": []}'
        result = parse_json_response(text)
        assert len(result["diseases"]) == 1
        assert result["diseases"][0]["value"] == "Diabetes"


class TestSaveInsights:
    @pytest.mark.asyncio
    async def test_saves_disease_insights(self, db_session, seed_user):
        insights = {
            "diseases": [{"value": "Hypertension", "detail": "BP 150/95", "confidence": "high"}],
            "findings": [],
            "medications": [],
        }
        count = await save_insights(seed_user.id, insights, "chat", db_session)
        assert count == 1

    @pytest.mark.asyncio
    async def test_saves_multiple_categories(self, db_session, seed_user):
        insights = {
            "diseases": [{"value": "Diabetes", "detail": "Type 2", "confidence": "high"}],
            "findings": [{"value": "High glucose", "detail": "200 mg/dL", "confidence": "high"}],
            "medications": [{"value": "Metformin", "detail": "500mg", "confidence": "medium"}],
        }
        count = await save_insights(seed_user.id, insights, "report", db_session)
        assert count == 3

    @pytest.mark.asyncio
    async def test_saves_empty_insights(self, db_session, seed_user):
        insights = {"diseases": [], "findings": [], "medications": []}
        count = await save_insights(seed_user.id, insights, "chat", db_session)
        assert count == 0
