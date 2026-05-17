"""Tests for the search service (Tavily + DuckDuckGo fallback)."""

from unittest.mock import MagicMock, patch

from backend.services.search import duckduckgo_search, search_web, tavily_search


class TestTavilySearch:
    """Tests for the Tavily search function."""

    @patch("tavily.TavilyClient")
    def test_returns_formatted_results(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.search.return_value = {
            "results": [
                {
                    "title": "Acne Treatment",
                    "content": "Benzoyl peroxide is effective",
                    "url": "https://example.com/acne",
                },
                {
                    "title": "Skincare Tips",
                    "content": "Moisturize daily",
                    "url": "https://example.com/skin",
                },
            ]
        }
        mock_client_cls.return_value = mock_client

        results = tavily_search("acne treatment")
        assert len(results) == 2
        assert "Acne Treatment" in results[0]
        assert "example.com/acne" in results[0]

    @patch("tavily.TavilyClient")
    def test_skips_empty_results(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.search.return_value = {
            "results": [
                {"title": "", "content": "some content", "url": "https://example.com"},
                {
                    "title": "Good Title",
                    "content": "Good content",
                    "url": "https://example.com/2",
                },
            ]
        }
        mock_client_cls.return_value = mock_client

        results = tavily_search("test query")
        assert len(results) == 1
        assert "Good Title" in results[0]

    @patch("tavily.TavilyClient")
    def test_raises_on_api_error(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client.search.side_effect = Exception("API error")
        mock_client_cls.return_value = mock_client

        import pytest

        with pytest.raises(Exception, match="API error"):
            tavily_search("test query")


class TestDuckDuckGoSearch:
    """Tests for the DuckDuckGo fallback search."""

    @patch("duckduckgo_search.DDGS")
    def test_returns_formatted_results(self, mock_ddgs_cls):
        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.text.return_value = [
            {"title": "Result 1", "body": "Content 1"},
            {"title": "Result 2", "body": "Content 2"},
        ]
        mock_ddgs_cls.return_value = mock_ddgs

        results = duckduckgo_search("test query")
        assert len(results) == 2
        assert "Result 1" in results[0]

    @patch("duckduckgo_search.DDGS")
    def test_returns_empty_on_exception(self, mock_ddgs_cls):
        mock_ddgs = MagicMock()
        mock_ddgs.__enter__ = MagicMock(return_value=mock_ddgs)
        mock_ddgs.__exit__ = MagicMock(return_value=False)
        mock_ddgs.text.side_effect = Exception("Rate limited")
        mock_ddgs_cls.return_value = mock_ddgs

        results = duckduckgo_search("test query")
        assert results == []


class TestSearchWeb:
    """Tests for the search_web dispatcher function."""

    @patch("backend.services.search.TAVILY_API_KEY", "test-key")
    @patch("backend.services.search.tavily_search")
    def test_uses_tavily_when_key_available(self, mock_tavily):
        mock_tavily.return_value = ["- Result 1: Content 1 (Source: https://example.com)"]

        results = search_web("test query")
        mock_tavily.assert_called_once_with("test query", 5)
        assert len(results) == 1

    @patch("backend.services.search.TAVILY_API_KEY", "test-key")
    @patch("backend.services.search.tavily_search")
    @patch("backend.services.search.duckduckgo_search")
    def test_falls_back_to_duckduckgo_on_tavily_error(self, mock_ddg, mock_tavily):
        mock_tavily.side_effect = Exception("Tavily API error")
        mock_ddg.return_value = ["- Result 1: Content 1"]

        results = search_web("test query")
        mock_ddg.assert_called_once_with("test query", 5)
        assert len(results) == 1

    @patch("backend.services.search.TAVILY_API_KEY", "test-key")
    @patch("backend.services.search.tavily_search")
    def test_falls_back_when_tavily_returns_empty(self, mock_tavily):
        mock_tavily.return_value = []

        # DuckDuckGo should be called as fallback
        with patch("backend.services.search.duckduckgo_search") as mock_ddg:
            mock_ddg.return_value = ["- DDG Result: Content"]
            results = search_web("test query")
            mock_ddg.assert_called_once_with("test query", 5)
            assert len(results) == 1

    @patch("backend.services.search.TAVILY_API_KEY", "")
    @patch("backend.services.search.duckduckgo_search")
    def test_uses_duckduckgo_when_no_tavily_key(self, mock_ddg):
        mock_ddg.return_value = ["- DDG Result: Content"]

        results = search_web("test query")
        mock_ddg.assert_called_once_with("test query", 5)
        assert len(results) == 1
