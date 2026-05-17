"""Web search service using Tavily API with DuckDuckGo fallback.

Tavily is the primary search provider — it returns more relevant results
for medical queries than DuckDuckGo. If TAVILY_API_KEY is not set,
falls back to DuckDuckGo Search (rate-limited, less reliable).
"""

from backend.config import TAVILY_API_KEY


def tavily_search(query: str, max_results: int = 5) -> list[str]:
    """Search the web using Tavily API.

    Returns a list of formatted result strings.
    Raises RuntimeError if Tavily is not configured.
    """
    from tavily import TavilyClient

    client = TavilyClient(api_key=TAVILY_API_KEY)
    response = client.search(query, max_results=max_results, search_depth="basic")

    results = []
    for r in response.get("results", []):
        title = r.get("title", "")
        content = r.get("content", "")
        url = r.get("url", "")
        if title and content:
            results.append(f"- {title}: {content} (Source: {url})")
    return results


def duckduckgo_search(query: str, max_results: int = 5) -> list[str]:
    """Search the web using DuckDuckGo (fallback).

    Less reliable for medical queries, rate-limited, but free.
    """
    from duckduckgo_search import DDGS

    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                title = r.get("title", "")
                body = r.get("body", "")
                if title and body:
                    results.append(f"- {title}: {body}")
    except Exception:
        pass
    return results


def search_web(query: str, max_results: int = 5) -> list[str]:
    """Search the web using Tavily if configured, otherwise DuckDuckGo.

    Returns formatted search result strings.
    """
    if TAVILY_API_KEY:
        try:
            results = tavily_search(query, max_results)
            if results:
                return results
        except Exception:
            pass  # Fall back to DuckDuckGo

    return duckduckgo_search(query, max_results)
