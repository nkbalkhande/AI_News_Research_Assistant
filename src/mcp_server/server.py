"""
MCP Server for News Research Tools.

Built with FastMCP — exposes tools that can be consumed by any MCP client,
including our LangChain agent. This server runs independently and can be
connected to Claude Desktop, Cursor, or any MCP-compatible client.

Tools exposed:
    - search_news        : Search for news articles by keyword
    - get_top_headlines  : Fetch top headlines by category
    - summarize_topic    : Get a structured topic summary from RSS feeds
    - fetch_article_text : Scrape and clean article text from a URL
"""

import feedparser
import httpx
import logging
from datetime import datetime
from typing import Optional
from urllib.parse import quote_plus

from fastmcp import FastMCP

from src.config.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# ── Initialize FastMCP Server ──────────────────────────────────────────────────
mcp = FastMCP(
    name=settings.mcp.name,
    instructions=(
        "You are a news research MCP server. "
        "Use these tools to fetch, search, and summarize news articles "
        "from various sources. Always return structured, factual data."
    ),
)


# ── Helper: NewsAPI Client ─────────────────────────────────────────────────────

class NewsAPIClient:
    """Thin HTTP client wrapper around NewsAPI.org."""

    def __init__(self, api_key: str, base_url: str) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._client = httpx.Client(timeout=10.0)

    def search(self, query: str, page_size: int = 5) -> list[dict]:
        """Search articles by keyword."""
        url = f"{self._base_url}/everything"
        headers = {
            "X-Api-Key": self._api_key   # ✅ IMPORTANT
        }
        params = {
            "q": query,
            "language": "en",
            "sortBy": "publishedAt",      # ← get latest first
            "pageSize": page_size,
            # Add this to filter more precisely:
            "qInTitle": query,            # ← query must appear in title
        }
        try:
            resp = self._client.get(url, params=params,headers=headers)
            resp.raise_for_status()
            return resp.json().get("articles", [])
        except Exception as exc:
            logger.warning("NewsAPI search failed: %s", exc)
            return []

    def top_headlines(self, category: str = "technology", page_size: int = 5) -> list[dict]:
        """Fetch top headlines by category."""
        url = f"{self._base_url}/top-headlines"
        headers = {
            "X-Api-Key": self._api_key   # ✅ IMPORTANT
        }
        params = {
            "category": category,
            "pageSize": page_size,
            "language": "en",
            "apiKey": self._api_key,
        }
        try:
            resp = self._client.get(url, params=params,headers=headers)
            resp.raise_for_status()
            return resp.json().get("articles", [])
        except Exception as exc:
            logger.warning("NewsAPI headlines failed: %s", exc)
            return []


_news_client = NewsAPIClient(api_key=settings.news.api_key, base_url=settings.news.base_url)


# ── MCP Tool Definitions ───────────────────────────────────────────────────────

@mcp.tool()
def search_news(query: str, max_results: int = 5) -> dict:
    """
    Search for recent news articles matching a query.

    Args:
        query: The search keyword or phrase (e.g. "OpenAI GPT-5").
        max_results: Number of articles to return (1-20).

    Returns:
        A dict with a list of articles containing title, source, url,
        published_at, and description.
    """
    logger.info("[MCP] search_news called | query=%s max=%s", query, max_results)
    max_results = min(max(1, max_results), 20)

    raw_articles = _news_client.search(query=query, page_size=max_results)

    articles = [
        {
            "title": a.get("title", "No title"),
            "source": a.get("source", {}).get("name", "Unknown"),
            "url": a.get("url", ""),
            "published_at": a.get("publishedAt", ""),
            "description": a.get("description", ""),
        }
        for a in raw_articles
        if a.get("title") and "[Removed]" not in a.get("title", "")
    ]

    return {
        "query": query,
        "total_found": len(articles),
        "articles": articles,
    }


@mcp.tool()
def get_top_headlines(category: str = "technology", max_results: int = 5) -> dict:
    """
    Fetch the latest top headlines from a specific news category.

    Args:
        category: One of: business, entertainment, health, science,
                  sports, technology (default: technology).
        max_results: Number of headlines to return (1-10).

    Returns:
        A dict with category and list of headline articles.
    """
    valid_categories = {"business", "entertainment", "health", "science", "sports", "technology"}
    category = category.lower()
    if category not in valid_categories:
        category = "technology"

    logger.info("[MCP] get_top_headlines | category=%s max=%s", category, max_results)
    max_results = min(max(1, max_results), 10)

    raw_articles = _news_client.top_headlines(category=category, page_size=max_results)

    articles = [
        {
            "title": a.get("title", ""),
            "source": a.get("source", {}).get("name", ""),
            "url": a.get("url", ""),
            "published_at": a.get("publishedAt", ""),
            "description": a.get("description", ""),
        }
        for a in raw_articles
        if a.get("title") and "[Removed]" not in a.get("title", "")
    ]

    return {
        "category": category,
        "fetched_at": datetime.utcnow().isoformat(),
        "articles": articles,
    }


@mcp.tool()
def summarize_topic_via_rss(topic: str) -> dict:
    """
    Fetch and summarize news about a topic using Google News RSS feed.
    Useful as a fallback when NewsAPI quota is reached.

    Args:
        topic: The topic to search (e.g. "artificial intelligence").

    Returns:
        A dict with topic, source (Google News RSS), and article summaries.
    """
    logger.info("[MCP] summarize_topic_via_rss | topic=%s", topic)

    encoded = quote_plus(topic)
    rss_url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"

    try:
        feed = feedparser.parse(rss_url)
        entries = feed.entries[:8]

        articles = [
            {
                "title": entry.get("title", ""),
                "url": entry.get("link", ""),
                "published_at": entry.get("published", ""),
                "source": entry.get("source", {}).get("title", "Google News"),
                "summary": entry.get("summary", ""),
            }
            for entry in entries
        ]

        return {
            "topic": topic,
            "source": "Google News RSS",
            "total_found": len(articles),
            "articles": articles,
        }
    except Exception as exc:
        logger.error("[MCP] RSS fetch failed: %s", exc)
        return {"topic": topic, "error": str(exc), "articles": []}


@mcp.tool()
def fetch_article_text(url: str) -> dict:
    """
    Fetch and extract the readable text content from a news article URL.

    Args:
        url: The full URL of the article to fetch.

    Returns:
        A dict with the url, title (if found), and cleaned article text.
    """
    logger.info("[MCP] fetch_article_text | url=%s", url)

    try:
        from bs4 import BeautifulSoup

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/120.0 Safari/537.36"
            )
        }
        with httpx.Client(timeout=15.0, follow_redirects=True) as client:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove noise
        for tag in soup(["script", "style", "nav", "footer", "aside", "form"]):
            tag.decompose()

        title = soup.find("h1")
        title_text = title.get_text(strip=True) if title else "No title found"

        # Extract paragraphs
        paragraphs = [p.get_text(strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 50]
        content = "\n\n".join(paragraphs[:20])  # Limit to first 20 paragraphs

        return {
            "url": url,
            "title": title_text,
            "content": content[:3000],  # Cap at ~3000 chars
            "word_count": len(content.split()),
        }

    except Exception as exc:
        logger.error("[MCP] fetch_article_text failed: %s", exc)
        return {"url": url, "error": str(exc), "content": ""}