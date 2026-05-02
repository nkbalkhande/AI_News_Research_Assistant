"""
MCP Tool Bridge — wraps FastMCP tools as LangChain BaseTool instances.

This is the KEY integration point: it lets the LangChain agent call MCP
tools the same way it calls regular LangChain tools. The MCP tools run
in-process by importing the MCP server's tool functions directly.

In a real distributed setup, you would call the MCP server over HTTP/SSE.
Here we demonstrate BOTH approaches:
    1. Direct (in-process) - for same-process MCP tool execution
    2. HTTP Client         - shows how to call a remote MCP server

Architecture:
    LangChain Agent
        └── ToolExecutor
                ├── StandardTools (direct LangChain tools)
                └── MCPToolBridge (wraps MCP tools as LangChain tools)
                        └── FastMCP Server functions
"""

import json
import logging
from typing import Any, Optional, Type

import httpx
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
# Import and call the MCP tool function directly (in-process)
from src.mcp_server.server import search_news , get_top_headlines , summarize_topic_via_rss , fetch_article_text
logger = logging.getLogger(__name__)


# ── Input Schemas ──────────────────────────────────────────────────────────────

class SearchNewsInput(BaseModel):
    query: str = Field(..., description="Search keyword or phrase for news articles.")
    max_results: int = Field(default=5, ge=1, le=20, description="Number of articles to return.")


class TopHeadlinesInput(BaseModel):
    category: str = Field(
        default="technology",
        description="Category: business, entertainment, health, science, sports, technology.",
    )
    max_results: int = Field(default=5, ge=1, le=10)


class SummarizeTopicInput(BaseModel):
    topic: str = Field(..., description="Topic to search via Google News RSS (e.g. 'quantum computing').")


class FetchArticleInput(BaseModel):
    url: str = Field(..., description="Full URL of the news article to fetch and read.")


# ── MCP-Backed LangChain Tools ─────────────────────────────────────────────────

class MCPSearchNewsTool(BaseTool):
    """
    LangChain tool that delegates to the MCP 'search_news' tool.
    Calls the MCP server function directly (in-process bridge).
    """

    name: str = "mcp_search_news"
    description: str = (
        "Search for recent news articles using NewsAPI. "
        "Returns titles, sources, URLs, and descriptions. "
        "Use when the user asks about specific news topics or events."
    )
    args_schema: Type[BaseModel] = SearchNewsInput

    def _run(self, query: str, max_results: int = 5) -> str:
        logger.info("[MCP-Bridge] mcp_search_news | query=%s", query)

        result = search_news(query=query, max_results=max_results)
        return self._format_result(result)

    async def _arun(self, query: str, max_results: int = 5) -> str:
        return self._run(query=query, max_results=max_results)

    @staticmethod
    def _format_result(result: dict) -> str:
        articles = result.get("articles", [])
        if not articles:
            return f"No articles found for query: {result.get('query', '')}"

        lines = [f"Found {len(articles)} articles for '{result.get('query', '')}':\n"]
        for i, a in enumerate(articles, 1):
            lines.append(
                f"{i}. {a['title']}\n"
                f"   Source: {a['source']} | Published: {a.get('published_at', 'N/A')}\n"
                f"   URL: {a['url']}\n"
                f"   Summary: {a.get('description', 'No description')}\n"
            )
        return "\n".join(lines)


class MCPTopHeadlinesTool(BaseTool):
    """
    LangChain tool that delegates to the MCP 'get_top_headlines' tool.
    """

    name: str = "mcp_get_top_headlines"
    description: str = (
        "Get the latest top news headlines for a specific category. "
        "Categories: business, entertainment, health, science, sports, technology. "
        "Use when user asks about what's happening right now in a category."
    )
    args_schema: Type[BaseModel] = TopHeadlinesInput

    def _run(self, category: str = "technology", max_results: int = 5) -> str:
        logger.info("[MCP-Bridge] mcp_get_top_headlines | category=%s", category)

        
        result = get_top_headlines(category=category, max_results=max_results)
        return self._format_result(result)

    async def _arun(self, category: str = "technology", max_results: int = 5) -> str:
        return self._run(category=category, max_results=max_results)

    @staticmethod
    def _format_result(result: dict) -> str:
        articles = result.get("articles", [])
        category = result.get("category", "")

        if not articles:
            return f"No top headlines found for category: {category}"

        lines = [f"Top headlines in '{category}' (fetched at {result.get('fetched_at', 'N/A')}):\n"]
        for i, a in enumerate(articles, 1):
            lines.append(
                f"{i}. {a['title']}\n"
                f"   Source: {a['source']} | {a.get('published_at', '')}\n"
                f"   URL: {a['url']}\n"
            )
        return "\n".join(lines)


class MCPSummarizeTopicTool(BaseTool):
    """
    LangChain tool that delegates to the MCP 'summarize_topic_via_rss' tool.
    Uses Google News RSS as a free fallback when NewsAPI quota is exceeded.
    """

    name: str = "mcp_summarize_topic"
    description: str = (
        "Summarize recent news on any topic using Google News RSS. "
        "This is a free alternative to NewsAPI. "
        "Use when you need broad topic coverage without API quota concerns."
    )
    args_schema: Type[BaseModel] = SummarizeTopicInput

    def _run(self, topic: str) -> str:
        logger.info("[MCP-Bridge] mcp_summarize_topic | topic=%s", topic)

        result = summarize_topic_via_rss(topic=topic)
        return self._format_result(result)

    async def _arun(self, topic: str) -> str:
        return self._run(topic=topic)

    @staticmethod
    def _format_result(result: dict) -> str:
        if "error" in result:
            return f"Error fetching RSS for '{result['topic']}': {result['error']}"

        articles = result.get("articles", [])
        lines = [f"RSS Summary for '{result['topic']}' from {result.get('source', 'RSS')}:\n"]
        for i, a in enumerate(articles, 1):
            lines.append(
                f"{i}. {a['title']}\n"
                f"   Source: {a.get('source', 'N/A')} | {a.get('published_at', '')}\n"
                f"   URL: {a['url']}\n"
            )
        return "\n".join(lines)


class MCPFetchArticleTool(BaseTool):
    """
    LangChain tool that delegates to the MCP 'fetch_article_text' tool.
    Scrapes and cleans article text from a URL.
    """

    name: str = "mcp_fetch_article"
    description: str = (
        "Fetch and read the full text of a news article from its URL. "
        "Use this when you need the actual content of an article, not just the headline. "
        "Provide the complete URL of the article."
    )
    args_schema: Type[BaseModel] = FetchArticleInput

    def _run(self, url: str) -> str:
        logger.info("[MCP-Bridge] mcp_fetch_article | url=%s", url)

        result = fetch_article_text(url=url)
        return self._format_result(result)

    async def _arun(self, url: str) -> str:
        return self._run(url=url)

    @staticmethod
    def _format_result(result: dict) -> str:
        if "error" in result:
            return f"Failed to fetch article from {result['url']}: {result['error']}"

        return (
            f"Article: {result.get('title', 'No title')}\n"
            f"URL: {result['url']}\n"
            f"Word count: {result.get('word_count', 'N/A')}\n\n"
            f"Content:\n{result.get('content', 'No content extracted')}"
        )


# ── MCP Tool Registry ──────────────────────────────────────────────────────────

class MCPToolRegistry:
    """
    Registry for all MCP-backed LangChain tools.
    Instantiates and exposes them so the agent can consume them uniformly.
    """

    def __init__(self) -> None:
        self._tools: list[BaseTool] = [
            MCPSearchNewsTool(),
            MCPTopHeadlinesTool(),
            MCPSummarizeTopicTool(),
            MCPFetchArticleTool(),
        ]
        logger.info(
            "MCPToolRegistry initialized with %d tools: %s",
            len(self._tools),
            [t.name for t in self._tools],
        )

    def get_tools(self) -> list[BaseTool]:
        """Returns all MCP-backed tools as LangChain BaseTool instances."""
        return self._tools
