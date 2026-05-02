"""
Standard LangChain tools for the News Research Agent.

These tools run directly in-process (no MCP protocol needed).
They complement the MCP tools by providing utilities like:
    - DateTimeTool       : Get the current date/time
    - TextAnalyzerTool   : Count words, estimate read time
    - TrendingTopicsTool : Return a static list of trending tech topics

Each tool is a class extending LangChain's BaseTool — proper OOP style.
"""

import logging
from datetime import datetime, timezone
from typing import Optional, Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# ── Input Schemas (Pydantic) ───────────────────────────────────────────────────

class DateTimeInput(BaseModel):
    timezone_name: str = Field(
        default="UTC",
        description="Timezone name, e.g. 'UTC', 'US/Eastern'.",
    )


class TextAnalyzerInput(BaseModel):
    text: str = Field(..., description="The text to analyze.")


class TrendingTopicsInput(BaseModel):
    category: str = Field(
        default="technology",
        description="Category: technology, business, science, health.",
    )


# ── Tool Implementations ───────────────────────────────────────────────────────

class DateTimeTool(BaseTool):
    """
    Returns the current date and time.
    Useful for the agent to contextualize 'recent' or 'latest' news.
    """

    name: str = "get_current_datetime"
    description: str = (
        "Returns the current date and time in UTC. "
        "Use this when the user asks about 'today', 'recent', or 'latest' news "
        "so you can frame results in the correct time context."
    )
    args_schema: Type[BaseModel] = DateTimeInput

    def _run(self, timezone_name: str = "UTC") -> str:
        logger.info("[Tool] DateTimeTool called | tz=%s", timezone_name)
        now = datetime.now(tz=timezone.utc)
        return (
            f"Current date/time (UTC): {now.strftime('%A, %B %d, %Y at %H:%M:%S UTC')}. "
            f"Today is {now.strftime('%Y-%m-%d')}."
        )

    async def _arun(self, timezone_name: str = "UTC") -> str:
        return self._run(timezone_name)


class TextAnalyzerTool(BaseTool):
    """
    Analyzes a piece of text and returns word count, char count,
    estimated reading time, and sentence count.
    """

    name: str = "analyze_text"
    description: str = (
        "Analyzes a block of text and returns statistics: word count, "
        "character count, sentence count, and estimated reading time in minutes. "
        "Useful after fetching article content to understand its length."
    )
    args_schema: Type[BaseModel] = TextAnalyzerInput

    def _run(self, text: str) -> str:
        logger.info("[Tool] TextAnalyzerTool called | chars=%d", len(text))

        words = text.split()
        word_count = len(words)
        char_count = len(text)
        sentence_count = text.count(".") + text.count("!") + text.count("?")
        read_time_minutes = round(word_count / 200, 1)  # avg 200 wpm

        return (
            f"Text Analysis:\n"
            f"  - Word count    : {word_count}\n"
            f"  - Char count    : {char_count}\n"
            f"  - Sentences (approx): {sentence_count}\n"
            f"  - Reading time  : ~{read_time_minutes} minutes\n"
        )

    async def _arun(self, text: str) -> str:
        return self._run(text)


class TrendingTopicsTool(BaseTool):
    """
    Returns a curated list of currently trending topics by category.
    Simulates what would otherwise be a real trending API.
    """

    name: str = "get_trending_topics"
    description: str = (
        "Returns a list of currently trending topics for a given category. "
        "Use this when the user asks what's trending or popular right now. "
        "Categories: technology, business, science, health."
    )
    args_schema: Type[BaseModel] = TrendingTopicsInput

    # Simulated trending data (in production, connect to a real trends API)
    _trending_data: dict = {
        "technology": [
            "OpenAI GPT-5 release",
            "Apple Vision Pro 2",
            "Google Gemini Ultra",
            "Quantum computing breakthroughs",
            "AI regulation EU Act",
            "Meta Llama 4 open source",
        ],
        "business": [
            "Fed interest rate decisions",
            "S&P 500 AI stocks rally",
            "Tesla earnings report",
            "NVIDIA market cap",
            "Startup funding rounds 2024",
        ],
        "science": [
            "GLP-1 weight loss drugs",
            "James Webb telescope discoveries",
            "Climate change COP29",
            "mRNA vaccine research",
            "Nuclear fusion progress",
        ],
        "health": [
            "AI diagnostics in hospitals",
            "Ozempic long-term effects",
            "Mental health apps",
            "CRISPR gene therapy trials",
            "Gut microbiome research",
        ],
    }

    def _run(self, category: str = "technology") -> str:
        logger.info("[Tool] TrendingTopicsTool called | category=%s", category)

        category = category.lower().strip()
        topics = self._trending_data.get(category, self._trending_data["technology"])

        formatted = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(topics))
        return f"Trending topics in '{category}':\n{formatted}"

    async def _arun(self, category: str = "technology") -> str:
        return self._run(category)


# ── Tool Registry ──────────────────────────────────────────────────────────────

class StandardToolRegistry:
    """
    Registry that creates and exposes all standard (non-MCP) LangChain tools.
    Centralizes tool instantiation so the agent just calls .get_tools().
    """

    def __init__(self) -> None:
        self._tools: list[BaseTool] = [
            DateTimeTool(),
            TextAnalyzerTool(),
            TrendingTopicsTool(),
        ]
        logger.info(
            "StandardToolRegistry initialized with %d tools: %s",
            len(self._tools),
            [t.name for t in self._tools],
        )

    def get_tools(self) -> list[BaseTool]:
        """Returns all registered standard tools."""
        return self._tools
