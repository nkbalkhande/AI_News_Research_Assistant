"""
FastAPI dependencies and singletons.

Provides a singleton `NewsResearchAgent` for injection into routes.
"""

from functools import lru_cache

from src.agent.news_agent import NewsResearchAgent
from src.core.logging import LoggerFactory


@lru_cache(maxsize=1)
def get_agent() -> NewsResearchAgent:
    """Return a singleton NewsResearchAgent instance.

    Ensures logging is configured once before the agent is created.
    """
    LoggerFactory.setup()
    return NewsResearchAgent()
