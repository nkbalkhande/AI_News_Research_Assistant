"""
FastAPI dependencies and singletons.

BUG 2 FIX
──────────
Previously get_agent() was a plain @lru_cache function that created
NewsResearchAgent synchronously.  GitHubMCPToolRegistry scheduled its
network I/O as a background asyncio.Task, but the agent was already
instantiated before that task finished.  Result: agent logged 7 tools
at startup, then picked up 47 on the first request.

New design:
  • _agent_singleton holds the single agent instance once created.
  • initialize_agent() is an async factory called from the app lifespan.
    It creates the GitHubMCPToolRegistry, awaits await_ready() (blocks
    until all 41 GitHub tools are fetched), then creates the agent.
  • get_agent() is now a synchronous FastAPI Depends that simply returns
    the already-initialised singleton — zero overhead per request.
"""

import logging
from typing import Optional

from src.agent.news_agent import NewsResearchAgent
from src.core.logging import LoggerFactory
from src.tools.github_mcp_tools import GitHubMCPToolRegistry

logger = logging.getLogger(__name__)

# Singleton — populated by initialize_agent() during app lifespan startup
_agent_singleton: Optional[NewsResearchAgent] = None


async def initialize_agent() -> NewsResearchAgent:
    """
    Async factory called ONCE from the app lifespan before accepting traffic.

    Sequence
    ────────
    1. Set up logging.
    2. Create GitHubMCPToolRegistry (light, no I/O).
    3. await registry.await_ready() — blocks until all GitHub tools load.
    4. Create NewsResearchAgent, passing the ready registry.
    5. Store in module-level singleton.
    6. Return the agent.

    After this returns, get_agent() can be called safely from any route.
    """
    global _agent_singleton

    if _agent_singleton is not None:
        return _agent_singleton

    LoggerFactory.setup()
    logger.info("Initialising agent: loading GitHub MCP tools first…")

    gh_registry = GitHubMCPToolRegistry()
    await gh_registry.await_ready()  # ← waits for all GitHub tools

    logger.info("GitHub tools ready. Creating NewsResearchAgent…")
    _agent_singleton = NewsResearchAgent(gh_registry=gh_registry)
    return _agent_singleton


def get_agent() -> NewsResearchAgent:
    """
    FastAPI dependency — returns the pre-initialised agent singleton.

    Raises RuntimeError if called before initialize_agent() has completed
    (i.e. if a request arrives before app startup finishes, which FastAPI
    prevents by design).
    """
    if _agent_singleton is None:
        raise RuntimeError(
            "Agent has not been initialised yet. "
            "Ensure initialize_agent() is awaited in the app lifespan."
        )
    return _agent_singleton