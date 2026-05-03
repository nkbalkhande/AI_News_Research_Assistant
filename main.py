"""
main.py — FastAPI application entry point.

STARTUP SEQUENCE (BUG 2 FIX)
─────────────────────────────
Old sequence (broken):
  1. lifespan starts
  2. get_agent() [lru_cache] → creates NewsResearchAgent
       └─ GitHubMCPToolRegistry.__init__ → schedules background task
       └─ _build_tools() → 7 tools  ← logged too early
  3. lifespan awaits background task → 41 tools arrive
  4. first request → _build_tools() → 47 tools  ← should have been here from start

New sequence (fixed):
  1. lifespan starts
  2. initialize_agent() called:
       a. Creates GitHubMCPToolRegistry (no I/O)
       b. await registry.await_ready()  ← BLOCKS until all 41 GitHub tools load
       c. Creates NewsResearchAgent(gh_registry=registry)
       d. _build_tools() → 47 tools  ← correct from the very first log line
  3. Application startup complete — all 47 tools ready before first request
"""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.dependencies import initialize_agent
from src.core.logging import LoggerFactory
from src.routes.api.chat import router as chat_router

LoggerFactory.setup()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    App lifespan: initialise all resources before accepting traffic.

    The key change: initialize_agent() awaits GitHub MCP tools BEFORE
    creating the agent, so the agent always starts with all tools loaded.
    """
    logger.info("Starting API server…")

    # This single call:
    #   1. Creates GitHubMCPToolRegistry
    #   2. Awaits all GitHub tools (blocks until done)
    #   3. Creates and stores the NewsResearchAgent singleton
    await initialize_agent()

    logger.info("All tools loaded. Application startup complete.")
    yield
    logger.info("Application shutting down…")


app = FastAPI(
    title="AI News Research Assistant",
    description="AI-powered news research with real-time data and GitHub integration",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)