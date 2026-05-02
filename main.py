"""
Application entrypoint for the AI News Research Assistant API.
"""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.api.dependencies import get_agent
from src.config.config import get_settings
from src.core.logging import LoggerFactory
from src.routes.api.chat import router as chat_router
from src.schemas.models import HealthResponse
from src.tools.github_mcp_tools import get_github_tools_task

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    LoggerFactory.setup()
    logger.info("Starting API server…")
    # Warm up singleton agent
    _ = get_agent()
    
    # Wait for GitHub MCP tools to load before app is ready
    task = get_github_tools_task()
    if task:
        try:
            await asyncio.wait_for(task, timeout=10.0)
            logger.info("GitHub MCP tools loaded before startup complete")
        except asyncio.TimeoutError:
            logger.warning("GitHub MCP tools loading timed out; app will continue without them")
        except Exception as exc:
            logger.warning("GitHub MCP tools loading failed: %s; app will continue", exc)
    
    yield
    # Shutdown
    logger.info("Shutting down API server…")


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app.title,
        version=settings.app.version,
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # Routers
    app.include_router(chat_router)

    # Health
    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(status="ok", version=settings.app.version, mcp_connected=True)

    return app


app = create_app()
