"""
Chat API Router — handles all /api/v1/chat endpoints.

Provides:
    POST /api/v1/chat          - Main conversational endpoint
    DELETE /api/v1/chat/{sid}  - Clear session memory
    GET  /api/v1/chat/tools    - List available tools
"""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from src.agent.news_agent import NewsResearchAgent
from src.api.dependencies import get_agent
from src.schemas.models import ChatRequest, ChatResponse, ErrorResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/chat", tags=["Chat"])


@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Send a research query to the AI agent",
    responses={
        200: {"description": "Successful agent response"},
        422: {"description": "Validation error"},
        500: {"model": ErrorResponse, "description": "Internal server error"},
    },
)
async def chat(
    request: ChatRequest,
    agent: Annotated[NewsResearchAgent, Depends(get_agent)],
) -> ChatResponse:
    """
    Send a natural language query to the News Research Agent.

    The agent will:
    1. Decide which tools (standard + MCP) to call
    2. Execute the tools to fetch real news data
    3. Synthesize a structured, sourced answer

    **Examples:**
    - "What are the latest AI news this week?"
    - "Summarize top tech headlines today"
    - "What's happening in the health sector?"
    - "Find news about OpenAI and fetch the first article"
    """
    session_id = str(uuid.uuid4())

    try:
        logger.info("POST /chat | session=%s | msg_len=%d", session_id, len(request.message))
        response = await agent.chat(message=request.message, session_id=session_id)
        return response

    except Exception as exc:
        logger.exception("Unhandled error in chat endpoint: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )


@router.delete(
    "/{session_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Clear a conversation session",
)
async def clear_session(
    session_id: str,
    agent: Annotated[NewsResearchAgent, Depends(get_agent)],
) -> None:
    """
    Clears the conversation memory for a given session ID.
    The next message with this session ID will start a fresh conversation.
    """
    logger.info("DELETE /chat/%s", session_id)
    agent.clear_session(session_id)


@router.get(
    "/tools",
    summary="List all available agent tools",
    response_model=dict,
)
async def list_tools(
    agent: Annotated[NewsResearchAgent, Depends(get_agent)],
) -> dict:
    """
    Returns all tools registered with the agent.
    Useful for debugging and understanding agent capabilities.
    """
    return {
        "tools": agent.available_tools,
        "total": len(agent.available_tools),
        "categories": {
            "standard": [t for t in agent.available_tools if not t.startswith("mcp_")],
            "mcp": [t for t in agent.available_tools if t.startswith("mcp_")],
        },
    }