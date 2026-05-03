"""
Pydantic schemas for API request and response validation.
All public-facing data contracts are defined here.
"""

from typing import Any, Optional
from pydantic import BaseModel, Field


# ── Request Schemas ────────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    """Schema for a single chat/query request."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The user's question or research query.",
        examples=["What are the latest AI developments this week?"],
    )


class NewsSearchRequest(BaseModel):
    """Schema for direct news search requests."""

    query: str = Field(..., min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=20)


# ── Response Schemas ───────────────────────────────────────────────────────────

class NewsArticle(BaseModel):
    """Represents a single news article."""

    title: str
    source: str
    url: str
    published_at: Optional[str] = None
    description: Optional[str] = None
    content: Optional[str] = None


class ToolCall(BaseModel):
    """Represents a tool invocation made by the agent."""

    tool_name: str
    tool_input: Any
    tool_output: Any


class ChatResponse(BaseModel):
    """Schema for the agent's chat response."""

    answer: str = Field(..., description="The agent's final answer.")
    session_id: Optional[str] = None
    tools_used: list[ToolCall] = Field(
        default_factory=list,
        description="List of tools the agent invoked.",
    )
    sources: list[NewsArticle] = Field(
        default_factory=list,
        description="News articles referenced in the answer.",
    )
    execution_time: float = Field(
        default=0.0,
        description="Execution time in seconds for the chat request.",
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    version: str
    mcp_connected: bool = False


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str
    detail: Optional[str] = None
    status_code: int
