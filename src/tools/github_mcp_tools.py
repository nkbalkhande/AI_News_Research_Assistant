import asyncio
import logging
from typing import Any, Dict, List, Optional, Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field

from src.mcp_client.github_client import MultiServerMCPClient, load_mcp_config

logger = logging.getLogger(__name__)

# Global reference to GitHub MCP tools loading task, for coordination with app lifespan
_github_tools_load_task: Optional[asyncio.Task] = None

def get_github_tools_task() -> Optional[asyncio.Task]:
    """Get the background task loading GitHub MCP tools, if any."""
    return _github_tools_load_task


class GenericMCPInput(BaseModel):
    """
    Generic input schema for remote MCP tools.
    Provide the tool arguments as a JSON object.
    """

    params: Dict[str, Any] = Field(default_factory=dict, description="Tool arguments as a JSON object.")


class RemoteMCPTool(BaseTool):
    name: str
    description: str
    server_name: str

    args_schema: Type[BaseModel] = GenericMCPInput

    def __init__(self, *, name: str, description: str, server_name: str) -> None:
        super().__init__(
            name=f"gh_{name}",
            description=f"[GitHub MCP] {description}",
            server_name=server_name,
        )

    def _run(self, params: Dict[str, Any] | None = None) -> str:
        return asyncio.get_event_loop().run_until_complete(self._arun(params=params or {}))

    async def _arun(self, params: Dict[str, Any] | None = None) -> str:
        params = params or {}
        servers = load_mcp_config()
        async with MultiServerMCPClient(servers) as client:
            try:
                result = await client.tools_call(self.server_name, name=self.name.removeprefix("gh_"), arguments=params)
            except Exception as exc:
                logger.exception("GitHub MCP tool call failed: %s", exc)
                return f"GitHub MCP call failed: {exc}"

        return str(result)


class GitHubMCPToolRegistry:
    """
    Discovers remote tools from the GitHub MCP server and exposes them
    as LangChain tools. If configuration or auth is missing, returns empty.
    """

    def __init__(self) -> None:
        self._tools: List[BaseTool] = []
        global _github_tools_load_task
        try:
            servers = load_mcp_config()
            if "github" not in servers:
                logger.info("No GitHub MCP server configured; skipping remote tools")
                return

            # If an event loop is running (e.g., under uvicorn), schedule background load
            try:
                loop = asyncio.get_running_loop()
                task = loop.create_task(self._load_and_register(servers))
                _github_tools_load_task = task  # Store for app lifespan to await
                logger.info("Loading GitHub MCP tools in background…")
            except RuntimeError:
                # No running loop: safe to run synchronously
                asyncio.run(self._load_and_register(servers))
        except Exception as exc:
            logger.warning("Failed to initiate GitHub MCP tools load: %s", exc)

    async def _list_github_tools(self, servers: Dict[str, Dict[str, Any]]) -> list[dict]:
        async with MultiServerMCPClient(servers) as client:
            try:
                result = await client.tools_list("github")
                return result.get("tools", [])
            except Exception as exc:
                logger.warning("GitHub MCP tools/list failed: %s", exc)
                return []

    async def _load_and_register(self, servers: Dict[str, Dict[str, Any]]) -> None:
        tools = await self._list_github_tools(servers)
        for t in tools:
            self._tools.append(
                RemoteMCPTool(
                    name=t.get("name", "unknown_tool"),
                    description=t.get("description", "Remote MCP tool"),
                    server_name="github",
                )
            )
        if self._tools:
            logger.info("Loaded %d GitHub MCP tools", len(self._tools))

    def get_tools(self) -> List[BaseTool]:
        return self._tools
