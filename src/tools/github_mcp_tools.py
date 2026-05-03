"""
GitHub MCP Tool Bridge.

FIXES IN THIS VERSION
──────────────────────
BUG 1 — _no_params field rejected by Pydantic
    Pydantic forbids field names that start with an underscore.
    The sentinel field for no-parameter tools was named "_no_params".
    Fixed: renamed to "no_params".

BUG 2 — 7 tools at startup, 47 tools on first request
    Root cause: GitHubMCPToolRegistry schedules a background asyncio.Task
    in __init__.  The app lifespan awaits that task, but the agent is
    created BEFORE the await, so _build_tools() in __init__ sees 7.
    Fixed: GitHubMCPToolRegistry.await_ready() is a coroutine the lifespan
    calls BEFORE creating the agent.  By the time NewsResearchAgent is
    instantiated, all 47 tools are already in self._tools.
"""

import asyncio
import logging
from typing import Any, Dict, List, Optional, Type

from langchain.tools import BaseTool
from pydantic import BaseModel, Field, create_model

from src.mcp_client.github_client import MultiServerMCPClient, load_mcp_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# JSON Schema → Python type map
# ---------------------------------------------------------------------------
_JSON_TYPE_MAP: Dict[str, type] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


# ---------------------------------------------------------------------------
# Schema builder
# ---------------------------------------------------------------------------

def _build_pydantic_model(tool_name: str, input_schema: Dict[str, Any]) -> Type[BaseModel]:
    """
    Dynamically create a typed Pydantic model from a JSON Schema inputSchema.

    Each tool gets its own model so the LLM sees named, typed fields
    (owner, repo, query …) instead of a single opaque `params` dict.
    """
    properties: Dict[str, Any] = input_schema.get("properties", {})
    required_fields: List[str] = input_schema.get("required", [])

    field_definitions: Dict[str, Any] = {}

    for field_name, field_schema in properties.items():
        json_type = field_schema.get("type", "string")
        python_type = _JSON_TYPE_MAP.get(json_type, str)
        description = field_schema.get("description", f"Parameter '{field_name}'")

        if field_name in required_fields:
            field_definitions[field_name] = (python_type, Field(..., description=description))
        else:
            field_definitions[field_name] = (
                Optional[python_type],
                Field(default=None, description=description),
            )

    if not field_definitions:
        # BUG 1 FIX: was "_no_params" → Pydantic rejects leading underscore names.
        # Renamed to "no_params" (no leading underscore).
        field_definitions["no_params"] = (
            Optional[str],
            Field(default=None, description="This tool takes no parameters."),
        )

    safe_name = "".join(c if c.isalnum() else "_" for c in tool_name).title() + "Input"
    return create_model(safe_name, **field_definitions)  # type: ignore[call-overload]


# ---------------------------------------------------------------------------
# RemoteMCPTool
# ---------------------------------------------------------------------------

class RemoteMCPTool(BaseTool):
    """
    LangChain BaseTool that proxies a single remote GitHub MCP tool.

    Each instance has a per-tool Pydantic args_schema derived from the
    server's inputSchema, so the LLM receives proper typed field hints.
    """

    name: str
    description: str
    server_name: str
    required_params: List[str] = Field(default_factory=list)
    args_schema: Type[BaseModel]

    model_config = {"arbitrary_types_allowed": True}

    def __init__(
        self,
        *,
        raw_name: str,
        description: str,
        server_name: str,
        input_schema: Dict[str, Any],
    ) -> None:
        schema_model = _build_pydantic_model(raw_name, input_schema)
        required = input_schema.get("required", [])

        super().__init__(
            name=f"gh_{raw_name}",
            description=self._enrich_description(description, input_schema),
            server_name=server_name,
            required_params=required,
            args_schema=schema_model,
        )

    @staticmethod
    def _enrich_description(base_desc: str, input_schema: Dict[str, Any]) -> str:
        """Append a compact param reference so the LLM knows required vs optional."""
        properties = input_schema.get("properties", {})
        required = set(input_schema.get("required", []))

        req_list = ", ".join(p for p in properties if p in required) or "(none)"
        opt_list = ", ".join(p for p in properties if p not in required) or "(none)"

        return (
            f"[GitHub MCP] {base_desc}\n"
            f"Required params: {req_list}.\n"
            f"Optional params: {opt_list}.\n"
            f"IMPORTANT: Only call this tool if you have values for ALL required params. "
            f"If the user has not provided them, ask before calling."
        )

    def _run(self, **kwargs: Any) -> str:  # type: ignore[override]
        return asyncio.get_event_loop().run_until_complete(self._arun(**kwargs))

    async def _arun(self, **kwargs: Any) -> str:  # type: ignore[override]
        # Drop Nones and the no_params sentinel
        arguments: Dict[str, Any] = {
            k: v
            for k, v in kwargs.items()
            if v is not None and k != "no_params"
        }

        # Guardrail: check required params before hitting the network
        missing = [p for p in self.required_params if p not in arguments]
        if missing:
            return (
                f"ERROR: Cannot call `{self.name}` — missing required parameter(s): {missing}. "
                f"Ask the user to provide: {missing}. "
                f"Example: 'Which GitHub repository? Please provide owner and repo name "
                f"(e.g. microsoft/vscode).'"
            )

        raw_tool_name = self.name.removeprefix("gh_")
        servers = load_mcp_config()

        async with MultiServerMCPClient(servers) as client:
            try:
                result = await client.tools_call(
                    self.server_name,
                    name=raw_tool_name,
                    arguments=arguments,
                )
            except Exception as exc:
                logger.exception("GitHub MCP tool call failed for %s: %s", self.name, exc)
                return f"GitHub MCP call failed for `{self.name}`: {exc}"

        return str(result)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

class GitHubMCPToolRegistry:
    """
    Discovers tools from the GitHub MCP server and wraps them as LangChain
    tools with proper per-tool Pydantic schemas.

    BUG 2 FIX — startup tool count
    ────────────────────────────────
    Previously the registry scheduled a background asyncio.Task in __init__
    and stored it in a module-level variable for the lifespan to await.
    The problem: the agent was created BEFORE the lifespan awaited the task,
    so _build_tools() in __init__ logged 7 tools.

    New design:
      • __init__ is synchronous and light — it only stores config, no I/O.
      • await_ready() is an async coroutine that performs the actual MCP
        tools/list call and populates self._tools.
      • The app lifespan calls await_ready() BEFORE instantiating the agent.
      • By the time NewsResearchAgent.__init__ runs _build_tools(), all
        GitHub tools are already in self._tools → logs 47 from the start.
    """

    def __init__(self) -> None:
        self._tools: List[BaseTool] = []
        self._ready = False

        try:
            self._servers = load_mcp_config()
        except Exception as exc:
            logger.warning("Failed to load MCP config: %s", exc)
            self._servers = {}

        if "github" not in self._servers:
            logger.info("No GitHub MCP server configured; skipping remote tools")
            self._ready = True  # nothing to load, immediately ready

    async def await_ready(self) -> None:
        """
        Load all GitHub MCP tools from the remote server.

        Call this coroutine from the app lifespan BEFORE creating the agent:

            registry = GitHubMCPToolRegistry()
            await registry.await_ready()          # blocks until tools loaded
            agent = NewsResearchAgent(gh_registry=registry)

        Calling get_tools() before await_ready() returns an empty list.
        """
        if self._ready:
            return

        logger.info("Loading GitHub MCP tools…")
        await self._load_and_register(self._servers)
        self._ready = True

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _list_github_tools(self, servers: Dict[str, Dict[str, Any]]) -> List[dict]:
        async with MultiServerMCPClient(servers) as client:
            try:
                result = await client.tools_list("github")
                return result.get("tools", [])
            except Exception as exc:
                logger.warning("GitHub MCP tools/list failed: %s", exc)
                return []

    async def _load_and_register(self, servers: Dict[str, Dict[str, Any]]) -> None:
        tools = await self._list_github_tools(servers)
        registered = 0

        for t in tools:
            raw_name = t.get("name", "unknown_tool")
            description = t.get("description", "Remote GitHub MCP tool")
            input_schema: Dict[str, Any] = t.get("inputSchema") or {}

            try:
                tool = RemoteMCPTool(
                    raw_name=raw_name,
                    description=description,
                    server_name="github",
                    input_schema=input_schema,
                )
                self._tools.append(tool)
                registered += 1
            except Exception as exc:
                logger.warning("Failed to build RemoteMCPTool for '%s': %s", raw_name, exc)

        logger.info(
            "Loaded %d / %d GitHub MCP tools with typed schemas",
            registered,
            len(tools),
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_tools(self) -> List[BaseTool]:
        return self._tools