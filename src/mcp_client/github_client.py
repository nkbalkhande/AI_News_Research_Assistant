import os
import json
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional
from src.config.config import get_settings
import httpx


settings = get_settings()

class JSONRPCError(Exception):
    pass


class MultiServerMCPClient:
    """
    Minimal multi-server MCP JSON-RPC client over HTTP.

    Supports:
      - tools/list
      - tools/call

    Config format (per server):
      {
        "transport": "streamable_http",
        "url": "https://.../mcp/",
        "headers": { "Authorization": "Bearer ..." }
      }
    """

    def __init__(self, servers: Dict[str, Dict[str, Any]]) -> None:
        self._servers = servers
        self._clients: dict[str, httpx.AsyncClient] = {}

    async def __aenter__(self) -> "MultiServerMCPClient":
        for name, cfg in self._servers.items():
            # Copilot MCP (streamable_http) requires both JSON and SSE in Accept
            headers = {
                "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream",
            }
            headers.update(cfg.get("headers", {}))
            self._clients[name] = httpx.AsyncClient(base_url=cfg["url"], headers=headers, timeout=30.0)
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()

    async def tools_list(self, server: str) -> dict:
        return await self._call(server, method="tools/list", params={})

    async def tools_call(self, server: str, name: str, arguments: dict[str, Any]) -> dict:
        return await self._call(server, method="tools/call", params={"name": name, "arguments": arguments})

    async def _call(self, server: str, method: str, params: Optional[dict]) -> dict:
        if server not in self._clients:
            raise ValueError(f"Unknown MCP server: {server}")

        payload = {
            "jsonrpc": "2.0",
            "id": str(uuid.uuid4()),
            "method": method,
            "params": params or {},
        }
        resp = await self._clients[server].post("", json=payload)
        # If the server returns an error status, include response text for debugging
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            text = resp.text
            raise JSONRPCError({
                "code": resp.status_code,
                "message": f"HTTP error calling {method}",
                "details": text[:1000],
            }) from e

        # Parse JSON-RPC envelope (supports JSON or SSE-wrapped JSON)
        content_type = resp.headers.get("content-type", "").lower()
        if "text/event-stream" in content_type:
            # Basic SSE parsing: find the last data: {jsonrpc...} frame with result/error
            text = resp.text
            parsed = None
            for line in text.splitlines():
                line = line.strip()
                if line.startswith("data: "):
                    payload = line[len("data: "):]
                    try:
                        evt = json.loads(payload)
                        if (
                            isinstance(evt, dict)
                            and evt.get("jsonrpc") == "2.0"
                            and ("result" in evt or "error" in evt)
                        ):
                            parsed = evt
                    except Exception:
                        continue
            if not parsed:
                raise JSONRPCError({
                    "code": "invalid_sse",
                    "message": "No JSON-RPC result found in SSE stream",
                    "details": resp.text[:1000],
                })
            data = parsed
        else:
            try:
                data = resp.json()
            except Exception as e:
                raise JSONRPCError({
                    "code": "invalid_json",
                    "message": "Response was not valid JSON",
                    "details": resp.text[:1000],
                }) from e
        if "error" in data:
            raise JSONRPCError(data["error"])
        return data.get("result", {})


def load_mcp_config(config_path: str = "mcp_config.json") -> Dict[str, Dict[str, Any]]:
    """
    Loads MCP server configuration and injects env variables.

    - Replaces ${GITHUB_PAT} in Authorization with the runtime value.
    - Does not mutate the on-disk JSON (in-memory only).
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    servers = cfg.get("mcpServers", {})

    gh = servers.get("github")
    if gh and isinstance(gh.get("headers"), dict):
        # Prefer nested settings, but fall back to process env if missing
        raw_token = settings.github.pat or os.environ.get("GITHUB_PAT", "")
        token = raw_token.strip().strip('"').strip("'")

        if token:
            # If the config already specifies a scheme and placeholder, preserve it
            auth = gh["headers"].get("Authorization")
            if isinstance(auth, str) and "${GITHUB_PAT}" in auth:
                gh["headers"]["Authorization"] = auth.replace("${GITHUB_PAT}", token)
            else:
                # Fallback to Bearer if no Authorization was templated
                gh["headers"]["Authorization"] = f"Bearer {token}"
    
    return servers
