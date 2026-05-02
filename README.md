AI News Research Assistant
==========================

Setup
-----

- Create a `.env` with required keys (at minimum):

```
OPENAI_API_KEY=your_openai_api_key
NEWS_API_KEY=your_newsapi_key
# Optional: enables GitHub MCP tools
GITHUB_PAT=your_github_personal_access_token
```

- Install dependencies:

```
pip install -r requirements.txt
```

GitHub MCP Tools (Optional)
---------------------------

This project can consume tools exposed via the GitHub MCP gateway using JSON-RPC.

- Configuration lives in [mcp_config.json](mcp_config.json). The GitHub server is preconfigured.
- At runtime, `GITHUB_PAT` from the environment is injected into the Authorization header.
- The agent auto-loads any available GitHub MCP tools and exposes them with the `gh_` prefix.

Quick probe to list remote tools:

```python
import asyncio
from src.mcp_client.github_client import load_mcp_config, MultiServerMCPClient

async def main():
	servers = load_mcp_config()
	async with MultiServerMCPClient(servers) as client:
		print(await client.tools_list("github"))

asyncio.run(main())
```

