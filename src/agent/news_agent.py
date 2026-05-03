"""
News Research Agent — core intelligence layer.

Uses LangChain's OpenAI Tools Agent with a combined toolset:
    - Standard LangChain tools (DateTimeTool, TextAnalyzerTool, TrendingTopicsTool)
    - MCP-backed tools (search_news, top_headlines, summarize_topic, fetch_article)
    - GitHub MCP tools (pre-loaded by the app lifespan via await_ready())

BUG 2 FIX
──────────
Previously NewsResearchAgent created GitHubMCPToolRegistry itself in __init__,
which scheduled a background task.  Because __init__ is synchronous and the
task hadn't finished, _build_tools() at startup returned 7.

Now the agent accepts a pre-loaded GitHubMCPToolRegistry as a constructor
argument.  The app lifespan calls await_ready() on it BEFORE passing it here,
so by the time __init__ runs _build_tools() it already sees all 47 tools.
"""

import logging
import time
from typing import Any, Optional

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from src.config.config import get_settings
from src.config.prompt import SYSTEM_PROMPT
from src.schemas.models import ChatResponse, ToolCall, NewsArticle
from src.tools.github_mcp_tools import GitHubMCPToolRegistry
from src.tools.mcp_tools import MCPToolRegistry
from src.tools.standard_tools import StandardToolRegistry

logger = logging.getLogger(__name__)
settings = get_settings()


class _SessionState:
    """Holds an executor + its memory so history survives a tool-count-driven rebuild."""

    def __init__(self, executor: AgentExecutor, tool_count: int) -> None:
        self.executor = executor
        self.tool_count = tool_count
        self.memory: ConversationBufferWindowMemory = executor.memory  # type: ignore[assignment]


class NewsResearchAgent:
    """
    The main AI agent that orchestrates all tools to answer news research queries.

    Constructor
    ───────────
    gh_registry (optional): a GitHubMCPToolRegistry whose await_ready() has
        already been awaited.  If None, a fresh registry is created (tools
        will load lazily on the first chat() call as before).
    """

    def __init__(self, gh_registry: Optional[GitHubMCPToolRegistry] = None) -> None:
        self._llm = self._build_llm()

        # Use the pre-loaded registry if provided, else create a fresh one.
        self._standard_registry = StandardToolRegistry()
        self._mcp_registry = MCPToolRegistry()
        self._gh_registry = gh_registry if gh_registry is not None else GitHubMCPToolRegistry()

        self._sessions: dict[str, _SessionState] = {}

        initial_tools = self._build_tools()
        logger.info(
            "NewsResearchAgent initialized | model=%s | tools=%d",
            settings.openai.model,
            len(initial_tools),
        )

    # ── Private Builders ───────────────────────────────────────────────────────

    def _build_llm(self) -> ChatOpenAI:
        return ChatOpenAI(
            model=settings.openai.model,
            temperature=settings.openai.temperature,
            max_tokens=settings.openai.max_tokens,
            api_key=settings.openai.api_key,
            streaming=False,
        )

    def _build_tools(self) -> list:
        all_tools = (
            self._standard_registry.get_tools()
            + self._mcp_registry.get_tools()
            + self._gh_registry.get_tools()
        )
        logger.info("Total tools loaded: %d", len(all_tools))
        return all_tools

    def _build_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

    def _build_executor(
        self,
        session_id: str,
        existing_memory: Optional[ConversationBufferWindowMemory] = None,
    ) -> AgentExecutor:
        tools = self._build_tools()

        if existing_memory is not None:
            memory = existing_memory
            logger.info(
                "Rebuilding executor for session '%s' | tools=%d | history=%d msgs",
                session_id,
                len(tools),
                len(existing_memory.chat_memory.messages),
            )
        else:
            memory = ConversationBufferWindowMemory(
                memory_key="chat_history",
                return_messages=True,
                k=10,
                output_key="output",
            )
            logger.info(
                "Created new AgentExecutor for session '%s' | tools=%d",
                session_id,
                len(tools),
            )

        agent = create_openai_tools_agent(
            llm=self._llm,
            tools=tools,
            prompt=self._build_prompt(),
        )

        return AgentExecutor(
            agent=agent,
            tools=tools,
            memory=memory,
            verbose=True,
            max_iterations=8,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )

    def _get_or_create_executor(self, session_id: str) -> AgentExecutor:
        """
        Return an up-to-date executor.  Rebuilds (preserving history) if the
        tool count has grown since the executor was last created.
        """
        current_count = len(self._build_tools())

        if session_id not in self._sessions:
            executor = self._build_executor(session_id)
            self._sessions[session_id] = _SessionState(executor, current_count)
        else:
            state = self._sessions[session_id]
            if current_count > state.tool_count:
                logger.info(
                    "Tool count grew %d → %d for session '%s'. Rebuilding executor.",
                    state.tool_count,
                    current_count,
                    session_id,
                )
                executor = self._build_executor(session_id, existing_memory=state.memory)
                self._sessions[session_id] = _SessionState(executor, current_count)

        return self._sessions[session_id].executor

    # ── Public API ─────────────────────────────────────────────────────────────

    async def chat(self, message: str, session_id: str = "default") -> ChatResponse:
        logger.info("Agent.chat | session=%s | message=%s", session_id, message[:80])
        executor = self._get_or_create_executor(session_id)
        start_time = time.time()

        try:
            result = await executor.ainvoke({"input": message})
            execution_time = time.time() - start_time
            return self._parse_result(result, session_id, execution_time)
        except Exception as exc:
            logger.exception("Agent execution failed: %s", exc)
            execution_time = time.time() - start_time
            return ChatResponse(
                answer=(
                    "I encountered an error while researching your query. "
                    f"Error: {str(exc)[:200]}. "
                    "Please check your API keys in the .env file and try again."
                ),
                session_id=session_id,
                tools_used=[],
                sources=[],
                execution_time=execution_time,
            )

    def _parse_result(self, result: dict, session_id: str, execution_time: float = 0.0) -> ChatResponse:
        answer = result.get("output", "No answer generated.")
        intermediate_steps = result.get("intermediate_steps", [])

        tool_calls: list[ToolCall] = []
        sources: list[NewsArticle] = []

        for action, observation in intermediate_steps:
            tool_calls.append(
                ToolCall(
                    tool_name=action.tool,
                    tool_input=action.tool_input,
                    tool_output=str(observation)[:500],
                )
            )
            sources.extend(self._extract_sources(observation))

        logger.info(
            "Agent completed | session=%s | tools_used=%d | sources=%d | execution_time=%.2fs",
            session_id,
            len(tool_calls),
            len(sources),
            execution_time,
        )

        return ChatResponse(
            answer=answer,
            session_id=session_id,
            tools_used=tool_calls,
            sources=sources[:10],
            execution_time=execution_time,
        )

    @staticmethod
    def _extract_sources(observation: Any) -> list[NewsArticle]:
        sources = []
        if not isinstance(observation, str):
            return sources

        lines = observation.split("\n")
        current_title: Optional[str] = None
        current_url: Optional[str] = None
        current_source: Optional[str] = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            if line[0].isdigit() and ". " in line:
                parts = line.split(". ", 1)
                if len(parts) == 2:
                    current_title = parts[1].strip()

            elif line.startswith("Source:"):
                current_source = line.replace("Source:", "").strip().split("|")[0].strip()

            elif line.startswith("URL:"):
                current_url = line.replace("URL:", "").strip()
                if current_title and current_url and current_url.startswith("http"):
                    sources.append(
                        NewsArticle(
                            title=current_title,
                            source=current_source or "Unknown",
                            url=current_url,
                        )
                    )
                    current_title = current_url = current_source = None

        return sources

    def clear_session(self, session_id: str) -> None:
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info("Cleared session: %s", session_id)

    @property
    def available_tools(self) -> list[str]:
        return [t.name for t in self._build_tools()]