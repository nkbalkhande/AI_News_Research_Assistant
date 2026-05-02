"""
News Research Agent — core intelligence layer.

Uses LangChain's OpenAI Tools Agent with a combined toolset:
    - Standard LangChain tools (DateTimeTool, TextAnalyzerTool, TrendingTopicsTool)
    - MCP-backed tools (search_news, top_headlines, summarize_topic, fetch_article)

The agent reasons over available tools, decides which ones to call,
executes them, and synthesizes a final answer. All orchestration
uses LangChain's LCEL (LangChain Expression Language) pipeline style.
"""

import logging
from typing import Any, Optional

from langchain.agents import AgentExecutor, create_openai_tools_agent
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from src.config.config import get_settings
from src.schemas.models import ChatResponse, ToolCall, NewsArticle
from src.tools.mcp_tools import MCPToolRegistry
from src.tools.github_mcp_tools import GitHubMCPToolRegistry
from src.tools.standard_tools import StandardToolRegistry

logger = logging.getLogger(__name__)
settings = get_settings()


class NewsResearchAgent:
    """
    The main AI agent that orchestrates all tools to answer
    news research queries.

    Responsibilities:
        - Build the LangChain OpenAI Tools Agent with all tools
        - Maintain per-session conversation memory
        - Parse agent output into a structured ChatResponse
        - Handle errors gracefully with fallback messages
    """

    SYSTEM_PROMPT = """You are an expert AI News Research Assistant.

Your job is to help users find, understand, and analyze the latest news across any topic.

You have access to powerful tools:
- MCP tools (prefixed with 'mcp_'): For fetching real news from NewsAPI and RSS feeds
- Standard tools: For datetime context, text analysis, and trending topics

GUIDELINES:
1. Always use 'get_current_datetime' first when users ask about 'recent', 'latest', or 'today' news
2. For specific topics, prefer 'mcp_search_news' for detailed results
3. For general news, use 'mcp_get_top_headlines' with the relevant category
4. Use 'mcp_summarize_topic' as a fallback if NewsAPI fails or for broad coverage
5. Use 'mcp_fetch_article' when you need to read the actual full content of an article
6. After fetching content, you can use 'analyze_text' to summarize reading effort
7. Always cite sources with URLs in your final answer
8. Be concise, factual, and well-structured in your responses
9. If no news is found, explain why and suggest alternative queries

Format your final answer clearly with:
- A brief summary
- Key findings as bullet points
- Sources and URLs
- Any relevant context
"""

    def __init__(self) -> None:
        self._llm = self._build_llm()
        self._tools = self._build_tools()
        self._sessions: dict[str, AgentExecutor] = {}
        logger.info(
            "NewsResearchAgent initialized | model=%s | tools=%d",
            settings.openai.model,
            len(self._tools),
        )

    # ── Private Builder Methods ────────────────────────────────────────────────

    def _build_llm(self) -> ChatOpenAI:
        """Instantiates the OpenAI chat model via LangChain."""
        return ChatOpenAI(
            model=settings.openai.model,
            temperature=settings.openai.temperature,
            max_tokens=settings.openai.max_tokens,
            api_key=settings.openai.api_key,
            streaming=False,
        )

    def _build_tools(self) -> list:
        """Combines standard and MCP tools into a single list for the agent."""
        standard_registry = StandardToolRegistry()
        mcp_registry = MCPToolRegistry()
        gh_registry = GitHubMCPToolRegistry()

        all_tools = standard_registry.get_tools() + mcp_registry.get_tools() + gh_registry.get_tools()
        logger.info("Total tools loaded: %d", len(all_tools))
        return all_tools

    def _build_prompt(self) -> ChatPromptTemplate:
        """Builds the chat prompt template with system message and memory placeholder."""
        return ChatPromptTemplate.from_messages(
            [
                ("system", self.SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                MessagesPlaceholder(variable_name="agent_scratchpad"),
            ]
        )

    def _build_executor(self, session_id: str) -> AgentExecutor:
        """
        Creates a new AgentExecutor for a session.
        Each session has its own ConversationBufferWindowMemory.
        Rebuilds tools to pick up any GitHub MCP tools that may have loaded.
        """
        # Rebuild tools fresh on each executor creation (picks up GitHub MCP tools if ready)
        tools = self._build_tools()
        
        memory = ConversationBufferWindowMemory(
            memory_key="chat_history",
            return_messages=True,
            k=10,  # Keep last 10 exchanges
            output_key="output"
        )

        prompt = self._build_prompt()
        agent = create_openai_tools_agent(
            llm=self._llm,
            tools=tools,
            prompt=prompt,
        )

        executor = AgentExecutor(
            agent=agent,
            tools=tools,
            memory=memory,
            verbose=True,
            max_iterations=8,
            handle_parsing_errors=True,
            return_intermediate_steps=True,
        )

        logger.info("Created new AgentExecutor for session: %s | tools=%d", session_id, len(tools))
        return executor

    def _get_or_create_executor(self, session_id: str) -> AgentExecutor:
        """Returns existing executor for session or creates a new one."""
        if session_id not in self._sessions:
            self._sessions[session_id] = self._build_executor(session_id)
        return self._sessions[session_id]

    # ── Public API ─────────────────────────────────────────────────────────────

    async def chat(self, message: str, session_id: str = "default") -> ChatResponse:
        """
        Main entry point. Runs the agent on a user message and returns
        a structured ChatResponse.

        Args:
            message: The user's question or research request.
            session_id: Identifier for conversation continuity.

        Returns:
            ChatResponse with the answer, tool calls, and sources.
        """
        logger.info("Agent.chat | session=%s | message=%s", session_id, message[:80])

        executor = self._get_or_create_executor(session_id)

        try:
            result = await executor.ainvoke({"input": message})
            return self._parse_result(result, session_id)

        except Exception as exc:
            logger.exception("Agent execution failed: %s", exc)
            return ChatResponse(
                answer=(
                    "I encountered an error while researching your query. "
                    f"Error: {str(exc)[:200]}. "
                    "Please check your API keys in the .env file and try again."
                ),
                session_id=session_id,
                tools_used=[],
                sources=[],
            )

    def _parse_result(self, result: dict, session_id: str) -> ChatResponse:
        """
        Parses raw AgentExecutor output into a structured ChatResponse.

        Args:
            result: Raw dict from AgentExecutor.ainvoke()
            session_id: Current session ID.

        Returns:
            Populated ChatResponse.
        """
        answer = result.get("output", "No answer generated.")
        intermediate_steps = result.get("intermediate_steps", [])

        tool_calls: list[ToolCall] = []
        sources: list[NewsArticle] = []

        for action, observation in intermediate_steps:
            tool_call = ToolCall(
                tool_name=action.tool,
                tool_input=action.tool_input,
                tool_output=str(observation)[:500],  # Truncate for response
            )
            tool_calls.append(tool_call)

            # Extract article URLs from tool outputs
            sources.extend(self._extract_sources(observation))

        logger.info(
            "Agent completed | session=%s | tools_used=%d | sources=%d",
            session_id,
            len(tool_calls),
            len(sources),
        )

        return ChatResponse(
            answer=answer,
            session_id=session_id,
            tools_used=tool_calls,
            sources=sources[:10],  # Cap at 10 sources
        )

    @staticmethod
    def _extract_sources(observation: Any) -> list[NewsArticle]:
        """
        Attempts to extract NewsArticle objects from tool observation text.
        Parses URLs and titles from formatted tool output strings.
        """
        sources = []

        if not isinstance(observation, str):
            return sources

        lines = observation.split("\n")
        current_title = None
        current_url = None
        current_source = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Detect title lines (numbered like "1. Title Here")
            if line and line[0].isdigit() and ". " in line:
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
                    current_title = None
                    current_url = None
                    current_source = None

        return sources

    def clear_session(self, session_id: str) -> None:
        """Removes a session's conversation memory."""
        if session_id in self._sessions:
            del self._sessions[session_id]
            logger.info("Cleared session: %s", session_id)

    @property
    def available_tools(self) -> list[str]:
        """Returns names of all registered tools."""
        return [t.name for t in self._tools]