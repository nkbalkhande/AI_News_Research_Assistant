"""
Core configuration module with grouped settings (OpenAI, MCP, App, News, Logging).
Each group is an independent BaseSettings with its own env prefix.
"""

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv, find_dotenv

# Ensure .env is loaded early (before Pydantic reads env vars)
_DOTENV_PATH = find_dotenv(filename=".env", usecwd=True)
if _DOTENV_PATH:
    load_dotenv(_DOTENV_PATH, override=False)

class OpenAISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OPENAI_", case_sensitive=False)

    api_key: str = Field(default="sk-placeholder")      # reads OPENAI_API_KEY ✅
    model: str = Field(default="gpt-4o")                # reads OPENAI_MODEL ✅
    temperature: float = Field(default=0.3)             # reads OPENAI_TEMPERATURE ✅
    max_tokens: int = Field(default=2048)               # reads OPENAI_MAX_TOKENS ✅


class NewsAPISettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="NEWS_", case_sensitive=False)

    api_key: str = Field(default="placeholder-news-api-key")  # reads NEWS_API_KEY ✅
    base_url: str = Field(default="https://newsapi.org/v2")   # reads NEWS_BASE_URL ✅


class MCPSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="MCP_", case_sensitive=False)

    host: str = Field(default="127.0.0.1")   # reads MCP_HOST ✅
    port: int = Field(default=8001)          # reads MCP_PORT ✅
    name: str = Field(default="news-research-mcp")  # reads MCP_NAME ✅

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


class AppSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", case_sensitive=False)

    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000)
    debug: bool = Field(default=False)
    title: str = Field(default="AI News Research Assistant")
    version: str = Field(default="1.0.0")


class LoggingSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LOG_", case_sensitive=False)

    level: str = Field(default="INFO")


class GitHubSetting(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="GITHUB_", case_sensitive=False)

    pat: str = Field(default="")   # reads GITHUB_PAT ✅


class Settings(BaseSettings):
    """
    Root settings object that composes individual groups.
    Reads base .env and delegates to grouped BaseSettings for prefixes.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    app: AppSettings = Field(default_factory=AppSettings)
    mcp: MCPSettings = Field(default_factory=MCPSettings)
    news: NewsAPISettings = Field(default_factory=NewsAPISettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    github : GitHubSetting = Field(default_factory=GitHubSetting)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()