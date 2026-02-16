"""Configuration management using environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


@dataclass
class AgentConfig:
    """Configuration for a single agent provider."""

    api_key: str = ""
    model: str = ""
    enabled: bool = False


@dataclass
class Config:
    """Application configuration loaded from environment."""

    claude: AgentConfig = field(default_factory=AgentConfig)
    gemini: AgentConfig = field(default_factory=AgentConfig)
    openai: AgentConfig = field(default_factory=AgentConfig)
    working_directory: Path = field(default_factory=Path.cwd)

    @classmethod
    def load(cls, env_file: str | None = None) -> Config:
        """Load configuration from environment variables and optional .env file."""
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()

        claude_key = os.getenv("ANTHROPIC_API_KEY", "")
        gemini_key = os.getenv("GEMINI_API_KEY", "")
        openai_key = os.getenv("OPENAI_API_KEY", "")

        return cls(
            claude=AgentConfig(
                api_key=claude_key,
                model=os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514"),
                enabled=bool(claude_key),
            ),
            gemini=AgentConfig(
                api_key=gemini_key,
                model=os.getenv("GEMINI_MODEL", "gemini-2.0-flash"),
                enabled=bool(gemini_key),
            ),
            openai=AgentConfig(
                api_key=openai_key,
                model=os.getenv("OPENAI_MODEL", "gpt-4o"),
                enabled=bool(openai_key),
            ),
        )

    def available_agents(self) -> list[str]:
        """Return list of agent names with valid API keys."""
        agents = []
        if self.claude.enabled:
            agents.append("claude")
        if self.gemini.enabled:
            agents.append("gemini")
        if self.openai.enabled:
            agents.append("openai")
        return agents
