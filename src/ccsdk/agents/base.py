"""Abstract base class for all agent implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ToolCall:
    """Represents a tool call made by an agent."""

    name: str
    arguments: dict[str, Any]
    result: str | None = None


@dataclass
class AgentResponse:
    """Standardized response from any agent."""

    content: str
    agent_name: str
    model: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_response: Any = None

    def summary(self) -> str:
        """Return a brief summary of the response."""
        tools_info = ""
        if self.tool_calls:
            names = [tc.name for tc in self.tool_calls]
            tools_info = f" [tools used: {', '.join(names)}]"
        return f"[{self.agent_name}/{self.model}]{tools_info}: {self.content[:200]}"


class BaseAgent(ABC):
    """Abstract base for all agent providers."""

    def __init__(self, api_key: str, model: str, working_directory: Path) -> None:
        self.api_key = api_key
        self.model = model
        self.working_directory = working_directory
        self._conversation_history: list[dict[str, Any]] = []

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable agent name."""

    @abstractmethod
    async def execute(self, instruction: str) -> AgentResponse:
        """Execute an instruction and return the response."""

    @abstractmethod
    async def execute_with_tools(
        self, instruction: str, tools: list[dict[str, Any]]
    ) -> AgentResponse:
        """Execute an instruction with access to tool definitions."""

    def reset_conversation(self) -> None:
        """Clear conversation history."""
        self._conversation_history.clear()

    def _build_system_prompt(self) -> str:
        """Build a system prompt that includes working directory context."""
        return (
            f"You are an AI agent operating on the directory: {self.working_directory}\n"
            f"When performing file operations, use this as the base directory.\n"
            f"Be precise, concise, and execute tasks thoroughly."
        )
