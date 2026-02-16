"""Abstract base class for all agent implementations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Awaitable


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


# Callback type: called each time an agent invokes a tool.
# Signature: (tool_name, arguments, result) -> None
OnToolCall = Callable[[str, dict[str, Any], str], Awaitable[None]] | None


class BaseAgent(ABC):
    """Abstract base for all agent providers."""

    def __init__(self, api_key: str, model: str, working_directory: Path) -> None:
        self.api_key = api_key
        self.model = model
        self.working_directory = working_directory
        self.max_iterations: int = 50  # allow many read→edit cycles like Claude Code
        self.on_tool_call: OnToolCall = None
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
        """Build a system prompt that makes the agent behave like Claude Code."""
        return (
            f"You are an AI coding assistant operating on the project at: {self.working_directory}\n"
            f"\n"
            f"## How you work\n"
            f"You are an autonomous agent that modifies real files in this project.\n"
            f"Your workflow:\n"
            f"1. EXPLORE first — use project_tree and list_directory to understand the structure\n"
            f"2. READ before editing — always read_file before modifying it\n"
            f"3. EDIT precisely — use edit_file (search & replace) for targeted changes to existing files\n"
            f"4. CREATE new files — use write_file only for brand-new files\n"
            f"5. VERIFY — use run_command to run tests, linters, or build commands after changes\n"
            f"\n"
            f"## Rules\n"
            f"- NEVER guess file contents. Always read first.\n"
            f"- Prefer edit_file over write_file for existing files — it's safer and preserves unchanged parts.\n"
            f"- When modifying code, keep changes minimal and focused.\n"
            f"- If a task is complex, break it into steps: explore → plan → implement → verify.\n"
            f"- All file paths are relative to the working directory.\n"
            f"- You can run any shell command (git, npm, pip, make, etc.) via run_command.\n"
            f"- After making changes, proactively verify them (run tests, check syntax, etc.).\n"
            f"- Be thorough: if the user asks to modify a feature, find ALL related files.\n"
        )
