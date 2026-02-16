"""Multi-agent orchestrator that dispatches tasks to different AI agents."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from ccsdk.agents.base import AgentResponse, BaseAgent
from ccsdk.agents.claude_agent import ClaudeAgent
from ccsdk.agents.gemini_agent import GeminiAgent
from ccsdk.agents.openai_agent import OpenAIAgent
from ccsdk.config import Config
from ccsdk.tools.directory import DirectoryTools


class Orchestrator:
    """Central dispatcher that manages multiple agents and routes tasks."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.agents: dict[str, BaseAgent] = {}
        self.directory_tools: DirectoryTools | None = None
        self.default_agent: str = ""
        self._setup_agents()

    def _setup_agents(self) -> None:
        """Initialize available agents based on configuration."""
        wd = self.config.working_directory

        if self.config.claude.enabled:
            self.agents["claude"] = ClaudeAgent(
                api_key=self.config.claude.api_key,
                model=self.config.claude.model,
                working_directory=wd,
            )
        if self.config.gemini.enabled:
            self.agents["gemini"] = GeminiAgent(
                api_key=self.config.gemini.api_key,
                model=self.config.gemini.model,
                working_directory=wd,
            )
        if self.config.openai.enabled:
            self.agents["openai"] = OpenAIAgent(
                api_key=self.config.openai.api_key,
                model=self.config.openai.model,
                working_directory=wd,
            )

        # Set default agent priority: claude > gemini > openai
        for name in ("claude", "gemini", "openai"):
            if name in self.agents:
                self.default_agent = name
                break

        # Set up directory tools
        self.directory_tools = DirectoryTools(wd)

    def set_working_directory(self, path: Path) -> None:
        """Change the working directory for all agents and tools."""
        resolved = path.resolve()
        if not resolved.is_dir():
            raise ValueError(f"Not a directory: {resolved}")

        self.config.working_directory = resolved
        self.directory_tools = DirectoryTools(resolved)

        for agent in self.agents.values():
            agent.working_directory = resolved

    def available_agents(self) -> list[str]:
        """Return names of all configured agents."""
        return list(self.agents.keys())

    async def execute(
        self,
        instruction: str,
        agent_name: str | None = None,
        use_tools: bool = True,
    ) -> AgentResponse:
        """Execute an instruction using the specified (or default) agent.

        Args:
            instruction: The task or question for the agent.
            agent_name: Which agent to use. None means use default.
            use_tools: Whether to provide directory tools to the agent.
        """
        name = agent_name or self.default_agent
        if not name:
            raise RuntimeError("No agents configured. Set at least one API key.")

        agent = self.agents.get(name)
        if agent is None:
            available = ", ".join(self.agents.keys())
            raise ValueError(f"Agent '{name}' not available. Available: {available}")

        if use_tools and self.directory_tools:
            tools = self.directory_tools.get_tool_definitions()
            return await agent.execute_with_tools(instruction, tools)
        else:
            return await agent.execute(instruction)

    async def broadcast(
        self, instruction: str, use_tools: bool = False
    ) -> dict[str, AgentResponse]:
        """Send the same instruction to ALL agents concurrently.

        Useful for getting diverse perspectives or comparing outputs.
        """
        tasks = {
            name: self.execute(instruction, agent_name=name, use_tools=use_tools)
            for name in self.agents
        }
        results = {}
        for name, coro in tasks.items():
            try:
                results[name] = await coro
            except Exception as e:
                results[name] = AgentResponse(
                    content=f"Error: {e}",
                    agent_name=name,
                    model=self.agents[name].model,
                )
        return results

    async def chain(
        self,
        instruction: str,
        agent_sequence: list[str],
        use_tools: bool = True,
    ) -> list[AgentResponse]:
        """Execute a task through a chain of agents sequentially.

        Each agent receives the original instruction plus the previous agent's output.
        Useful for review pipelines: e.g. Claude writes code, Gemini reviews it.
        """
        responses: list[AgentResponse] = []
        accumulated_context = instruction

        for name in agent_sequence:
            if name not in self.agents:
                raise ValueError(f"Agent '{name}' not available")

            if responses:
                prev = responses[-1]
                accumulated_context = (
                    f"Original task: {instruction}\n\n"
                    f"Previous agent ({prev.agent_name}) output:\n{prev.content}\n\n"
                    f"Please continue or review the above work."
                )

            response = await self.execute(
                accumulated_context, agent_name=name, use_tools=use_tools
            )
            responses.append(response)

        return responses

    def reset_all(self) -> None:
        """Reset conversation history for all agents."""
        for agent in self.agents.values():
            agent.reset_conversation()
