"""Claude agent implementation using the Anthropic SDK."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anthropic

from ccsdk.agents.base import AgentResponse, BaseAgent, ToolCall


class ClaudeAgent(BaseAgent):
    """Agent powered by Anthropic's Claude API with native tool use.

    Designed to behave like Claude Code: reads files, understands context,
    makes precise edits, and verifies changes — all in a multi-step loop.
    """

    def __init__(self, api_key: str, model: str, working_directory: Path) -> None:
        super().__init__(api_key, model, working_directory)
        self.client = anthropic.AsyncAnthropic(api_key=api_key)

    @property
    def name(self) -> str:
        return "claude"

    async def execute(self, instruction: str) -> AgentResponse:
        """Execute a simple instruction without tools."""
        self._conversation_history.append({"role": "user", "content": instruction})

        response = await self.client.messages.create(
            model=self.model,
            max_tokens=16384,
            system=self._build_system_prompt(),
            messages=self._conversation_history,
        )

        assistant_text = self._extract_text(response)
        self._conversation_history.append({"role": "assistant", "content": assistant_text})

        return AgentResponse(
            content=assistant_text,
            agent_name=self.name,
            model=self.model,
            raw_response=response,
        )

    async def execute_with_tools(
        self, instruction: str, tools: list[dict[str, Any]]
    ) -> AgentResponse:
        """Execute an instruction with tool use, handling the full agentic loop.

        The agent can make up to self.max_iterations tool calls, allowing it
        to explore the codebase, plan changes, edit files, and verify — just
        like Claude Code.
        """
        self._conversation_history.append({"role": "user", "content": instruction})

        anthropic_tools = self._convert_tools(tools)
        all_tool_calls: list[ToolCall] = []
        iterations = 0

        while iterations < self.max_iterations:
            iterations += 1

            response = await self.client.messages.create(
                model=self.model,
                max_tokens=16384,
                system=self._build_system_prompt(),
                messages=self._conversation_history,
                tools=anthropic_tools,
            )

            # Collect text and tool_use blocks
            text_parts: list[str] = []
            tool_use_blocks: list[Any] = []

            for block in response.content:
                if block.type == "text":
                    text_parts.append(block.text)
                elif block.type == "tool_use":
                    tool_use_blocks.append(block)

            # If no tool calls, the agent is done
            if not tool_use_blocks:
                final_text = "\n".join(text_parts)
                self._conversation_history.append(
                    {"role": "assistant", "content": final_text}
                )
                return AgentResponse(
                    content=final_text,
                    agent_name=self.name,
                    model=self.model,
                    tool_calls=all_tool_calls,
                    raw_response=response,
                )

            # Record the assistant message with tool_use content
            self._conversation_history.append(
                {"role": "assistant", "content": response.content}
            )

            # Process each tool call
            tool_results = []
            for tool_block in tool_use_blocks:
                tc = ToolCall(name=tool_block.name, arguments=dict(tool_block.input))
                all_tool_calls.append(tc)

                result = await self._run_tool(tool_block.name, tool_block.input, tools)
                tc.result = result

                # Notify callback if set
                if self.on_tool_call:
                    await self.on_tool_call(tool_block.name, dict(tool_block.input), result)

                tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_block.id,
                        "content": result,
                    }
                )

            self._conversation_history.append({"role": "user", "content": tool_results})

            # If stop_reason is "end_turn", the agent chose to stop
            if response.stop_reason == "end_turn":
                final_text = "\n".join(text_parts) if text_parts else "(completed)"
                return AgentResponse(
                    content=final_text,
                    agent_name=self.name,
                    model=self.model,
                    tool_calls=all_tool_calls,
                    raw_response=response,
                )

        # Hit iteration limit
        return AgentResponse(
            content=f"(reached {self.max_iterations} iteration limit — partial work may have been done)",
            agent_name=self.name,
            model=self.model,
            tool_calls=all_tool_calls,
        )

    @staticmethod
    def _extract_text(response: Any) -> str:
        """Extract text content from a Claude response."""
        parts = []
        for block in response.content:
            if block.type == "text":
                parts.append(block.text)
        return "\n".join(parts)

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert generic tool definitions to Anthropic tool format."""
        anthropic_tools = []
        for tool in tools:
            anthropic_tools.append(
                {
                    "name": tool["name"],
                    "description": tool.get("description", ""),
                    "input_schema": tool.get("parameters", {"type": "object", "properties": {}}),
                }
            )
        return anthropic_tools

    @staticmethod
    async def _run_tool(
        name: str, arguments: dict[str, Any], tools: list[dict[str, Any]]
    ) -> str:
        """Execute a tool by name. Delegates to the tool's handler function."""
        for tool in tools:
            if tool["name"] == name and "handler" in tool:
                try:
                    result = await tool["handler"](**arguments)
                    return str(result)
                except Exception as e:
                    return f"Error executing {name}: {e}"
        return f"Unknown tool: {name}"
