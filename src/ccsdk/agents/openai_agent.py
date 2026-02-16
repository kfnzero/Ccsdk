"""OpenAI agent implementation (GPT-4o / Codex)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import openai

from ccsdk.agents.base import AgentResponse, BaseAgent, ToolCall


class OpenAIAgent(BaseAgent):
    """Agent powered by OpenAI's API (GPT-4o, Codex, etc.)."""

    def __init__(self, api_key: str, model: str, working_directory: Path) -> None:
        super().__init__(api_key, model, working_directory)
        self.client = openai.AsyncOpenAI(api_key=api_key)

    @property
    def name(self) -> str:
        return "openai"

    async def execute(self, instruction: str) -> AgentResponse:
        """Execute a simple instruction without tools."""
        self._conversation_history.append({"role": "user", "content": instruction})

        response = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self._build_system_prompt()},
                *self._conversation_history,
            ],
            max_tokens=16384,
        )

        text = response.choices[0].message.content or ""
        self._conversation_history.append({"role": "assistant", "content": text})

        return AgentResponse(
            content=text,
            agent_name=self.name,
            model=self.model,
            raw_response=response,
        )

    async def execute_with_tools(
        self, instruction: str, tools: list[dict[str, Any]]
    ) -> AgentResponse:
        """Execute with tool use via OpenAI function calling."""
        self._conversation_history.append({"role": "user", "content": instruction})
        openai_tools = self._convert_tools(tools)
        all_tool_calls: list[ToolCall] = []
        iterations = 0

        while iterations < self.max_iterations:
            iterations += 1

            response = await self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._build_system_prompt()},
                    *self._conversation_history,
                ],
                tools=openai_tools,
                max_tokens=16384,
            )

            message = response.choices[0].message

            # No tool calls - return final response
            if not message.tool_calls:
                text = message.content or "(completed)"
                self._conversation_history.append({"role": "assistant", "content": text})
                return AgentResponse(
                    content=text,
                    agent_name=self.name,
                    model=self.model,
                    tool_calls=all_tool_calls,
                    raw_response=response,
                )

            # Process tool calls
            self._conversation_history.append(message.model_dump())

            for tool_call in message.tool_calls:
                fn = tool_call.function
                args = json.loads(fn.arguments) if fn.arguments else {}
                tc = ToolCall(name=fn.name, arguments=args)

                result = await self._run_tool(fn.name, args, tools)
                tc.result = result
                all_tool_calls.append(tc)

                if self.on_tool_call:
                    await self.on_tool_call(fn.name, args, result)

                self._conversation_history.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

        return AgentResponse(
            content=f"(reached {self.max_iterations} iteration limit)",
            agent_name=self.name,
            model=self.model,
            tool_calls=all_tool_calls,
        )

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert generic tool definitions to OpenAI tool format."""
        openai_tools = []
        for tool in tools:
            openai_tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool.get("description", ""),
                        "parameters": tool.get("parameters", {"type": "object", "properties": {}}),
                    },
                }
            )
        return openai_tools

    @staticmethod
    async def _run_tool(
        name: str, arguments: dict[str, Any], tools: list[dict[str, Any]]
    ) -> str:
        """Execute a tool by name."""
        for tool in tools:
            if tool["name"] == name and "handler" in tool:
                try:
                    result = await tool["handler"](**arguments)
                    return str(result)
                except Exception as e:
                    return f"Error executing {name}: {e}"
        return f"Unknown tool: {name}"
