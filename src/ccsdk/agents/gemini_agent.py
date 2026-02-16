"""Gemini agent implementation using the Google GenAI SDK."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from ccsdk.agents.base import AgentResponse, BaseAgent, ToolCall


class GeminiAgent(BaseAgent):
    """Agent powered by Google's Gemini API."""

    def __init__(self, api_key: str, model: str, working_directory: Path) -> None:
        super().__init__(api_key, model, working_directory)
        self.client = genai.Client(api_key=api_key)

    @property
    def name(self) -> str:
        return "gemini"

    async def execute(self, instruction: str) -> AgentResponse:
        """Execute a simple instruction without tools."""
        full_prompt = f"{self._build_system_prompt()}\n\nUser request: {instruction}"

        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=full_prompt,
        )

        text = response.text or "(no response)"
        return AgentResponse(
            content=text,
            agent_name=self.name,
            model=self.model,
            raw_response=response,
        )

    async def execute_with_tools(
        self, instruction: str, tools: list[dict[str, Any]]
    ) -> AgentResponse:
        """Execute with tool use via Gemini function calling."""
        gemini_tools = self._convert_tools(tools)
        full_prompt = f"{self._build_system_prompt()}\n\nUser request: {instruction}"

        all_tool_calls: list[ToolCall] = []

        response = await self.client.aio.models.generate_content(
            model=self.model,
            contents=full_prompt,
            config=types.GenerateContentConfig(
                tools=gemini_tools,
            ),
        )

        # Check for function calls in the response
        if response.candidates and response.candidates[0].content:
            for part in response.candidates[0].content.parts:
                if part.function_call:
                    fc = part.function_call
                    tc = ToolCall(name=fc.name, arguments=dict(fc.args or {}))
                    result = await self._run_tool(fc.name, dict(fc.args or {}), tools)
                    tc.result = result
                    all_tool_calls.append(tc)

        text = response.text or "(tool execution completed)"
        return AgentResponse(
            content=text,
            agent_name=self.name,
            model=self.model,
            tool_calls=all_tool_calls,
            raw_response=response,
        )

    @staticmethod
    def _convert_tools(tools: list[dict[str, Any]]) -> list[types.Tool]:
        """Convert generic tool definitions to Gemini tool format."""
        declarations = []
        for tool in tools:
            params = tool.get("parameters", {})
            declarations.append(
                types.FunctionDeclaration(
                    name=tool["name"],
                    description=tool.get("description", ""),
                    parameters=params if params.get("properties") else None,
                )
            )
        return [types.Tool(function_declarations=declarations)]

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
