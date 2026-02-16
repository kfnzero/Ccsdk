"""REST API backend powered by FastAPI.

Start the server:
    ccsdk serve --port 8000 -d /path/to/project

Or programmatically:
    from ccsdk.api import create_app
    app = create_app(config)
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ccsdk.config import Config
from ccsdk.orchestrator import Orchestrator


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ExecuteRequest(BaseModel):
    """Execute a single instruction on one agent."""
    instruction: str
    agent: str | None = Field(None, description="Agent name (claude/gemini/openai). Null = default.")
    use_tools: bool = Field(True, description="Give the agent filesystem/shell tools.")
    working_directory: str | None = Field(None, description="Override working directory for this request.")


class BroadcastRequest(BaseModel):
    """Send the same instruction to all agents."""
    instruction: str
    use_tools: bool = False


class ChainRequest(BaseModel):
    """Chain an instruction through multiple agents sequentially."""
    instruction: str
    agents: list[str] = Field(..., description="Ordered list of agent names.")
    use_tools: bool = True


class ShellRequest(BaseModel):
    """Run a shell command in the working directory."""
    command: str
    working_directory: str | None = None


class ToolCallOut(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: str | None = None


class AgentResponseOut(BaseModel):
    content: str
    agent_name: str
    model: str
    tool_calls: list[ToolCallOut] = []


class SessionInfo(BaseModel):
    session_id: str
    working_directory: str
    available_agents: list[str]
    default_agent: str


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

def create_app(config: Config | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""

    if config is None:
        config = Config.load()

    app = FastAPI(
        title="CCSDK API",
        description="Multi-agent orchestrator REST API",
        version="0.1.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Per-session orchestrators keyed by session_id.
    # The "default" session is created at startup.
    sessions: dict[str, Orchestrator] = {}

    def _get_or_create_session(session_id: str | None = None) -> tuple[str, Orchestrator]:
        if session_id and session_id in sessions:
            return session_id, sessions[session_id]
        sid = session_id or "default"
        if sid not in sessions:
            sessions[sid] = Orchestrator(config)
        return sid, sessions[sid]

    # ------------------------------------------------------------------
    # Endpoints
    # ------------------------------------------------------------------

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/sessions", response_model=SessionInfo)
    async def create_session(working_directory: str | None = None):
        """Create a new orchestrator session."""
        sid = str(uuid.uuid4())[:8]
        cfg = Config.load()
        if working_directory:
            cfg.working_directory = Path(working_directory).expanduser().resolve()
        sessions[sid] = Orchestrator(cfg)
        orch = sessions[sid]
        return SessionInfo(
            session_id=sid,
            working_directory=str(orch.config.working_directory),
            available_agents=orch.available_agents(),
            default_agent=orch.default_agent,
        )

    @app.get("/sessions/{session_id}", response_model=SessionInfo)
    async def get_session(session_id: str):
        if session_id not in sessions:
            raise HTTPException(404, f"Session {session_id} not found")
        orch = sessions[session_id]
        return SessionInfo(
            session_id=session_id,
            working_directory=str(orch.config.working_directory),
            available_agents=orch.available_agents(),
            default_agent=orch.default_agent,
        )

    @app.delete("/sessions/{session_id}")
    async def delete_session(session_id: str):
        if session_id not in sessions:
            raise HTTPException(404, f"Session {session_id} not found")
        del sessions[session_id]
        return {"deleted": session_id}

    @app.get("/agents")
    async def list_agents():
        """List all configured agents (from default session)."""
        _, orch = _get_or_create_session("default")
        agents = []
        for name, agent in orch.agents.items():
            agents.append({
                "name": name,
                "model": agent.model,
                "is_default": name == orch.default_agent,
            })
        return {"agents": agents}

    @app.post("/execute", response_model=AgentResponseOut)
    async def execute(req: ExecuteRequest, session_id: str = "default"):
        """Execute an instruction on a single agent."""
        sid, orch = _get_or_create_session(session_id)

        if req.working_directory:
            try:
                orch.set_working_directory(Path(req.working_directory).expanduser())
            except ValueError as e:
                raise HTTPException(400, str(e))

        try:
            resp = await orch.execute(
                req.instruction,
                agent_name=req.agent,
                use_tools=req.use_tools,
            )
        except (RuntimeError, ValueError) as e:
            raise HTTPException(400, str(e))

        return AgentResponseOut(
            content=resp.content,
            agent_name=resp.agent_name,
            model=resp.model,
            tool_calls=[
                ToolCallOut(name=tc.name, arguments=tc.arguments, result=tc.result)
                for tc in resp.tool_calls
            ],
        )

    @app.post("/broadcast")
    async def broadcast(req: BroadcastRequest, session_id: str = "default"):
        """Broadcast an instruction to all agents."""
        _, orch = _get_or_create_session(session_id)
        results = await orch.broadcast(req.instruction, use_tools=req.use_tools)
        return {
            name: AgentResponseOut(
                content=r.content,
                agent_name=r.agent_name,
                model=r.model,
                tool_calls=[
                    ToolCallOut(name=tc.name, arguments=tc.arguments, result=tc.result)
                    for tc in r.tool_calls
                ],
            ).model_dump()
            for name, r in results.items()
        }

    @app.post("/chain")
    async def chain(req: ChainRequest, session_id: str = "default"):
        """Chain an instruction through multiple agents."""
        _, orch = _get_or_create_session(session_id)
        try:
            responses = await orch.chain(
                req.instruction,
                agent_sequence=req.agents,
                use_tools=req.use_tools,
            )
        except ValueError as e:
            raise HTTPException(400, str(e))

        return {
            "steps": [
                AgentResponseOut(
                    content=r.content,
                    agent_name=r.agent_name,
                    model=r.model,
                    tool_calls=[
                        ToolCallOut(name=tc.name, arguments=tc.arguments, result=tc.result)
                        for tc in r.tool_calls
                    ],
                ).model_dump()
                for r in responses
            ]
        }

    @app.post("/shell")
    async def shell(req: ShellRequest, session_id: str = "default"):
        """Run a raw shell command in the working directory (no agent involved)."""
        _, orch = _get_or_create_session(session_id)
        if not orch.directory_tools:
            raise HTTPException(500, "Directory tools not initialized")

        if req.working_directory:
            try:
                orch.set_working_directory(Path(req.working_directory).expanduser())
            except ValueError as e:
                raise HTTPException(400, str(e))

        result = await orch.directory_tools.run_command(req.command)
        return {
            "command": req.command,
            "working_directory": str(orch.config.working_directory),
            "output": result,
        }

    @app.post("/sessions/{session_id}/reset")
    async def reset_session(session_id: str):
        """Reset all agent conversation histories for a session."""
        if session_id not in sessions:
            raise HTTPException(404, f"Session {session_id} not found")
        sessions[session_id].reset_all()
        return {"reset": session_id}

    # Create default session on startup
    _get_or_create_session("default")

    return app
