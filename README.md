# CCSDK - Multi-Agent Orchestrator

A Python-based multi-agent orchestrator powered by Claude SDK, with support for
Google Gemini and OpenAI (Codex). Command AI agents to perform tasks on specific
directories, chain agents together, or broadcast to all simultaneously. Includes
a REST API backend and persistent shell sessions.

## Features

- **Multi-agent support**: Claude (Anthropic), Gemini (Google), OpenAI (GPT-4o/Codex)
- **REST API backend**: FastAPI server with Swagger docs, session management
- **Persistent shell sessions**: Stateful shell that preserves env vars and directory context
- **Directory-scoped operations**: Agents work within a sandboxed directory (path traversal protection)
- **Built-in tools**: File read/write, directory listing, file search, content search, shell execution
- **Agent routing**: Direct tasks to specific agents with `@claude`, `@gemini`, `@openai`
- **Broadcasting**: Send the same task to all agents with `@all`
- **Agent chaining**: Pipeline through multiple agents (e.g., Claude writes code, Gemini reviews)
- **Three interfaces**: Interactive REPL, single-command CLI, REST API server

---

## Quick Start

```bash
# 1. Install
pip install -e .

# 2. Set up API keys
cp .env.example .env
# Edit .env — at minimum set ANTHROPIC_API_KEY

# 3. Pick your interface:
ccsdk -d /path/to/project            # Interactive REPL
ccsdk -d ./project -e "list files"   # Single command
ccsdk serve -d ./project -p 8000     # REST API server
```

---

## Three Ways to Use CCSDK

### 1. Interactive REPL (CLI)

```bash
ccsdk -d ~/projects/my-app
```

This starts an interactive session. You type commands, agents respond:

```
>>> List all Python files and explain the architecture
>>> @gemini Review this project's test coverage
>>> @all What improvements would you suggest?
>>> /chain claude,gemini Write a login feature, then review the code
>>> /shell git status
>>> /cd ~/another-project
```

### 2. Single-Command Mode

Run one instruction and get the result, useful for scripts and CI:

```bash
# Use default agent (Claude)
ccsdk -d ./my-project -e "Find all TODO comments and list them"

# Use a specific agent
ccsdk -d ./my-project -a gemini -e "Review code quality of src/"

# Pipe output
ccsdk -d ./api -e "Generate an OpenAPI spec" > openapi.json
```

### 3. REST API Server

Start the server:

```bash
ccsdk serve -d ~/projects/my-app -p 8000
# Opens at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

Then call from anywhere — curl, frontend, another service:

```bash
# Execute a task with Claude
curl -X POST http://localhost:8000/execute \
  -H "Content-Type: application/json" \
  -d '{"instruction": "List all Python files and summarize the project"}'

# Use a specific agent
curl -X POST http://localhost:8000/execute \
  -H "Content-Type: application/json" \
  -d '{"instruction": "Review code quality", "agent": "gemini"}'

# Broadcast to all agents
curl -X POST http://localhost:8000/broadcast \
  -H "Content-Type: application/json" \
  -d '{"instruction": "What are the top 3 improvements for this codebase?"}'

# Chain: Claude writes, Gemini reviews
curl -X POST http://localhost:8000/chain \
  -H "Content-Type: application/json" \
  -d '{"instruction": "Write unit tests for auth module", "agents": ["claude", "gemini"]}'

# Run a shell command directly (no agent)
curl -X POST http://localhost:8000/shell \
  -H "Content-Type: application/json" \
  -d '{"command": "git log --oneline -10"}'
```

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/agents` | List all configured agents |
| `POST` | `/execute` | Run an instruction on one agent |
| `POST` | `/broadcast` | Send to all agents simultaneously |
| `POST` | `/chain` | Pipeline through agents in order |
| `POST` | `/shell` | Run a raw shell command |
| `POST` | `/sessions` | Create a new session (isolated conversation) |
| `GET` | `/sessions/{id}` | Get session info |
| `DELETE` | `/sessions/{id}` | Delete a session |
| `POST` | `/sessions/{id}/reset` | Clear conversation history |

### Session Management

Sessions allow isolated conversations. Different sessions maintain separate
conversation histories and can target different working directories:

```bash
# Create a new session
curl -X POST "http://localhost:8000/sessions?working_directory=/home/user/project-b"
# Returns: {"session_id": "a1b2c3d4", ...}

# Use that session
curl -X POST "http://localhost:8000/execute?session_id=a1b2c3d4" \
  -H "Content-Type: application/json" \
  -d '{"instruction": "Analyze this codebase"}'
```

---

## Interactive REPL Commands

| Command | Description |
|---|---|
| `<message>` | Send to default agent with directory tools |
| `@claude <msg>` | Route to Claude |
| `@gemini <msg>` | Route to Gemini |
| `@openai <msg>` | Route to OpenAI |
| `@all <msg>` | Broadcast to all agents |
| `/chain a,b <msg>` | Chain through agents sequentially |
| `/shell <cmd>` | Run a raw shell command (persistent session) |
| `/cd <path>` | Change working directory |
| `/agents` | List available agents and models |
| `/use <agent>` | Switch default agent |
| `/reset` | Clear all conversation history |
| `/help` | Show help |
| `/quit` | Exit |

---

## How the Pieces Fit Together

```
┌─────────────────────────────────────────────────────────────┐
│                     Your Application                        │
│  (CLI REPL  /  ccsdk -e "..."  /  curl to REST API)        │
└─────────────┬───────────────────────────────┬───────────────┘
              │                               │
       ┌──────▼──────┐                ┌───────▼────────┐
       │   cli.py    │                │    api.py      │
       │  (argparse  │                │   (FastAPI     │
       │   + REPL)   │                │    server)     │
       └──────┬──────┘                └───────┬────────┘
              │                               │
              └───────────┬───────────────────┘
                          │
                ┌─────────▼──────────┐
                │   orchestrator.py  │
                │  (route / chain /  │
                │   broadcast)       │
                └────┬────┬────┬─────┘
                     │    │    │
           ┌─────────┘    │    └──────────┐
           │              │               │
    ┌──────▼──────┐ ┌─────▼─────┐ ┌──────▼──────┐
    │ ClaudeAgent │ │GeminiAgent│ │ OpenAIAgent │
    │ (Anthropic  │ │ (Google   │ │ (OpenAI     │
    │  SDK)       │ │  GenAI)   │ │  SDK)       │
    └──────┬──────┘ └─────┬─────┘ └──────┬──────┘
           │              │               │
           └──────────────┼───────────────┘
                          │
               ┌──────────▼──────────┐
               │  DirectoryTools     │
               │  (read/write/search │
               │   /list/shell)      │
               └─────────────────────┘
               ┌──────────────────────┐
               │    ShellSession      │
               │  (persistent shell,  │
               │   streaming output)  │
               └──────────────────────┘
```

**Data flow:**
1. You issue a command (via REPL, `-e` flag, or HTTP POST)
2. The CLI or API layer passes it to the **Orchestrator**
3. The Orchestrator routes to the right agent(s) — or broadcasts/chains
4. Each agent calls the AI provider API (Anthropic/Google/OpenAI)
5. Agents use **DirectoryTools** to read files, write files, search, and run commands
6. The response flows back to you

---

## Programmatic Usage (Python)

```python
import asyncio
from pathlib import Path
from ccsdk.config import Config
from ccsdk.orchestrator import Orchestrator

async def main():
    config = Config.load()
    config.working_directory = Path("./my-project")

    orch = Orchestrator(config)

    # Single agent
    response = await orch.execute("List all Python files")
    print(response.content)

    # Specify agent
    response = await orch.execute("Review this code", agent_name="gemini")

    # Broadcast to all
    results = await orch.broadcast("Suggest improvements")
    for name, resp in results.items():
        print(f"--- {name} ---")
        print(resp.content)

    # Chain: Claude writes, Gemini reviews
    responses = await orch.chain(
        "Write unit tests for the auth module",
        agent_sequence=["claude", "gemini"],
    )
    for r in responses:
        print(f"=== {r.agent_name} ===")
        print(r.content)

asyncio.run(main())
```

### Using ShellSession directly

```python
from ccsdk.shell import ShellSession
from pathlib import Path

async def run_shell():
    session = ShellSession(Path("./my-project"))
    await session.start()

    r1 = await session.run("echo $PWD")
    print(r1.stdout)

    r2 = await session.run("export MY_VAR=hello")
    r3 = await session.run("echo $MY_VAR")  # prints "hello" — state persists!
    print(r3.stdout)

    await session.stop()
```

---

## Configuration

Set API keys via environment variables or `.env` file:

```bash
# Required: at least one
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=...
OPENAI_API_KEY=sk-...

# Optional: override default models
CLAUDE_MODEL=claude-sonnet-4-20250514
GEMINI_MODEL=gemini-2.0-flash
OPENAI_MODEL=gpt-4o
```

Only agents with valid API keys are activated. You can start with just one.

---

## Project Structure

```
src/ccsdk/
  __init__.py          # Package init & version
  __main__.py          # python -m ccsdk entry point
  config.py            # Environment-based configuration
  orchestrator.py      # Multi-agent router, broadcaster, chainer
  cli.py               # REPL + single-command + `serve` subcommand
  api.py               # FastAPI REST API with session management
  shell.py             # Persistent shell session with streaming
  agents/
    base.py            # Abstract BaseAgent, AgentResponse, ToolCall
    claude_agent.py    # Anthropic Claude with tool-use loop
    gemini_agent.py    # Google Gemini with function calling
    openai_agent.py    # OpenAI GPT-4o with function calling
  tools/
    directory.py       # Sandboxed filesystem & command execution tools
```

## License

MIT
