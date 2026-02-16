# CCSDK - Multi-Agent Orchestrator

A Python-based multi-agent orchestrator powered by Claude SDK, with support for
Google Gemini and OpenAI (Codex). Command AI agents to perform tasks on specific
directories, chain agents together, or broadcast to all simultaneously.

## Features

- **Multi-agent support**: Claude (Anthropic), Gemini (Google), OpenAI (GPT-4o/Codex)
- **Directory-scoped operations**: Agents operate within a specified working directory
  with path traversal protection
- **Built-in tools**: File read/write, directory listing, file search, content search,
  shell command execution
- **Agent routing**: Direct tasks to specific agents with `@claude`, `@gemini`, `@openai`
- **Broadcasting**: Send the same task to all agents with `@all`
- **Agent chaining**: Pipeline tasks through multiple agents (e.g., Claude writes, Gemini reviews)
- **Interactive REPL** and **single-command** modes

## Quick Start

```bash
# Install
pip install -e .

# Set up API keys
cp .env.example .env
# Edit .env with your API keys

# Interactive mode
ccsdk -d /path/to/your/project

# Single command mode
ccsdk -d ./my-project -e "List all Python files and summarize the project structure"
ccsdk -d ./my-project -a gemini -e "Review the code quality"
```

## Usage

### Interactive Commands

| Command | Description |
|---|---|
| `<message>` | Send to default agent with directory tools |
| `@claude <msg>` | Route to Claude |
| `@gemini <msg>` | Route to Gemini |
| `@openai <msg>` | Route to OpenAI |
| `@all <msg>` | Broadcast to all agents |
| `/chain claude,gemini <msg>` | Chain agents sequentially |
| `/cd <path>` | Change working directory |
| `/agents` | List available agents |
| `/use <agent>` | Switch default agent |
| `/reset` | Clear conversation history |

### Examples

```bash
# Start REPL targeting a project directory
ccsdk -d ~/projects/my-app

# Inside the REPL:
>>> List all files in the src directory
>>> @gemini Explain the architecture of this project
>>> @all What improvements would you suggest for this codebase?
>>> /chain claude,gemini Write unit tests for the auth module, then review them
```

### Programmatic Usage

```python
import asyncio
from pathlib import Path
from ccsdk.config import Config
from ccsdk.orchestrator import Orchestrator

async def main():
    config = Config.load()
    config.working_directory = Path("./my-project")

    orch = Orchestrator(config)

    # Single agent execution
    response = await orch.execute("List all Python files")
    print(response.content)

    # Chain: Claude writes, Gemini reviews
    responses = await orch.chain(
        "Write a README for this project",
        agent_sequence=["claude", "gemini"],
    )
    for r in responses:
        print(f"--- {r.agent_name} ---")
        print(r.content)

asyncio.run(main())
```

## Configuration

Set API keys via environment variables or `.env` file:

```
ANTHROPIC_API_KEY=sk-ant-...
GEMINI_API_KEY=...
OPENAI_API_KEY=sk-...
```

Optional model overrides:

```
CLAUDE_MODEL=claude-sonnet-4-20250514
GEMINI_MODEL=gemini-2.0-flash
OPENAI_MODEL=gpt-4o
```

## Project Structure

```
src/ccsdk/
  __init__.py          # Package init
  __main__.py          # python -m ccsdk entry
  config.py            # Environment-based configuration
  orchestrator.py      # Multi-agent dispatcher & chaining
  cli.py               # Interactive REPL & CLI
  agents/
    base.py            # Abstract base agent & response types
    claude_agent.py    # Anthropic Claude with tool use
    gemini_agent.py    # Google Gemini with function calling
    openai_agent.py    # OpenAI GPT with function calling
  tools/
    directory.py       # Filesystem & command execution tools
```

## License

MIT
