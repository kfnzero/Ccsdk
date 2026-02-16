"""Interactive CLI and REST API server launcher for the multi-agent orchestrator."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.live import Live
from rich.text import Text

from ccsdk.config import Config
from ccsdk.orchestrator import Orchestrator

console = Console()


# ------------------------------------------------------------------
# Tool call descriptions for human-friendly display
# ------------------------------------------------------------------

_TOOL_LABELS = {
    "project_tree": "Exploring project structure",
    "read_file": "Reading {path}",
    "edit_file": "Editing {path}",
    "write_file": "Writing {path}",
    "list_directory": "Listing {path}",
    "search_files": "Searching for {pattern}",
    "search_content": "Searching for '{text}'",
    "run_command": "Running: {command}",
}


def _describe_tool_call(name: str, args: dict[str, Any]) -> str:
    """Build a human-readable one-liner describing a tool call."""
    template = _TOOL_LABELS.get(name, name)
    try:
        # Truncate long values for display
        display_args = {}
        for k, v in args.items():
            s = str(v)
            display_args[k] = s[:80] + "..." if len(s) > 80 else s
        return template.format(**display_args)
    except (KeyError, IndexError):
        return name


def parse_command(user_input: str) -> tuple[str, str]:
    """Parse a user input line into (command, arguments).

    Special prefixes:
        @claude <msg>    - route to Claude
        @gemini <msg>    - route to Gemini
        @openai <msg>    - route to OpenAI
        @all <msg>       - broadcast to all agents
        /chain a,b <msg> - chain through agents a then b
        /cd <path>       - change working directory
        /agents          - list available agents
        /use <agent>     - switch default agent
        /reset           - reset conversation history
        /shell <cmd>     - run a raw shell command
        /help            - show help
        /quit            - exit
    """
    stripped = user_input.strip()
    if not stripped:
        return "", ""

    if stripped.startswith("@"):
        parts = stripped.split(None, 1)
        agent = parts[0][1:]  # remove @
        msg = parts[1] if len(parts) > 1 else ""
        return f"@{agent}", msg

    if stripped.startswith("/"):
        parts = stripped.split(None, 1)
        cmd = parts[0]
        args = parts[1] if len(parts) > 1 else ""
        return cmd, args

    return "message", stripped


def print_response(resp) -> None:
    """Pretty-print an agent response."""
    title = f"{resp.agent_name} ({resp.model})"
    if resp.tool_calls:
        title += f" | {len(resp.tool_calls)} tool calls"

    console.print(Panel(Markdown(resp.content), title=title, border_style="cyan"))

    # Show a summary of what tools did
    if resp.tool_calls:
        edits = [tc for tc in resp.tool_calls if tc.name in ("edit_file", "write_file")]
        commands = [tc for tc in resp.tool_calls if tc.name == "run_command"]
        reads = [tc for tc in resp.tool_calls if tc.name == "read_file"]
        parts = []
        if edits:
            files = {tc.arguments.get("path", "?") for tc in edits}
            parts.append(f"modified {len(files)} file(s): {', '.join(sorted(files))}")
        if commands:
            parts.append(f"ran {len(commands)} command(s)")
        if reads:
            parts.append(f"read {len(reads)} file(s)")
        if parts:
            console.print(f"  [dim]{' | '.join(parts)}[/dim]")


def show_help() -> None:
    """Display help information."""
    help_text = Table(title="Commands", show_header=True)
    help_text.add_column("Command", style="green")
    help_text.add_column("Description")

    commands = [
        ("<message>", "Send to default agent — it will read/edit project files"),
        ("@claude <msg>", "Send to Claude specifically"),
        ("@gemini <msg>", "Send to Gemini specifically"),
        ("@openai <msg>", "Send to OpenAI specifically"),
        ("@all <msg>", "Broadcast to all agents"),
        ("/chain a,b <msg>", "Chain through agents sequentially"),
        ("/shell <cmd>", "Run a raw shell command directly"),
        ("/cd <path>", "Change working directory"),
        ("/agents", "List available agents"),
        ("/use <agent>", "Switch default agent"),
        ("/reset", "Reset all conversation history"),
        ("/help", "Show this help"),
        ("/quit", "Exit"),
    ]
    for cmd, desc in commands:
        help_text.add_row(cmd, desc)

    console.print(help_text)


async def run_repl(orchestrator: Orchestrator) -> None:
    """Run the interactive REPL loop."""
    from ccsdk.shell import ShellSession

    shell_session = ShellSession(orchestrator.config.working_directory)

    # Wire up tool call callback for real-time display
    tool_call_count = 0

    async def _on_tool_call(name: str, args: dict[str, Any], result: str) -> None:
        nonlocal tool_call_count
        tool_call_count += 1
        desc = _describe_tool_call(name, args)
        # Show tool activity inline
        console.print(f"  [dim][{tool_call_count}] {desc}[/dim]")

    for agent in orchestrator.agents.values():
        agent.on_tool_call = _on_tool_call

    console.print(
        Panel(
            f"[bold]CCSDK Multi-Agent Orchestrator[/bold]\n"
            f"Working directory: [cyan]{orchestrator.config.working_directory}[/cyan]\n"
            f"Available agents: [green]{', '.join(orchestrator.available_agents()) or 'none'}[/green]\n"
            f"Default agent: [yellow]{orchestrator.default_agent or 'none'}[/yellow]\n\n"
            f"Agents will read and modify files in this project.\n"
            f"Type [bold]/help[/bold] for commands, [bold]/quit[/bold] to exit.",
            title="Welcome",
            border_style="blue",
        )
    )

    if not orchestrator.available_agents():
        console.print(
            "[red]No agents configured! Set API keys in .env or environment.[/red]"
        )
        console.print("See .env.example for required variables.")
        return

    while True:
        try:
            user_input = console.input("\n[bold green]>>> [/bold green]")
        except (EOFError, KeyboardInterrupt):
            console.print("\nGoodbye!")
            break

        cmd, args = parse_command(user_input)

        if not cmd:
            continue

        if cmd == "/quit":
            console.print("Goodbye!")
            await shell_session.stop()
            break

        if cmd == "/help":
            show_help()
            continue

        if cmd == "/agents":
            table = Table(title="Agents")
            table.add_column("Name")
            table.add_column("Model")
            table.add_column("Default")
            for name, agent in orchestrator.agents.items():
                is_default = "Yes" if name == orchestrator.default_agent else ""
                table.add_row(name, agent.model, is_default)
            console.print(table)
            continue

        if cmd == "/use":
            if args in orchestrator.agents:
                orchestrator.default_agent = args
                console.print(f"Default agent set to [yellow]{args}[/yellow]")
            else:
                console.print(f"[red]Unknown agent: {args}[/red]")
            continue

        if cmd == "/cd":
            try:
                new_path = Path(args).expanduser().resolve()
                orchestrator.set_working_directory(new_path)
                shell_session.working_directory = new_path
                console.print(f"Working directory: [cyan]{new_path}[/cyan]")
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
            continue

        if cmd == "/reset":
            orchestrator.reset_all()
            console.print("Conversation history cleared.")
            continue

        if cmd == "/shell":
            if not args:
                console.print("[red]Usage: /shell <command>[/red]")
                continue
            try:
                result = await shell_session.run(args)
                if result.stdout:
                    console.print(result.stdout)
                if result.stderr:
                    console.print(f"[red]{result.stderr}[/red]")
                if result.exit_code != 0:
                    console.print(f"[dim]exit code: {result.exit_code}[/dim]")
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
            continue

        if cmd == "/chain":
            parts = args.split(None, 1)
            if len(parts) < 2:
                console.print("[red]Usage: /chain agent1,agent2 <message>[/red]")
                continue
            agent_names = [a.strip() for a in parts[0].split(",")]
            message = parts[1]

            console.print(f"Chaining through: [yellow]{' -> '.join(agent_names)}[/yellow]")
            try:
                tool_call_count = 0
                responses = await orchestrator.chain(message, agent_names)
                for resp in responses:
                    print_response(resp)
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
            continue

        # Route to specific agent or broadcast
        agent_name = None
        message = args

        if cmd.startswith("@"):
            target = cmd[1:]
            if target == "all":
                console.print("Broadcasting to all agents...")
                try:
                    tool_call_count = 0
                    results = await orchestrator.broadcast(message)
                    for resp in results.values():
                        print_response(resp)
                except Exception as e:
                    console.print(f"[red]Error: {e}[/red]")
                continue
            else:
                agent_name = target
                message = args
        elif cmd == "message":
            message = args

        if not message:
            continue

        try:
            agent_label = agent_name or orchestrator.default_agent
            console.print(f"[dim]{agent_label} is working...[/dim]")
            tool_call_count = 0
            response = await orchestrator.execute(message, agent_name=agent_name)
            print_response(response)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


def main() -> None:
    """CLI entry point with subcommands."""
    parser = argparse.ArgumentParser(
        description="CCSDK - Multi-agent orchestrator that modifies project files",
    )
    subparsers = parser.add_subparsers(dest="command")

    # --- Default (REPL / single-exec) ---
    parser.add_argument(
        "-d", "--directory",
        type=str,
        default=".",
        help="Target project directory (default: current directory)",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Path to .env file",
    )
    parser.add_argument(
        "-e", "--execute",
        type=str,
        default=None,
        help="Execute a single command and exit (non-interactive mode)",
    )
    parser.add_argument(
        "-a", "--agent",
        type=str,
        default=None,
        help="Agent to use (claude, gemini, openai)",
    )

    # --- serve subcommand ---
    serve_parser = subparsers.add_parser("serve", help="Start the REST API server")
    serve_parser.add_argument(
        "-d", "--directory",
        type=str,
        default=".",
        help="Target project directory",
    )
    serve_parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Path to .env file",
    )
    serve_parser.add_argument(
        "-p", "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000)",
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)",
    )
    serve_parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development",
    )

    args = parser.parse_args()

    if args.command == "serve":
        _run_server(args)
    elif args.execute:
        _run_once(args)
    else:
        _run_repl(args)


def _run_server(args) -> None:
    """Start the FastAPI server."""
    import uvicorn

    from ccsdk.api import create_app
    from ccsdk.config import Config

    config = Config.load(env_file=args.env)
    config.working_directory = Path(args.directory).expanduser().resolve()

    app = create_app(config)

    console.print(
        Panel(
            f"[bold]CCSDK REST API Server[/bold]\n"
            f"Target project: [cyan]{config.working_directory}[/cyan]\n"
            f"Listening on: [green]http://{args.host}:{args.port}[/green]\n"
            f"API docs: [green]http://{args.host}:{args.port}/docs[/green]\n"
            f"Available agents: [yellow]{', '.join(config.available_agents()) or 'none'}[/yellow]",
            title="Server Starting",
            border_style="blue",
        )
    )

    uvicorn.run(app, host=args.host, port=args.port, reload=args.reload)


def _run_once(args) -> None:
    """Execute a single command and exit."""
    config = Config.load(env_file=args.env)
    config.working_directory = Path(args.directory).expanduser().resolve()
    orchestrator = Orchestrator(config)

    async def _exec():
        try:
            response = await orchestrator.execute(
                args.execute, agent_name=args.agent
            )
            print_response(response)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
            sys.exit(1)

    asyncio.run(_exec())


def _run_repl(args) -> None:
    """Start the interactive REPL."""
    config = Config.load(env_file=args.env)
    config.working_directory = Path(args.directory).expanduser().resolve()
    orchestrator = Orchestrator(config)
    asyncio.run(run_repl(orchestrator))


if __name__ == "__main__":
    main()
