"""Interactive CLI for the multi-agent orchestrator."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from ccsdk.config import Config
from ccsdk.orchestrator import Orchestrator

console = Console()


def parse_command(user_input: str) -> tuple[str, str]:
    """Parse a user input line into (command, arguments).

    Special prefixes:
        @claude <msg>   - route to Claude
        @gemini <msg>   - route to Gemini
        @openai <msg>   - route to OpenAI
        @all <msg>      - broadcast to all agents
        /chain a,b <msg> - chain through agents a then b
        /cd <path>      - change working directory
        /agents         - list available agents
        /use <agent>    - switch default agent
        /reset          - reset conversation history
        /help           - show help
        /quit           - exit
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
        tools_used = ", ".join(tc.name for tc in resp.tool_calls)
        title += f" | tools: {tools_used}"

    console.print(Panel(Markdown(resp.content), title=title, border_style="cyan"))


def show_help() -> None:
    """Display help information."""
    help_text = Table(title="Commands", show_header=True)
    help_text.add_column("Command", style="green")
    help_text.add_column("Description")

    commands = [
        ("<message>", "Send to default agent with directory tools"),
        ("@claude <msg>", "Send to Claude specifically"),
        ("@gemini <msg>", "Send to Gemini specifically"),
        ("@openai <msg>", "Send to OpenAI specifically"),
        ("@all <msg>", "Broadcast to all agents"),
        ("/chain a,b <msg>", "Chain through agents sequentially"),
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
    console.print(
        Panel(
            f"[bold]CCSDK Multi-Agent Orchestrator[/bold]\n"
            f"Working directory: [cyan]{orchestrator.config.working_directory}[/cyan]\n"
            f"Available agents: [green]{', '.join(orchestrator.available_agents()) or 'none'}[/green]\n"
            f"Default agent: [yellow]{orchestrator.default_agent or 'none'}[/yellow]\n\n"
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
                console.print(f"Working directory: [cyan]{new_path}[/cyan]")
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
            continue

        if cmd == "/reset":
            orchestrator.reset_all()
            console.print("Conversation history cleared.")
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
                with console.status("Processing chain..."):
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
                    with console.status("Waiting for all agents..."):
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
            with console.status(
                f"[cyan]{agent_name or orchestrator.default_agent}[/cyan] is thinking..."
            ):
                response = await orchestrator.execute(message, agent_name=agent_name)
            print_response(response)
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="CCSDK - Multi-agent orchestrator",
    )
    parser.add_argument(
        "-d", "--directory",
        type=str,
        default=".",
        help="Working directory for agent operations (default: current directory)",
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

    args = parser.parse_args()

    config = Config.load(env_file=args.env)
    config.working_directory = Path(args.directory).expanduser().resolve()

    orchestrator = Orchestrator(config)

    if args.execute:
        # Non-interactive: run a single command
        async def run_once():
            try:
                response = await orchestrator.execute(
                    args.execute, agent_name=args.agent
                )
                print_response(response)
            except Exception as e:
                console.print(f"[red]Error: {e}[/red]")
                sys.exit(1)

        asyncio.run(run_once())
    else:
        # Interactive REPL
        asyncio.run(run_repl(orchestrator))


if __name__ == "__main__":
    main()
