"""Enhanced shell module with persistent sessions and streaming output."""

from __future__ import annotations

import asyncio
import os
import signal
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator


@dataclass
class ShellResult:
    """Result from a shell command execution."""
    command: str
    stdout: str
    stderr: str
    exit_code: int
    working_directory: str

    @property
    def output(self) -> str:
        """Combined stdout + stderr."""
        parts = [self.stdout]
        if self.stderr:
            parts.append(f"[stderr]\n{self.stderr}")
        if self.exit_code != 0:
            parts.append(f"[exit code: {self.exit_code}]")
        return "\n".join(parts)


class ShellSession:
    """A persistent shell session that maintains environment and state.

    Unlike DirectoryTools.run_command which spawns a new shell per command,
    ShellSession keeps a running shell process so that environment variables,
    aliases, and directory changes persist across commands.
    """

    def __init__(self, working_directory: Path, shell: str | None = None) -> None:
        self.working_directory = working_directory.resolve()
        self.shell = shell or os.environ.get("SHELL", "/bin/bash")
        self._process: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self.history: list[ShellResult] = []

    async def start(self) -> None:
        """Start the persistent shell process."""
        if self._process and self._process.returncode is None:
            return  # already running

        self._process = await asyncio.create_subprocess_exec(
            self.shell, "-i",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(self.working_directory),
            env={**os.environ, "PS1": ""},  # suppress prompt noise
        )

    async def run(self, command: str) -> ShellResult:
        """Execute a command and return the result.

        Uses a marker-based protocol to detect when the command finishes:
        we append `echo __CCSDK_DONE_$?__` after the user's command, then
        read until we see that marker.
        """
        async with self._lock:
            if not self._process or self._process.returncode is not None:
                # Fallback to one-shot execution if persistent shell is dead
                return await self._run_oneshot(command)

            marker = "__CCSDK_DONE__"
            full_cmd = f"{command}\necho {marker}$?\n"

            assert self._process.stdin is not None
            assert self._process.stdout is not None

            self._process.stdin.write(full_cmd.encode())
            await self._process.stdin.drain()

            stdout_lines: list[str] = []
            exit_code = 0

            while True:
                line_bytes = await self._process.stdout.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode(errors="replace").rstrip("\n")
                if line.startswith(marker):
                    exit_code_str = line[len(marker):]
                    exit_code = int(exit_code_str) if exit_code_str.isdigit() else 0
                    break
                stdout_lines.append(line)

            result = ShellResult(
                command=command,
                stdout="\n".join(stdout_lines),
                stderr="",
                exit_code=exit_code,
                working_directory=str(self.working_directory),
            )
            self.history.append(result)
            return result

    async def run_stream(self, command: str) -> AsyncIterator[str]:
        """Execute a command and yield output lines as they arrive."""
        async with self._lock:
            if not self._process or self._process.returncode is not None:
                result = await self._run_oneshot(command)
                for line in result.output.splitlines():
                    yield line
                return

            marker = "__CCSDK_DONE__"
            full_cmd = f"{command}\necho {marker}$?\n"

            assert self._process.stdin is not None
            assert self._process.stdout is not None

            self._process.stdin.write(full_cmd.encode())
            await self._process.stdin.drain()

            while True:
                line_bytes = await self._process.stdout.readline()
                if not line_bytes:
                    break
                line = line_bytes.decode(errors="replace").rstrip("\n")
                if line.startswith(marker):
                    break
                yield line

    async def _run_oneshot(self, command: str) -> ShellResult:
        """Fallback: run a command in a fresh subprocess."""
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(self.working_directory),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        result = ShellResult(
            command=command,
            stdout=stdout.decode(errors="replace"),
            stderr=stderr.decode(errors="replace"),
            exit_code=proc.returncode or 0,
            working_directory=str(self.working_directory),
        )
        self.history.append(result)
        return result

    async def stop(self) -> None:
        """Terminate the persistent shell process."""
        if self._process and self._process.returncode is None:
            self._process.terminate()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5)
            except asyncio.TimeoutError:
                self._process.kill()
        self._process = None

    @property
    def is_alive(self) -> bool:
        return self._process is not None and self._process.returncode is None
