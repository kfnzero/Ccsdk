"""Directory operation tools that agents can use to interact with the filesystem."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any


class DirectoryTools:
    """Provides filesystem and command execution tools scoped to a working directory."""

    def __init__(self, working_directory: Path) -> None:
        self.working_directory = working_directory.resolve()

    def _resolve_path(self, path: str) -> Path:
        """Resolve a path relative to the working directory, preventing traversal."""
        resolved = (self.working_directory / path).resolve()
        if not str(resolved).startswith(str(self.working_directory)):
            raise PermissionError(
                f"Path traversal blocked: {path} resolves outside {self.working_directory}"
            )
        return resolved

    async def read_file(self, path: str) -> str:
        """Read the contents of a file."""
        target = self._resolve_path(path)
        if not target.is_file():
            return f"Error: {path} is not a file or does not exist"
        return target.read_text(encoding="utf-8", errors="replace")

    async def write_file(self, path: str, content: str) -> str:
        """Write content to a file, creating parent directories as needed."""
        target = self._resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Written {len(content)} bytes to {path}"

    async def list_directory(self, path: str = ".") -> str:
        """List files and directories at the given path."""
        target = self._resolve_path(path)
        if not target.is_dir():
            return f"Error: {path} is not a directory"

        entries = []
        for entry in sorted(target.iterdir()):
            kind = "dir" if entry.is_dir() else "file"
            size = entry.stat().st_size if entry.is_file() else 0
            entries.append(f"  [{kind}] {entry.name}" + (f"  ({size} bytes)" if size else ""))

        header = f"Contents of {path}/ ({len(entries)} items):"
        return "\n".join([header, *entries]) if entries else f"{path}/ is empty"

    async def search_files(self, pattern: str, path: str = ".") -> str:
        """Search for files matching a glob pattern."""
        target = self._resolve_path(path)
        matches = list(target.rglob(pattern))
        if not matches:
            return f"No files matching '{pattern}' in {path}/"

        relative = [str(m.relative_to(self.working_directory)) for m in matches[:50]]
        result = f"Found {len(matches)} file(s) matching '{pattern}':\n"
        result += "\n".join(f"  {r}" for r in relative)
        if len(matches) > 50:
            result += f"\n  ... and {len(matches) - 50} more"
        return result

    async def search_content(self, text: str, pattern: str = "*.py", path: str = ".") -> str:
        """Search for text content within files matching a glob pattern."""
        target = self._resolve_path(path)
        results: list[str] = []

        for filepath in target.rglob(pattern):
            if not filepath.is_file():
                continue
            try:
                content = filepath.read_text(encoding="utf-8", errors="replace")
                for i, line in enumerate(content.splitlines(), 1):
                    if text.lower() in line.lower():
                        rel = filepath.relative_to(self.working_directory)
                        results.append(f"  {rel}:{i}: {line.strip()}")
            except (OSError, UnicodeDecodeError):
                continue

            if len(results) >= 50:
                break

        if not results:
            return f"No matches for '{text}' in {pattern} files"

        return f"Found {len(results)} match(es):\n" + "\n".join(results)

    async def run_command(self, command: str) -> str:
        """Run a shell command in the working directory. Returns stdout + stderr."""
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(self.working_directory),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
            output = stdout.decode(errors="replace")
            if stderr:
                output += "\n[stderr]\n" + stderr.decode(errors="replace")
            if proc.returncode != 0:
                output += f"\n[exit code: {proc.returncode}]"
            return output[:10000]  # Limit output size
        except asyncio.TimeoutError:
            return "Error: command timed out after 60 seconds"
        except Exception as e:
            return f"Error running command: {e}"

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return tool definitions in the generic format expected by agents."""
        return [
            {
                "name": "read_file",
                "description": "Read the contents of a file at the given path (relative to working directory)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path"},
                    },
                    "required": ["path"],
                },
                "handler": self.read_file,
            },
            {
                "name": "write_file",
                "description": "Write content to a file at the given path (relative to working directory)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path"},
                        "content": {"type": "string", "description": "Content to write"},
                    },
                    "required": ["path", "content"],
                },
                "handler": self.write_file,
            },
            {
                "name": "list_directory",
                "description": "List files and directories at the given path",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative directory path", "default": "."},
                    },
                },
                "handler": self.list_directory,
            },
            {
                "name": "search_files",
                "description": "Search for files matching a glob pattern (e.g. '*.py', '**/*.json')",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string", "description": "Glob pattern"},
                        "path": {"type": "string", "description": "Starting directory", "default": "."},
                    },
                    "required": ["pattern"],
                },
                "handler": self.search_files,
            },
            {
                "name": "search_content",
                "description": "Search for text within files matching a glob pattern",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Text to search for"},
                        "pattern": {"type": "string", "description": "File glob pattern", "default": "*.py"},
                        "path": {"type": "string", "description": "Starting directory", "default": "."},
                    },
                    "required": ["text"],
                },
                "handler": self.search_content,
            },
            {
                "name": "run_command",
                "description": "Run a shell command in the working directory",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "description": "Shell command to execute"},
                    },
                    "required": ["command"],
                },
                "handler": self.run_command,
            },
        ]
