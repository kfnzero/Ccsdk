"""Directory operation tools that agents can use to interact with the filesystem.

These tools are designed to let agents operate like Claude Code — reading,
understanding, and modifying project files with precision.
"""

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

    # ------------------------------------------------------------------
    # Read operations
    # ------------------------------------------------------------------

    async def read_file(self, path: str, offset: int = 0, limit: int = 0) -> str:
        """Read the contents of a file with line numbers.

        Args:
            path: Relative file path.
            offset: Start reading from this line number (1-based). 0 = beginning.
            limit: Maximum number of lines to return. 0 = all.
        """
        target = self._resolve_path(path)
        if not target.is_file():
            return f"Error: {path} is not a file or does not exist"

        content = target.read_text(encoding="utf-8", errors="replace")
        lines = content.splitlines(keepends=True)

        if offset > 0 or limit > 0:
            start = max(0, offset - 1)
            end = (start + limit) if limit > 0 else len(lines)
            selected = lines[start:end]
            numbered = [f"{start + i + 1:>5}| {line}" for i, line in enumerate(selected)]
            header = f"File: {path} (lines {start + 1}-{start + len(selected)} of {len(lines)})\n"
            return header + "".join(numbered)

        numbered = [f"{i + 1:>5}| {line}" for i, line in enumerate(lines)]
        header = f"File: {path} ({len(lines)} lines)\n"
        return header + "".join(numbered)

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

    async def project_tree(self, path: str = ".", depth: int = 3) -> str:
        """Show the project directory tree up to a given depth.

        Automatically skips noise directories (.git, node_modules, __pycache__, etc.).
        """
        target = self._resolve_path(path)
        if not target.is_dir():
            return f"Error: {path} is not a directory"

        skip_dirs = {
            ".git", "node_modules", "__pycache__", ".venv", "venv",
            "dist", "build", ".tox", ".mypy_cache", ".pytest_cache",
            ".eggs", ".next", ".nuxt", "coverage", ".ruff_cache",
        }
        lines: list[str] = [f"{target.name}/"]
        self._tree_walk(target, "", depth, skip_dirs, lines)
        return "\n".join(lines)

    def _tree_walk(
        self, directory: Path, prefix: str, depth: int,
        skip_dirs: set[str], lines: list[str],
    ) -> None:
        if depth <= 0:
            return
        try:
            entries = sorted(directory.iterdir(), key=lambda e: (not e.is_dir(), e.name))
        except PermissionError:
            return

        entries = [e for e in entries if e.name not in skip_dirs]

        for i, entry in enumerate(entries):
            is_last = i == len(entries) - 1
            connector = "└── " if is_last else "├── "
            suffix = "/" if entry.is_dir() else ""
            lines.append(f"{prefix}{connector}{entry.name}{suffix}")

            if entry.is_dir():
                extension = "    " if is_last else "│   "
                self._tree_walk(entry, prefix + extension, depth - 1, skip_dirs, lines)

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

    async def search_content(self, text: str, pattern: str = "*", path: str = ".") -> str:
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

            if len(results) >= 100:
                break

        if not results:
            return f"No matches for '{text}' in {pattern} files"

        return f"Found {len(results)} match(es):\n" + "\n".join(results)

    # ------------------------------------------------------------------
    # Write operations
    # ------------------------------------------------------------------

    async def write_file(self, path: str, content: str) -> str:
        """Create a new file or overwrite an existing one with the given content.

        For modifying existing files, prefer edit_file instead.
        """
        target = self._resolve_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        return f"Written {path} ({lines} lines, {len(content)} bytes)"

    async def edit_file(self, path: str, old_string: str, new_string: str) -> str:
        """Edit an existing file by replacing an exact string match.

        The preferred way to modify existing files — precise and safe.
        The old_string must appear exactly once in the file.

        Args:
            path: Relative file path.
            old_string: The exact text to find (must appear exactly once).
            new_string: The replacement text.
        """
        target = self._resolve_path(path)
        if not target.is_file():
            return f"Error: {path} does not exist. Use write_file for new files."

        content = target.read_text(encoding="utf-8", errors="replace")

        count = content.count(old_string)
        if count == 0:
            return (
                f"Error: old_string not found in {path}.\n"
                f"Make sure you copy the exact text including whitespace and indentation.\n"
                f"Tip: use read_file to see the current file content first."
            )
        if count > 1:
            return (
                f"Error: old_string appears {count} times in {path}.\n"
                f"Provide more surrounding context to make the match unique."
            )

        new_content = content.replace(old_string, new_string, 1)
        target.write_text(new_content, encoding="utf-8")

        # Build a brief diff preview
        old_lines = old_string.splitlines()
        new_lines = new_string.splitlines()
        preview_lines: list[str] = []
        for line in old_lines[:5]:
            preview_lines.append(f"  - {line}")
        if len(old_lines) > 5:
            preview_lines.append(f"  ... ({len(old_lines) - 5} more lines removed)")
        for line in new_lines[:5]:
            preview_lines.append(f"  + {line}")
        if len(new_lines) > 5:
            preview_lines.append(f"  ... ({len(new_lines) - 5} more lines added)")

        preview = "\n".join(preview_lines)
        return f"Edited {path}:\n{preview}"

    # ------------------------------------------------------------------
    # Shell
    # ------------------------------------------------------------------

    async def run_command(self, command: str) -> str:
        """Run a shell command in the working directory. Returns stdout + stderr.

        No timeout is imposed — some tasks (builds, tests, deployments) can
        run for a long time and should not be interrupted.
        """
        try:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=str(self.working_directory),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
            output = stdout.decode(errors="replace")
            if stderr:
                output += "\n[stderr]\n" + stderr.decode(errors="replace")
            if proc.returncode != 0:
                output += f"\n[exit code: {proc.returncode}]"
            return output
        except Exception as e:
            return f"Error running command: {e}"

    # ------------------------------------------------------------------
    # Tool definitions
    # ------------------------------------------------------------------

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return tool definitions in the generic format expected by agents."""
        return [
            {
                "name": "project_tree",
                "description": (
                    "Show the project directory tree. Use this FIRST to understand "
                    "the project structure before making any changes."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Starting directory (relative)", "default": "."},
                        "depth": {"type": "integer", "description": "Tree depth (default 3)", "default": 3},
                    },
                },
                "handler": self.project_tree,
            },
            {
                "name": "read_file",
                "description": (
                    "Read the contents of a file with line numbers. "
                    "ALWAYS read a file before editing it. "
                    "Use offset/limit for large files."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path"},
                        "offset": {"type": "integer", "description": "Start from this line (1-based). 0 = start.", "default": 0},
                        "limit": {"type": "integer", "description": "Max lines to read. 0 = all.", "default": 0},
                    },
                    "required": ["path"],
                },
                "handler": self.read_file,
            },
            {
                "name": "edit_file",
                "description": (
                    "Edit an existing file by replacing an exact string. "
                    "The old_string must appear EXACTLY ONCE in the file. "
                    "This is the PREFERRED way to modify existing code — "
                    "safer than rewriting the whole file."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path"},
                        "old_string": {"type": "string", "description": "Exact text to find (must be unique in the file)"},
                        "new_string": {"type": "string", "description": "Replacement text"},
                    },
                    "required": ["path", "old_string", "new_string"],
                },
                "handler": self.edit_file,
            },
            {
                "name": "write_file",
                "description": (
                    "Create a new file with the given content. "
                    "For modifying existing files, use edit_file instead."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Relative file path"},
                        "content": {"type": "string", "description": "File content"},
                    },
                    "required": ["path", "content"],
                },
                "handler": self.write_file,
            },
            {
                "name": "list_directory",
                "description": "List files and directories at the given path.",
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
                "description": "Search for files matching a glob pattern (e.g. '*.py', '**/*.json').",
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
                "description": (
                    "Search for text within files. Like grep. "
                    "Use to find where functions, classes, or variables are defined/used."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "Text to search for (case-insensitive)"},
                        "pattern": {"type": "string", "description": "File glob pattern", "default": "*"},
                        "path": {"type": "string", "description": "Starting directory", "default": "."},
                    },
                    "required": ["text"],
                },
                "handler": self.search_content,
            },
            {
                "name": "run_command",
                "description": (
                    "Run a shell command in the working directory. "
                    "Use for: git, npm/pip/cargo, tests, linters, builds, etc. "
                    "No timeout — long-running tasks are fine."
                ),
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
