"""Built-in core plugins (filesystem, terminal, git, http_client, database).

Shared base class + workspace confinement helpers live here; concrete plugins are imported lazily by
:func:`builtin_executors` so importing this package stays cheap.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from ...core.interfaces import ToolContext, ToolExecutor, ToolResult, ToolSpec

MAX_OUTPUT_CHARS = 64_000


class ToolError(Exception):
    """Raised by tool handlers for expected, user-facing failures."""


def workspace_root(context: ToolContext) -> Path:
    if not context.workspace:
        raise ToolError("no workspace configured for this tool call")
    ws = Path(context.workspace).expanduser().resolve()
    if not ws.is_dir():
        raise ToolError(f"workspace does not exist: {ws}")
    return ws


def resolve_in_workspace(workspace: Path | str, path: str | os.PathLike | None) -> Path:
    """Resolve ``path`` (relative to ``workspace`` or absolute) following symlinks and reject escapes."""
    ws = Path(workspace).expanduser().resolve()
    raw = Path(os.fspath(path or ".")).expanduser()
    candidate = raw if raw.is_absolute() else ws / raw
    resolved = candidate.resolve(strict=False)
    if resolved != ws and ws not in resolved.parents:
        raise ToolError(f"path escapes workspace: {path}")
    return resolved


def is_inside(workspace: Path, p: Path) -> bool:
    try:
        r = p.resolve(strict=False)
    except OSError:
        return False
    return r == workspace or workspace in r.parents


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if text is None:
        return ""
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


def tool_def(name: str, description: str, properties: dict, required: list[str] | None = None, *,
             destructive: bool = False, policy: str = "ask") -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required or []},
        "destructive": destructive,
        "default_policy": policy,
    }


class BuiltinPlugin(ToolExecutor):
    plugin_id: str = ""
    name: str = ""
    version: str = "1.0.0"
    description: str = ""
    permissions: list[str] = []
    approval_mode: str = "ask"
    TOOLS: list[dict[str, Any]] = []

    def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec(name=t["name"], description=t["description"], parameters=t["parameters"],
                         plugin_id=self.plugin_id, destructive=bool(t.get("destructive")))
                for t in self.TOOLS]

    def default_policies(self) -> dict[str, str]:
        return {t["name"]: t.get("default_policy", self.approval_mode) for t in self.TOOLS}

    async def execute(self, tool: str, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if tool not in {t["name"] for t in self.TOOLS}:
            return ToolResult(ok=False, output=None, error=f"unknown tool: {tool}")
        handler = getattr(self, f"tool_{tool}")
        try:
            result = await handler(dict(arguments or {}), context)
        except ToolError as exc:
            return ToolResult(ok=False, output=None, error=str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(ok=False, output=None, error=f"invalid arguments: {exc}")
        except Exception as exc:  # noqa: BLE001 — never let a tool crash the caller
            return ToolResult(ok=False, output=None, error=f"{type(exc).__name__}: {exc}")
        if isinstance(result, ToolResult):
            return result
        return ToolResult(ok=True, output=result)

    @staticmethod
    async def to_thread(fn, *args, **kwargs):
        return await asyncio.to_thread(fn, *args, **kwargs)


def builtin_executors(secrets: Any = None) -> list[BuiltinPlugin]:
    from .database import DatabasePlugin
    from .filesystem import FilesystemPlugin
    from .git import GitPlugin
    from .http_client import HttpClientPlugin
    from .terminal import TerminalPlugin

    return [FilesystemPlugin(), TerminalPlugin(), GitPlugin(), HttpClientPlugin(secrets), DatabasePlugin()]
