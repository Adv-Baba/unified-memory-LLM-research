"""terminal plugin: sandboxed shell command execution inside the workspace."""

from __future__ import annotations

import asyncio
import os
import signal
import time
from typing import Any

from ...core.interfaces import ToolContext, ToolResult
from ..workspace_env import WorkspaceEnv, sandbox_mode
from . import BuiltinPlugin, ToolError, resolve_in_workspace, tool_def, truncate, workspace_root

DEFAULT_TIMEOUT = 60.0
MAX_TIMEOUT = 600.0
OUTPUT_LIMIT = 32_000


async def run_process(argv: list[str] | str, cwd: str, timeout: float, env: dict | None = None,
                      shell: bool = False, stdin: bytes | None = None,
                      output_limit: int = OUTPUT_LIMIT, replace_env: bool = False) -> dict[str, Any]:
    """Run a process, kill its whole process group on timeout, capture bounded output."""
    full_env = dict(env or {}) if replace_env else {**os.environ, **(env or {})}
    start = time.monotonic()
    kwargs = dict(cwd=cwd, env=full_env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                  stdin=asyncio.subprocess.PIPE if stdin is not None else asyncio.subprocess.DEVNULL,
                  start_new_session=True)
    if shell:
        proc = await asyncio.create_subprocess_shell(argv, **kwargs)  # type: ignore[arg-type]
    else:
        proc = await asyncio.create_subprocess_exec(*argv, **kwargs)
    timed_out = False
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), timeout)
    except asyncio.TimeoutError:
        timed_out = True
        _kill_group(proc)
        try:
            out, err = await asyncio.wait_for(proc.communicate(), 5)
        except (asyncio.TimeoutError, Exception):
            out, err = b"", b""
    except asyncio.CancelledError:
        _kill_group(proc)
        raise
    return {
        "exit_code": proc.returncode,
        "stdout": truncate(out.decode("utf-8", errors="replace"), output_limit),
        "stderr": truncate(err.decode("utf-8", errors="replace"), output_limit),
        "timed_out": timed_out,
        "duration_ms": int((time.monotonic() - start) * 1000),
    }


def _kill_group(proc: asyncio.subprocess.Process) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass


class TerminalPlugin(BuiltinPlugin):
    plugin_id = "terminal"
    name = "Terminal"
    description = ("Run shell commands inside the workspace: private Python venv, private HOME/caches, "
                   "and (on macOS) an OS sandbox that blocks writes outside the workspace.")
    permissions = ["process.exec"]
    TOOLS = [
        tool_def("run_command", "Run a shell command in the workspace (cwd must be inside the workspace).",
                 {"command": {"type": "string"},
                  "cwd": {"type": "string", "description": "Working directory relative to the workspace"},
                  "timeout": {"type": "number", "description": f"Seconds (default {DEFAULT_TIMEOUT:g}, max {MAX_TIMEOUT:g})"},
                  "env": {"type": "object", "additionalProperties": {"type": "string"}}},
                 ["command"], destructive=True, policy="ask"),
    ]

    async def tool_run_command(self, args: dict, ctx: ToolContext) -> Any:
        ws = workspace_root(ctx)
        command = str(args["command"]).strip()
        if not command:
            raise ToolError("command must not be empty")
        cwd = resolve_in_workspace(ws, args.get("cwd") or ".")
        if not cwd.is_dir():
            raise ToolError(f"cwd is not a directory: {args.get('cwd')}")
        timeout = min(max(float(args.get("timeout") or DEFAULT_TIMEOUT), 0.1), MAX_TIMEOUT)
        extra = {str(k): str(v) for k, v in (args.get("env") or {}).items()}
        wenv = WorkspaceEnv(ws)
        try:
            await wenv.aensure()
        except Exception as exc:  # noqa: BLE001
            raise ToolError(f"could not prepare the workspace environment: {exc}") from exc
        result = await run_process(wenv.wrap_shell(command), str(cwd), timeout, env=wenv.env(extra),
                                   replace_env=True)
        result["command"] = command
        result["cwd"] = str(cwd.relative_to(ws)) or "."
        result["sandbox"] = sandbox_mode()
        if result["timed_out"]:
            return ToolResult(ok=False, output=result, error=f"command timed out after {timeout:g}s")
        return result
