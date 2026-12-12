"""Project workspaces (isolated folders, git-tracked) + a minimal confined fallback toolset.

The fallback toolset is used only when `container.plugins` is None so agents still work standalone.
Every path is resolved and confined to the workspace root; escapes raise `PathEscapeError`.
"""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..core.interfaces import ToolResult, ToolSpec
from ..plugins.workspace_env import WorkspaceEnv

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", ".tt-home", "venv", ".pytest_cache", ".mypy_cache", "dist", ".next"}
MAX_READ_BYTES = 512 * 1024
MAX_OUTPUT_CHARS = 12_000
COMMAND_TIMEOUT = 120.0
ALLOWED_COMMANDS = {"python", "python3", "pytest", "npm", "node", "ls", "cat", "echo", "pwd", "git"}
SHELL_OPERATORS = {"&&", "||", "|", ";", ">", ">>", "<", "&", "2>", "2>&1"}


class PathEscapeError(ValueError):
    """Raised when a path resolves outside the workspace."""


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return (slug[:max_len].strip("-")) or "project"


def resolve_in_workspace(root: str | Path, rel: str | Path) -> Path:
    base = Path(root).resolve()
    rel_s = str(rel or ".").strip()
    if "\x00" in rel_s:
        raise PathEscapeError("invalid path")
    target = (base / rel_s).resolve()
    if target != base and base not in target.parents:
        raise PathEscapeError(f"path escapes workspace: {rel_s}")
    return target


def _git(root: Path, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, timeout=timeout, env=env)


def has_git() -> bool:
    return shutil.which("git") is not None


class Workspace:
    """A confined project folder. Pure filesystem + git helpers (SRP)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()

    # ------------------------------------------------------------ lifecycle
    @classmethod
    def create(cls, workspace_root: str | Path, name: str, unique: str, brief: str = "") -> "Workspace":
        base = Path(workspace_root)
        base.mkdir(parents=True, exist_ok=True)
        path = base / f"{slugify(name)}-{unique[:6]}"
        path.mkdir(parents=True, exist_ok=True)
        ws = cls(path)
        readme = ws.root / "README.md"
        if not readme.exists():
            readme.write_text(f"# {name}\n\n{brief.strip()}\n", encoding="utf-8")
        ws.init_git()
        return ws

    def init_git(self) -> bool:
        if not has_git() or (self.root / ".git").exists():
            return (self.root / ".git").exists()
        try:
            _git(self.root, "init", "-q")
            _git(self.root, "config", "user.email", "agents@tt-aistudio.local")
            _git(self.root, "config", "user.name", "Tt aiStudio Agents")
            gi = self.root / ".gitignore"
            if not gi.exists():
                gi.write_text("node_modules/\n__pycache__/\n.venv/\n.pytest_cache/\ndist/\n", encoding="utf-8")
            _git(self.root, "add", "-A")
            _git(self.root, "commit", "-q", "-m", "Initial workspace")
            return True
        except (OSError, subprocess.SubprocessError):
            return False

    def resolve(self, rel: str | Path) -> Path:
        return resolve_in_workspace(self.root, rel)

    # ------------------------------------------------------------ inspection
    def tree(self, max_entries: int = 5000) -> list[dict[str, Any]]:
        """Flat sorted list [{path, type: file|dir, size}] relative to root (skips .git/node_modules/...)."""
        out: list[dict[str, Any]] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
            rel_dir = Path(dirpath).relative_to(self.root)
            for d in dirnames:
                out.append({"path": (rel_dir / d).as_posix(), "type": "dir", "size": 0})
            for f in sorted(filenames):
                p = Path(dirpath) / f
                try:
                    size = p.stat().st_size
                except OSError:
                    size = 0
                out.append({"path": (rel_dir / f).as_posix(), "type": "file", "size": size})
            if len(out) >= max_entries:
                break
        out.sort(key=lambda e: e["path"])
        return out[:max_entries]

    def snapshot(self) -> dict[str, float]:
        snap: dict[str, float] = {}
        for e in self.tree():
            if e["type"] == "file":
                try:
                    st = (self.root / e["path"]).stat()
                    snap[e["path"]] = st.st_mtime_ns + st.st_size
                except OSError:
                    pass
        return snap

    @staticmethod
    def changed(before: dict[str, float], after: dict[str, float]) -> list[str]:
        return sorted(p for p in set(before) | set(after) if before.get(p) != after.get(p))

    def read_file(self, rel: str, max_bytes: int = MAX_READ_BYTES) -> dict[str, Any]:
        path = self.resolve(rel)
        if not path.is_file():
            raise FileNotFoundError(rel)
        data = path.read_bytes()
        truncated = len(data) > max_bytes
        data = data[:max_bytes]
        if b"\x00" in data[:4096]:
            return {"path": rel, "content": None, "binary": True, "size": path.stat().st_size, "truncated": truncated}
        return {"path": rel, "content": data.decode("utf-8", errors="replace"), "binary": False,
                "size": path.stat().st_size, "truncated": truncated}

    def diff(self, against: str = "initial") -> str:
        """Unified diff of the working tree plus full content of untracked files.

        against="initial" (default): everything the agents changed since the workspace was created.
        against="head": only uncommitted changes since the last task commit.
        """
        if not (self.root / ".git").exists() or not has_git():
            return ""
        parts: list[str] = []
        try:
            base = None
            if _git(self.root, "rev-parse", "--verify", "HEAD").returncode == 0:
                base = "HEAD"
                if against == "initial":
                    roots = _git(self.root, "rev-list", "--max-parents=0", "HEAD").stdout.split()
                    base = roots[-1] if roots else "HEAD"
            if base:
                parts.append(_git(self.root, "diff", base).stdout)
            untracked = _git(self.root, "ls-files", "--others", "--exclude-standard").stdout.splitlines()
            for rel in untracked:
                parts.append(_git(self.root, "diff", "--no-index", "--", "/dev/null", rel).stdout)
        except (OSError, subprocess.SubprocessError) as exc:
            return f"# git diff failed: {exc}"
        return "".join(p if p.endswith("\n") or not p else p + "\n" for p in parts)

    def commit(self, message: str) -> bool:
        if not (self.root / ".git").exists() or not has_git():
            return False
        try:
            _git(self.root, "add", "-A")
            res = _git(self.root, "commit", "-q", "-m", message)
            return res.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False


# ====================================================================== fallback tools
def _spec(name: str, desc: str, props: dict, required: list[str], destructive: bool = False) -> ToolSpec:
    return ToolSpec(name=name, description=desc, plugin_id="agent-fallback", destructive=destructive,
                    parameters={"type": "object", "properties": props, "required": required})


FALLBACK_SPECS: list[ToolSpec] = [
    _spec("write_file", "Create or overwrite a text file in the workspace.",
          {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"], destructive=True),
    _spec("read_file", "Read a text file from the workspace.", {"path": {"type": "string"}}, ["path"]),
    _spec("list_dir", "List files under a workspace directory (recursive).", {"path": {"type": "string"}}, []),
    _spec("run_command",
          "Run a command in the workspace (no shell). Allowed programs: " + ", ".join(sorted(ALLOWED_COMMANDS)),
          {"command": {"type": "string"}, "timeout": {"type": "number"}}, ["command"]),
]


class FallbackToolset:
    """Confined write_file/read_file/list_dir/run_command used when no PluginRegistry is wired."""

    COMMAND_TOOLS = {"run_command"}

    def __init__(self, allowed_commands: set[str] | None = None, timeout: float = COMMAND_TIMEOUT) -> None:
        self.allowed = set(allowed_commands or ALLOWED_COMMANDS)
        self.timeout = timeout

    def list_tools(self, allowed: list[str] | None = None) -> list[ToolSpec]:
        if not allowed:
            return []  # template with no tools (e.g. coordinator)
        groups = {
            "filesystem": {"write_file", "read_file", "list_dir"},
            "terminal": {"run_command"},
            "git": set(),
        }
        names: set[str] = set()
        for a in allowed:
            names |= groups.get(a, {a})
        return [s for s in FALLBACK_SPECS if s.name in names]

    async def execute(self, name: str, arguments: dict[str, Any], workspace: str) -> ToolResult:
        ws = Workspace(workspace)
        args = arguments or {}
        try:
            if name == "write_file":
                path = ws.resolve(str(args.get("path", "")))
                if path == ws.root:
                    return ToolResult(False, None, "path must be a file")
                path.parent.mkdir(parents=True, exist_ok=True)
                content = str(args.get("content", ""))
                path.write_text(content, encoding="utf-8")
                return ToolResult(True, {"path": path.relative_to(ws.root).as_posix(), "bytes": len(content.encode())})
            if name == "read_file":
                return ToolResult(True, ws.read_file(str(args.get("path", ""))))
            if name == "list_dir":
                base = ws.resolve(str(args.get("path") or "."))
                rel = base.relative_to(ws.root).as_posix()
                entries = [e for e in ws.tree() if rel in (".", "") or e["path"].startswith(rel + "/")]
                return ToolResult(True, entries[:500])
            if name == "run_command":
                return await self._run(ws, str(args.get("command", "")), args.get("timeout"))
            return ToolResult(False, None, f"unknown tool: {name}")
        except PathEscapeError as exc:
            return ToolResult(False, None, str(exc))
        except FileNotFoundError as exc:
            return ToolResult(False, None, f"not found: {exc}")
        except OSError as exc:
            return ToolResult(False, None, f"{type(exc).__name__}: {exc}")

    async def _run(self, ws: Workspace, command: str, timeout: Any) -> ToolResult:
        if not command.strip():
            return ToolResult(False, None, "empty command")
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            return ToolResult(False, None, f"cannot parse command: {exc}")
        if any(tok in SHELL_OPERATORS for tok in argv):
            return ToolResult(False, None, "shell operators are not supported (no shell); run one program per call")
        prog = os.path.basename(argv[0])
        if prog not in self.allowed:
            return ToolResult(False, None, f"command '{prog}' is not allowed without approval "
                                           f"(allowed: {', '.join(sorted(self.allowed))})")
        wenv = WorkspaceEnv(ws.root)
        try:
            await wenv.aensure()
        except Exception as exc:  # noqa: BLE001
            return ToolResult(False, None, f"could not prepare the workspace environment: {exc}")
        if prog in ("python", "python3"):
            argv[0] = str(wenv.python)  # the workspace venv — never the studio's or the system interpreter
        elif prog == "pytest":
            argv = [str(wenv.python), "-m", "pytest", *argv[1:]]
        # Arguments that look like paths must stay inside the workspace.
        for a in argv[1:]:
            if a.startswith("/") or a.startswith("..") or "/../" in a:
                try:
                    ws.resolve(a)
                except PathEscapeError:
                    return ToolResult(False, None, f"argument escapes workspace: {a}")
        limit = min(float(timeout or self.timeout), self.timeout)

        def _run_sync() -> subprocess.CompletedProcess:
            return subprocess.run(wenv.wrap_argv(argv), cwd=str(ws.root), capture_output=True, text=True,
                                  timeout=limit, env=wenv.env())

        try:
            proc = await asyncio.to_thread(_run_sync)
        except subprocess.TimeoutExpired:
            return ToolResult(False, {"command": command, "exit_code": -1, "output": ""}, f"timeout after {limit}s")
        except FileNotFoundError:
            return ToolResult(False, {"command": command, "exit_code": 127, "output": ""}, f"{prog}: not found")
        output = (proc.stdout or "") + (proc.stderr or "")
        if len(output) > MAX_OUTPUT_CHARS:
            output = output[:MAX_OUTPUT_CHARS // 2] + "\n...[truncated]...\n" + output[-MAX_OUTPUT_CHARS // 2:]
        return ToolResult(proc.returncode == 0, {"command": command, "exit_code": proc.returncode, "output": output},
                          None if proc.returncode == 0 else f"exit code {proc.returncode}")
