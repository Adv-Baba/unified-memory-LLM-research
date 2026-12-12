"""plugin.json schema + validation, local plugin discovery and subprocess-isolated execution.

A local plugin is a directory containing ``plugin.json`` and a Python entry module exposing::

    TOOLS = [{"name": ..., "description": ..., "parameters": {...JSON schema...}, "destructive": bool}]
    async def run(tool: str, arguments: dict, context: dict) -> Any     # (a sync function also works)

Each call runs ``python -I <runner> <entry>`` in a fresh subprocess (cwd = workspace) exchanging JSON over
stdin/stdout with a timeout, so a misbehaving plugin can never crash or block the studio process.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..core.interfaces import ToolContext, ToolExecutor, ToolResult, ToolSpec
from .policy import POLICIES, normalize_policy

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_\-]{0,63}$")
KNOWN_PERMISSIONS = {
    "filesystem.read", "filesystem.write", "process.exec", "network.http", "network", "secrets.read", "database.read",
}
DEFAULT_CALL_TIMEOUT = 60.0


class ManifestError(ValueError):
    pass


@dataclass
class PluginManifest:
    id: str
    name: str
    version: str = "0.1.0"
    entry: str = "main.py"
    permissions: list[str] = field(default_factory=list)
    approval_mode: str = "ask"
    tools: list[str] = field(default_factory=list)
    description: str = ""
    timeout: float = DEFAULT_CALL_TIMEOUT
    path: Path | None = None  # plugin directory

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "version": self.version, "entry": self.entry,
                "permissions": list(self.permissions), "approval_mode": self.approval_mode,
                "tools": list(self.tools), "description": self.description}


def validate_manifest(data: Any, plugin_dir: Path | None = None) -> PluginManifest:
    if not isinstance(data, dict):
        raise ManifestError("plugin.json must be a JSON object")
    pid = data.get("id")
    if not isinstance(pid, str) or not ID_RE.match(pid):
        raise ManifestError("id must match [a-z0-9][a-z0-9_-]{0,63}")
    name = data.get("name") or pid
    if not isinstance(name, str):
        raise ManifestError("name must be a string")
    version = str(data.get("version") or "0.1.0")
    entry = data.get("entry") or "main.py"
    if not isinstance(entry, str) or Path(entry).is_absolute() or ".." in Path(entry).parts or not entry.endswith(".py"):
        raise ManifestError("entry must be a relative .py path inside the plugin directory")
    perms = data.get("permissions") or []
    if not isinstance(perms, list) or not all(isinstance(p, str) for p in perms):
        raise ManifestError("permissions must be a list of strings")
    unknown = [p for p in perms if p not in KNOWN_PERMISSIONS]
    if unknown:
        raise ManifestError(f"unknown permissions: {unknown}")
    try:
        approval = normalize_policy(data.get("approval_mode"), "ask")
    except ValueError as exc:
        raise ManifestError(f"approval_mode must be one of {POLICIES}") from exc
    tools = data.get("tools") or []
    if not isinstance(tools, list):
        raise ManifestError("tools must be a list")
    tool_names = [t if isinstance(t, str) else (t.get("name") if isinstance(t, dict) else None) for t in tools]
    if any(not isinstance(t, str) or not t for t in tool_names):
        raise ManifestError("tools entries must be names (strings)")
    timeout = float(data.get("timeout") or DEFAULT_CALL_TIMEOUT)
    m = PluginManifest(id=pid, name=name, version=version, entry=entry, permissions=list(perms),
                       approval_mode=approval or "ask", tools=tool_names,
                       description=str(data.get("description") or ""), timeout=timeout, path=plugin_dir)
    if plugin_dir is not None:
        entry_path = (plugin_dir / entry).resolve()
        if plugin_dir.resolve() not in entry_path.parents:
            raise ManifestError("entry escapes plugin directory")
        if not entry_path.is_file():
            raise ManifestError(f"entry file not found: {entry}")
    return m


def load_manifest(plugin_dir: Path) -> PluginManifest:
    path = plugin_dir / "plugin.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ManifestError(f"cannot read {path}: {exc}") from exc
    return validate_manifest(data, plugin_dir)


def discover_local_plugins(dirs: list[Path]) -> tuple[list[PluginManifest], list[dict]]:
    """Return (manifests, errors). Later directories never override an id already found."""
    manifests: list[PluginManifest] = []
    errors: list[dict] = []
    seen: set[str] = set()
    for d in dirs:
        if not d or not Path(d).is_dir():
            continue
        for child in sorted(Path(d).iterdir()):
            if not (child / "plugin.json").is_file():
                continue
            try:
                m = load_manifest(child)
            except ManifestError as exc:
                errors.append({"path": str(child), "error": str(exc)})
                continue
            if m.id in seen:
                errors.append({"path": str(child), "error": f"duplicate plugin id {m.id}"})
                continue
            seen.add(m.id)
            manifests.append(m)
    return manifests, errors


# ---------------------------------------------------------------------------------------------- runner
RUNNER_SOURCE = r'''
import asyncio, importlib.util, inspect, json, sys
def _emit(obj):
    sys.__stdout__.write("\n@@TT_RESULT@@" + json.dumps(obj, default=str) + "\n"); sys.__stdout__.flush()
try:
    entry = sys.argv[1]
    req = json.loads(sys.stdin.read() or "{}")
    sys.path.insert(0, __import__("os").path.dirname(entry))
    spec = importlib.util.spec_from_file_location("tt_plugin_entry", entry)
    mod = importlib.util.module_from_spec(spec)
    sys.stdout = sys.stderr  # plugin prints go to stderr, protocol stays clean
    spec.loader.exec_module(mod)
    if req.get("op") == "list":
        _emit({"ok": True, "tools": list(getattr(mod, "TOOLS", []))})
    else:
        fn = getattr(mod, "run")
        res = fn(req["tool"], req.get("arguments") or {}, req.get("context") or {})
        if inspect.isawaitable(res):
            async def _await(aw=res):
                return await aw
            res = asyncio.run(_await())
        _emit({"ok": True, "output": res})
except Exception as exc:
    _emit({"ok": False, "error": type(exc).__name__ + ": " + str(exc)})
'''


async def run_plugin_subprocess(entry: Path, request: dict, cwd: str, timeout: float) -> dict:
    from .builtins.terminal import run_process

    res = await run_process([sys.executable, "-I", "-c", RUNNER_SOURCE, str(entry)], cwd, timeout,
                            env={"PYTHONUNBUFFERED": "1"}, stdin=json.dumps(request).encode("utf-8"),
                            output_limit=4_000_000)
    if res["timed_out"]:
        return {"ok": False, "error": f"plugin timed out after {timeout:g}s"}
    marker = "@@TT_RESULT@@"
    out = res["stdout"]
    idx = out.rfind(marker)
    if idx < 0:
        return {"ok": False, "error": f"plugin produced no result (exit {res['exit_code']}): {res['stderr'][-2000:]}"}
    try:
        payload = json.loads(out[idx + len(marker):].strip().splitlines()[0])
    except (ValueError, IndexError):
        return {"ok": False, "error": "plugin returned invalid JSON"}
    if res["stderr"]:
        payload["stderr"] = res["stderr"][-4000:]
    return payload


class LocalPluginExecutor(ToolExecutor):
    """ToolExecutor for a local plugin directory; every call is a fresh, time-limited subprocess."""

    def __init__(self, manifest: PluginManifest) -> None:
        self.manifest = manifest
        self.plugin_id = manifest.id
        self._tools: list[dict] = []
        self.error: str | None = None

    @property
    def entry_path(self) -> Path:
        assert self.manifest.path is not None
        return (self.manifest.path / self.manifest.entry).resolve()

    async def load(self) -> None:
        res = await run_plugin_subprocess(self.entry_path, {"op": "list"}, str(self.manifest.path),
                                          min(self.manifest.timeout, 30.0))
        if not res.get("ok"):
            self.error = res.get("error") or "failed to load tools"
            self._tools = []
            return
        tools = []
        allowed = set(self.manifest.tools)
        for t in res.get("tools") or []:
            if not isinstance(t, dict) or not isinstance(t.get("name"), str):
                continue
            if allowed and t["name"] not in allowed:
                continue
            tools.append({"name": t["name"], "description": str(t.get("description") or ""),
                          "parameters": t.get("parameters") or {"type": "object", "properties": {}},
                          "destructive": bool(t.get("destructive", False))})
        self._tools = tools
        self.error = None

    def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec(name=t["name"], description=t["description"], parameters=t["parameters"],
                         plugin_id=self.plugin_id, destructive=t["destructive"]) for t in self._tools]

    async def execute(self, tool: str, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if tool not in {t["name"] for t in self._tools}:
            return ToolResult(ok=False, output=None, error=f"unknown tool: {tool}")
        cwd = context.workspace if context.workspace and Path(context.workspace).is_dir() else str(self.manifest.path)
        req = {"op": "call", "tool": tool, "arguments": arguments,
               "context": {"workspace": context.workspace, "caller": context.caller,
                           "permissions": list(self.manifest.permissions)}}
        res = await run_plugin_subprocess(self.entry_path, req, cwd, self.manifest.timeout)
        if res.get("ok"):
            return ToolResult(ok=True, output=res.get("output"))
        return ToolResult(ok=False, output=None, error=res.get("error") or "plugin failed")
