"""PluginRegistry: one ToolExecutor facade over built-in, local and MCP plugins (OCP/LSP/DIP).

* Discovery: built-ins, local plugin dirs (``settings.plugins_dir`` and ``<repo>/plugins``), persisted MCP servers.
* Persistence (own tables via ``db.ensure_schema``): enable/disable, per-plugin and per-tool policies, MCP configs.
* Policy resolution order: tool override > plugin override > tool default > manifest approval_mode > ``ask``.
* ``execute`` gates by policy (auto / ask -> ApprovalBroker / disabled), confines tools to the workspace and
  redacts secrets from results. Tool-name collisions: MCP tools are always exposed as ``<server>__<tool>``;
  a local tool that collides with an existing name is exposed as ``<plugin_id>__<tool>``.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, Callable

from ..core.interfaces import ToolContext, ToolExecutor, ToolResult, ToolSpec
from .approvals import ApprovalBroker
from .builtins import BuiltinPlugin, builtin_executors
from .manifest import LocalPluginExecutor, PluginManifest, discover_local_plugins
from .mcp_client import McpClient, McpError, McpServerConfig
from .policy import ASK, AUTO, DISABLED, normalize_policy
from .secrets import SecretStore

log = logging.getLogger("tt.plugins")

OnEvent = Callable[[dict], Awaitable[None]]

_DDL = """
CREATE TABLE IF NOT EXISTS plugin_state (
    plugin_id TEXT PRIMARY KEY,
    enabled INTEGER NOT NULL DEFAULT 1,
    policy TEXT,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS plugin_tool_policies (
    plugin_id TEXT NOT NULL,
    tool TEXT NOT NULL,
    policy TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (plugin_id, tool)
);
CREATE TABLE IF NOT EXISTS mcp_servers (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    transport TEXT NOT NULL,
    command TEXT,
    args TEXT NOT NULL DEFAULT '[]',
    env TEXT NOT NULL DEFAULT '{}',
    url TEXT,
    headers TEXT NOT NULL DEFAULT '{}',
    enabled INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL
);
"""


@dataclass
class PluginEntry:
    plugin_id: str
    kind: str  # builtin | local | mcp
    executor: ToolExecutor
    name: str
    version: str = "1.0.0"
    description: str = ""
    permissions: list[str] = field(default_factory=list)
    approval_mode: str = ASK
    default_policies: dict[str, str] = field(default_factory=dict)
    error: str | None = None


@dataclass
class _ToolRef:
    exposed: str
    plugin_id: str
    raw: str
    spec: ToolSpec


def _resolve_db(repos_or_db: Any) -> Any:
    if repos_or_db is None:
        raise ValueError("PluginRegistry requires a database (storage.database.Database or Repositories with .db)")
    if hasattr(repos_or_db, "ensure_schema"):
        return repos_or_db
    db = getattr(repos_or_db, "db", None)
    if db is None or not hasattr(db, "ensure_schema"):
        raise ValueError("PluginRegistry: cannot find a Database (need ensure_schema/execute/query/query_one)")
    return db


class PluginRegistry:
    def __init__(self, settings: Any, repos_or_db: Any, approvals: ApprovalBroker | None = None, *,
                 secrets: SecretStore | None = None, plugin_dirs: list[Path] | None = None,
                 connect_mcp_on_start: bool = True) -> None:
        self.settings = settings
        self.db = _resolve_db(repos_or_db)
        self.db.ensure_schema(_DDL)
        self.approvals = approvals or ApprovalBroker()
        self.secrets = secrets or SecretStore(self.db, getattr(settings, "data_dir", None))
        if plugin_dirs is None:
            plugin_dirs = []
            for attr in ("plugins_dir",):
                with contextlib.suppress(Exception):
                    plugin_dirs.append(Path(getattr(settings, attr)))
            with contextlib.suppress(Exception):
                plugin_dirs.append(Path(settings.repo_root) / "plugins")
        self.plugin_dirs = plugin_dirs
        self.connect_mcp_on_start = connect_mcp_on_start
        self._entries: dict[str, PluginEntry] = {}
        self._mcp: dict[str, McpClient] = {}  # by MCP config id
        self._tool_index: dict[str, _ToolRef] = {}
        self.load_errors: list[dict] = []
        self._started = False

    # ================================================================== lifecycle
    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._load_builtins()
        await self._load_local()
        self._load_mcp_configs()
        self._rebuild_index()
        if self.connect_mcp_on_start:
            await self._connect_all_mcp()

    async def stop(self) -> None:
        self.approvals.cancel_all()
        for client in list(self._mcp.values()):
            with contextlib.suppress(Exception):
                await client.close()
        for entry in self._entries.values():
            if entry.kind == "local":
                with contextlib.suppress(Exception):
                    await entry.executor.close()
        self._started = False

    async def reload(self) -> None:
        for client in list(self._mcp.values()):
            with contextlib.suppress(Exception):
                await client.close()
        self._entries.clear()
        self._mcp.clear()
        self.load_errors = []
        self._started = False
        await self.start()

    def _load_builtins(self) -> None:
        for ex in builtin_executors(self.secrets):
            self._register(PluginEntry(plugin_id=ex.plugin_id, kind="builtin", executor=ex, name=ex.name,
                                       version=ex.version, description=ex.description,
                                       permissions=list(ex.permissions), approval_mode=ex.approval_mode,
                                       default_policies=ex.default_policies()))

    async def _load_local(self) -> None:
        manifests, errors = discover_local_plugins([Path(d) for d in self.plugin_dirs])
        self.load_errors.extend(errors)
        for m in manifests:
            if m.id in self._entries:
                self.load_errors.append({"path": str(m.path), "error": f"plugin id {m.id} conflicts with a built-in"})
                continue
            await self.add_local_plugin(m, rebuild=False)

    async def add_local_plugin(self, manifest: PluginManifest, rebuild: bool = True) -> PluginEntry:
        ex = LocalPluginExecutor(manifest)
        await ex.load()
        entry = PluginEntry(plugin_id=manifest.id, kind="local", executor=ex, name=manifest.name,
                            version=manifest.version, description=manifest.description,
                            permissions=list(manifest.permissions), approval_mode=manifest.approval_mode,
                            error=ex.error)
        self._register(entry)
        if rebuild:
            self._rebuild_index()
        return entry

    def register_executor(self, executor: ToolExecutor, *, kind: str = "local", name: str | None = None,
                          default_policies: dict[str, str] | None = None, approval_mode: str = ASK) -> None:
        """Register any ToolExecutor programmatically (OCP extension point, also used by tests)."""
        self._register(PluginEntry(plugin_id=executor.plugin_id, kind=kind, executor=executor,
                                   name=name or executor.plugin_id, approval_mode=approval_mode,
                                   default_policies=dict(default_policies or {})))
        self._rebuild_index()

    def _register(self, entry: PluginEntry) -> None:
        self._entries[entry.plugin_id] = entry

    # ================================================================== state persistence
    def _state(self, plugin_id: str) -> dict:
        return self.db.query_one("SELECT * FROM plugin_state WHERE plugin_id=?", (plugin_id,)) or {}

    def is_enabled(self, plugin_id: str) -> bool:
        st = self._state(plugin_id)
        return bool(st.get("enabled", 1)) if st else True

    def _upsert_state(self, plugin_id: str, **fields: Any) -> None:
        st = self._state(plugin_id)
        now = time.time()
        if st:
            sets = ", ".join(f"{k}=?" for k in fields)
            self.db.execute(f"UPDATE plugin_state SET {sets}, updated_at=? WHERE plugin_id=?",
                            (*fields.values(), now, plugin_id))
        else:
            enabled = fields.get("enabled", 1)
            policy = fields.get("policy")
            self.db.execute("INSERT INTO plugin_state(plugin_id, enabled, policy, updated_at) VALUES (?,?,?,?)",
                            (plugin_id, enabled, policy, now))

    def _require_entry(self, plugin_id: str) -> PluginEntry:
        entry = self._entries.get(plugin_id)
        if entry is None:
            raise KeyError(f"unknown plugin: {plugin_id}")
        return entry

    def set_enabled(self, plugin_id: str, enabled: bool) -> dict:
        self._require_entry(plugin_id)
        self._upsert_state(plugin_id, enabled=1 if enabled else 0)
        self._rebuild_index()
        return self.get_plugin(plugin_id)

    def set_policy(self, plugin_id: str, policy: str, tool: str | None = None) -> dict:
        entry = self._require_entry(plugin_id)
        pol = normalize_policy(policy)
        if tool:
            raw = self._raw_tool_name(entry, tool)
            if raw not in {t.name for t in entry.executor.list_tools()} and raw not in entry.default_policies:
                raise KeyError(f"unknown tool {tool} for plugin {plugin_id}")
            self.db.execute("DELETE FROM plugin_tool_policies WHERE plugin_id=? AND tool=?", (plugin_id, raw))
            self.db.execute("INSERT INTO plugin_tool_policies(plugin_id, tool, policy, updated_at) VALUES (?,?,?,?)",
                            (plugin_id, raw, pol, time.time()))
        else:
            self._upsert_state(plugin_id, policy=pol)
            # a plugin-level change resets per-tool overrides so the new policy applies uniformly
            self.db.execute("DELETE FROM plugin_tool_policies WHERE plugin_id=?", (plugin_id,))
        self._rebuild_index()
        return self.get_plugin(plugin_id)

    def _raw_tool_name(self, entry: PluginEntry, tool: str) -> str:
        ref = self._tool_index.get(tool)
        if ref and ref.plugin_id == entry.plugin_id:
            return ref.raw
        return tool

    def get_policy(self, plugin_id: str, tool: str) -> str:
        row = self.db.query_one("SELECT policy FROM plugin_tool_policies WHERE plugin_id=? AND tool=?",
                                (plugin_id, tool))
        if row and row.get("policy"):
            return row["policy"]
        st = self._state(plugin_id)
        if st.get("policy"):
            return st["policy"]
        entry = self._entries.get(plugin_id)
        if entry is None:
            return ASK
        return entry.default_policies.get(tool) or entry.approval_mode or ASK

    # ================================================================== listing
    def _rebuild_index(self) -> None:
        index: dict[str, _ToolRef] = {}
        order = sorted(self._entries.values(), key=lambda e: {"builtin": 0, "local": 1, "mcp": 2}.get(e.kind, 3))
        for entry in order:
            try:
                specs = entry.executor.list_tools()
            except Exception as exc:  # noqa: BLE001
                entry.error = str(exc)
                continue
            for spec in specs:
                if entry.kind == "mcp":
                    exposed = f"{entry.executor.cfg.slug}__{spec.name}"  # type: ignore[attr-defined]
                else:
                    exposed = spec.name if spec.name not in index else f"{entry.plugin_id}__{spec.name}"
                index[exposed] = _ToolRef(exposed=exposed, plugin_id=entry.plugin_id, raw=spec.name,
                                          spec=replace(spec, name=exposed, plugin_id=entry.plugin_id))
        self._tool_index = index

    def _tools_of(self, plugin_id: str) -> list[_ToolRef]:
        return [r for r in self._tool_index.values() if r.plugin_id == plugin_id]

    def get_plugin(self, plugin_id: str) -> dict:
        entry = self._require_entry(plugin_id)
        st = self._state(plugin_id)
        tools = [{"name": r.exposed, "raw_name": r.raw, "description": r.spec.description,
                  "policy": self.get_policy(plugin_id, r.raw), "parameters": r.spec.parameters,
                  "destructive": r.spec.destructive} for r in self._tools_of(plugin_id)]
        return {
            "id": entry.plugin_id, "name": entry.name, "version": entry.version, "description": entry.description,
            "kind": entry.kind, "enabled": self.is_enabled(plugin_id),
            "approval_mode": st.get("policy") or entry.approval_mode,
            "permissions": list(entry.permissions), "tools": tools,
            "error": entry.error or getattr(entry.executor, "error", None),
        }

    def list_plugins(self) -> list[dict]:
        order = {"builtin": 0, "local": 1, "mcp": 2}
        return [self.get_plugin(pid) for pid, e in sorted(self._entries.items(),
                                                           key=lambda kv: (order.get(kv[1].kind, 3), kv[0]))]

    def list_tools(self, allowed: list[str] | None = None) -> list[ToolSpec]:
        """Enabled, non-disabled tools; ``allowed`` filters by plugin ids and/or (exposed or raw) tool names."""
        allow = set(allowed) if allowed is not None else None
        out: list[ToolSpec] = []
        for ref in self._tool_index.values():
            if not self.is_enabled(ref.plugin_id):
                continue
            if self.get_policy(ref.plugin_id, ref.raw) == DISABLED:
                continue
            if allow is not None and not ({ref.plugin_id, ref.exposed, ref.raw} & allow):
                continue
            out.append(ref.spec)
        return out

    def resolve_tool(self, tool_name: str) -> _ToolRef | None:
        return self._tool_index.get(tool_name)

    # ================================================================== execution
    def _prepare_context(self, context: ToolContext | None) -> ToolContext:
        ctx = context or ToolContext(workspace="")
        workspace = ctx.workspace
        if not workspace:
            root = Path(getattr(self.settings, "workspace_root", Path.home() / ".tt-aistudio" / "workspaces"))
            workspace = str(root / "default")
        ws = Path(workspace).expanduser()
        with contextlib.suppress(OSError):
            ws.mkdir(parents=True, exist_ok=True)
        return ToolContext(workspace=str(ws.resolve()), caller=ctx.caller, secrets=dict(ctx.secrets or {}))

    async def execute(self, tool_name: str, arguments: dict, context: ToolContext,
                      on_event: OnEvent | None = None, approval_timeout: float = 300.0, *,
                      pre_approved: bool = False) -> ToolResult:
        ref = self._tool_index.get(tool_name)
        if ref is None:
            return ToolResult(ok=False, output=None, error=f"unknown tool: {tool_name}")
        entry = self._entries[ref.plugin_id]
        if not self.is_enabled(ref.plugin_id):
            return ToolResult(ok=False, output=None, error="disabled")
        policy = self.get_policy(ref.plugin_id, ref.raw)
        if policy == DISABLED:
            return ToolResult(ok=False, output=None, error="disabled")
        if not isinstance(arguments, dict):
            return ToolResult(ok=False, output=None, error="arguments must be an object")
        ctx = self._prepare_context(context)

        if policy == ASK and not pre_approved:
            safe_args = self.secrets.redact(arguments, ctx.secrets)
            approval = self.approvals.create(tool_name, safe_args, ctx.caller,
                                             {"plugin_id": ref.plugin_id, "workspace": ctx.workspace,
                                              "destructive": ref.spec.destructive})
            if on_event is not None:
                try:
                    await on_event({"type": "approval_required", "approval_id": approval.id,
                                    "name": tool_name, "arguments": safe_args})
                except Exception:  # noqa: BLE001 — a broken listener must not leave the approval dangling
                    log.exception("approval on_event callback failed")
            approved = await self.approvals.wait(approval, approval_timeout)
            if not approved:
                reason = "approval timed out" if approval.status == "timeout" else "denied by user"
                log.info("tool %s %s (caller=%s)", tool_name, reason, ctx.caller)
                return ToolResult(ok=False, output=None, error=reason)

        started = time.monotonic()
        try:
            result = await entry.executor.execute(ref.raw, arguments, ctx)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            result = ToolResult(ok=False, output=None, error=f"{type(exc).__name__}: {exc}")
        if not isinstance(result, ToolResult):
            result = ToolResult(ok=True, output=result)
        log.info("tool %s caller=%s ok=%s %.0fms", tool_name, ctx.caller, result.ok,
                 (time.monotonic() - started) * 1000)
        return ToolResult(ok=result.ok, output=self.secrets.redact(result.output, ctx.secrets),
                          error=self.secrets.redact(result.error, ctx.secrets) if result.error else None)

    # ================================================================== MCP management
    def _load_mcp_configs(self) -> None:
        for row in self.db.query("SELECT * FROM mcp_servers ORDER BY created_at"):
            cfg = McpServerConfig(id=row["id"], name=row["name"], transport=row["transport"],
                                  command=row.get("command"), args=json.loads(row.get("args") or "[]"),
                                  env=json.loads(row.get("env") or "{}"), url=row.get("url"),
                                  headers=json.loads(row.get("headers") or "{}"),
                                  enabled=bool(row.get("enabled", 1)), created_at=row["created_at"])
            try:
                self._attach_mcp(cfg)
            except ValueError as exc:
                self.load_errors.append({"mcp": cfg.name, "error": str(exc)})

    def _attach_mcp(self, cfg: McpServerConfig) -> McpClient:
        client = McpClient(cfg)
        if cfg.plugin_id in self._entries and self._entries[cfg.plugin_id].kind != "mcp":
            raise ValueError(f"MCP server name conflicts with plugin {cfg.plugin_id}")
        self._mcp[cfg.id] = client
        self._register(PluginEntry(plugin_id=cfg.plugin_id, kind="mcp", executor=client, name=cfg.name,
                                   version=str(client.server_info.get("version") or "mcp"),
                                   description=f"MCP server ({cfg.transport})", permissions=["mcp"],
                                   approval_mode=ASK))
        return client

    async def _connect_all_mcp(self) -> None:
        clients = [c for c in self._mcp.values() if c.cfg.enabled]
        if clients:
            await asyncio.gather(*(self._safe_connect(c) for c in clients))
            self._rebuild_index()

    async def _safe_connect(self, client: McpClient) -> None:
        try:
            await client.connect()
        except McpError as exc:
            log.warning("MCP server %s failed to connect: %s", client.cfg.name, exc)
        entry = self._entries.get(client.plugin_id)
        if entry is not None:
            entry.error = client.error
            if client.server_info.get("version"):
                entry.version = str(client.server_info["version"])

    def list_mcp(self) -> list[dict]:
        return [c.info() for c in self._mcp.values()]

    def get_mcp(self, server_id: str) -> McpClient:
        client = self._mcp.get(server_id)
        if client is None:
            raise KeyError(f"unknown MCP server: {server_id}")
        return client

    async def add_mcp(self, data: dict, connect: bool = True) -> dict:
        cfg = McpServerConfig(name=str(data.get("name") or "").strip(), transport=str(data.get("transport") or ""),
                              command=data.get("command"), args=list(data.get("args") or []),
                              env={str(k): str(v) for k, v in (data.get("env") or {}).items()},
                              url=data.get("url"),
                              headers={str(k): str(v) for k, v in (data.get("headers") or {}).items()})
        cfg.validate()
        if any(c.cfg.slug == cfg.slug for c in self._mcp.values()):
            raise ValueError(f"an MCP server named {cfg.name!r} already exists")
        client = self._attach_mcp(cfg)
        self.db.execute(
            "INSERT INTO mcp_servers(id, name, transport, command, args, env, url, headers, enabled, created_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (cfg.id, cfg.name, cfg.transport, cfg.command, json.dumps(cfg.args), json.dumps(cfg.env), cfg.url,
             json.dumps(cfg.headers), 1, cfg.created_at))
        if connect:
            await self._safe_connect(client)
        self._rebuild_index()
        return client.info()

    async def connect_mcp(self, server_id: str) -> dict:
        client = self.get_mcp(server_id)
        await self._safe_connect(client)
        self._rebuild_index()
        return client.info()

    async def remove_mcp(self, server_id: str) -> bool:
        client = self._mcp.pop(server_id, None)
        if client is None:
            return False
        with contextlib.suppress(Exception):
            await client.close()
        self._entries.pop(client.plugin_id, None)
        self.db.execute("DELETE FROM mcp_servers WHERE id=?", (server_id,))
        self.db.execute("DELETE FROM plugin_state WHERE plugin_id=?", (client.plugin_id,))
        self.db.execute("DELETE FROM plugin_tool_policies WHERE plugin_id=?", (client.plugin_id,))
        self._rebuild_index()
        return True


__all__ = ["PluginRegistry", "PluginEntry", "BuiltinPlugin", "AUTO", "ASK", "DISABLED"]
