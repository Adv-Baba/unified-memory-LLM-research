"""Test helpers for the plugins + automation suites (fake DB, fake ChatService, container/app builders)."""

from __future__ import annotations

import sqlite3
import sys
import textwrap
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from ..config import AppSettings
from ..container import Container
from ..core.interfaces import GenerationMetrics


class FakeDB:
    """Minimal stand-in implementing the storage.database.Database 4-method contract."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        self._conn.row_factory = lambda cur, row: {d[0]: row[i] for i, d in enumerate(cur.description)}

    def ensure_schema(self, ddl: str) -> None:
        with self._lock:
            self._conn.executescript(ddl)

    def execute(self, sql: str, params: Any = ()) -> int:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).lastrowid or 0

    def query(self, sql: str, params: Any = ()) -> list[dict]:
        with self._lock:
            return list(self._conn.execute(sql, tuple(params)).fetchall())

    def query_one(self, sql: str, params: Any = ()) -> dict | None:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchone()


def make_db() -> Any:
    try:
        from ..storage.database import Database

        db = Database(":memory:")
        db.migrate()
        return db
    except Exception:  # noqa: BLE001 — CORE storage not available: use the fake
        return FakeDB()


@dataclass
class FakeResult:
    text: str
    content: str
    reasoning: str | None = None
    tool_calls: list = field(default_factory=list)
    metrics: GenerationMetrics = field(default_factory=GenerationMetrics)


class FakeChatService:
    def __init__(self, script: list[str] | None = None) -> None:
        self.script = list(script or [])
        self.calls: list[dict] = []

    async def complete(self, messages, params, priority, tools=None, cancel=None):
        self.calls.append({"messages": list(messages), "params": params, "priority": priority})
        text = self.script.pop(0) if self.script else "ok"
        return FakeResult(text=text, content=text,
                          metrics=GenerationMetrics(tokens_generated=len(text.split()), prompt_tokens=10))


class FakeAgents:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def run_single(self, template_id: str, prompt: str, workspace: str | None = None) -> str:
        self.calls.append((template_id, prompt, workspace))
        return f"agent {template_id} done: {prompt}"


def make_settings(tmp: Path) -> AppSettings:
    s = AppSettings()
    s.repo_root = tmp / "repo"
    s.data_dir = tmp / "data"
    s.workspace_root = tmp / "workspaces"
    s.models_root = tmp / "models"
    s.ensure_dirs()
    s.repo_root.mkdir(parents=True, exist_ok=True)
    return s


def make_container(tmp: Path, *, chat: Any = None, tick: float = 0.05) -> Container:
    from ..automation.scheduler import AutomationScheduler
    from ..plugins.approvals import ApprovalBroker
    from ..plugins.registry import PluginRegistry

    settings = make_settings(tmp)
    c = Container(settings=settings)
    c.db = make_db()
    c.approvals = ApprovalBroker()
    c.plugins = PluginRegistry(settings, c.db, c.approvals)
    c.chat_service = chat or FakeChatService()
    c.agents = FakeAgents()
    c.automation = AutomationScheduler(c, tick_seconds=tick)
    return c


def build_app(c: Container) -> FastAPI:
    from ..api import automation_routes, plugin_routes

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await c.plugins.start()
        await c.automation.start()
        try:
            yield
        finally:
            await c.automation.stop()
            await c.plugins.stop()

    app = FastAPI(lifespan=lifespan)
    app.state.container = c
    app.include_router(plugin_routes.router)
    app.include_router(automation_routes.router)
    return app


FAKE_MCP_SERVER = textwrap.dedent(r'''
    import json, sys
    TOOLS = [
        {"name": "echo", "description": "Echo text", "inputSchema": {"type": "object",
         "properties": {"text": {"type": "string"}}, "required": ["text"]}},
        {"name": "add", "description": "Add numbers", "inputSchema": {"type": "object",
         "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}},
        {"name": "fail", "description": "Always errors", "inputSchema": {"type": "object"}},
    ]
    initialized = False
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        mid, method = msg.get("id"), msg.get("method")
        if mid is None:
            if method == "notifications/initialized":
                initialized = True
            continue
        if method == "initialize":
            res = {"protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
                   "serverInfo": {"name": "fake-mcp", "version": "9.9.9"}}
        elif method == "tools/list":
            if not msg.get("params", {}).get("cursor"):
                res = {"tools": TOOLS[:2], "nextCursor": "page2"}
            else:
                res = {"tools": TOOLS[2:]}
        elif method == "tools/call":
            p = msg["params"]; a = p.get("arguments") or {}
            if not initialized:
                res = {"content": [{"type": "text", "text": "not initialized"}], "isError": True}
            elif p["name"] == "echo":
                res = {"content": [{"type": "text", "text": "echo: " + a.get("text", "")}]}
            elif p["name"] == "add":
                res = {"content": [{"type": "text", "text": json.dumps({"sum": a["a"] + a["b"]})}]}
            else:
                res = {"content": [{"type": "text", "text": "boom"}], "isError": True}
        else:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid,
                             "error": {"code": -32601, "message": "unknown"}}) + "\n"); sys.stdout.flush()
            continue
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": mid, "result": res}) + "\n")
        sys.stdout.flush()
''')

PYTHON = sys.executable
