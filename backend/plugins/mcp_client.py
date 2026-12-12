"""MCP (Model Context Protocol) client adapter -> ToolExecutor.

Transports (stdlib only):
* ``stdio``: spawn the server process; newline-delimited JSON-RPC 2.0 over stdin/stdout.
* ``http``: Streamable HTTP; POST JSON-RPC to the URL, accept ``application/json`` or ``text/event-stream``
  responses, keep the ``Mcp-Session-Id`` header across requests (urllib in a worker thread).

Handshake: ``initialize`` -> ``notifications/initialized`` -> ``tools/list`` (paginated); calls use ``tools/call``.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..core.interfaces import ToolContext, ToolExecutor, ToolResult, ToolSpec

log = logging.getLogger("tt.plugins.mcp")

PROTOCOL_VERSION = "2025-06-18"
CLIENT_INFO = {"name": "tt-aistudio", "version": "1.0.0"}
DEFAULT_TIMEOUT = 60.0


class McpError(Exception):
    pass


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]+", "_", name.strip()).strip("_").lower()
    return s or "mcp"


@dataclass
class McpServerConfig:
    name: str
    transport: str  # stdio | http
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    enabled: bool = True
    created_at: float = field(default_factory=time.time)

    @property
    def slug(self) -> str:
        return slugify(self.name)

    @property
    def plugin_id(self) -> str:
        return f"mcp-{self.slug}"

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("name is required")
        if self.transport not in ("stdio", "http"):
            raise ValueError("transport must be 'stdio' or 'http'")
        if self.transport == "stdio" and not self.command:
            raise ValueError("command is required for stdio transport")
        if self.transport == "http" and not (self.url and self.url.startswith(("http://", "https://"))):
            raise ValueError("url (http/https) is required for http transport")
        if not isinstance(self.args, list) or not all(isinstance(a, str) for a in self.args):
            raise ValueError("args must be a list of strings")


# ---------------------------------------------------------------------------------------- transports
class StdioTransport:
    def __init__(self, cfg: McpServerConfig) -> None:
        self.cfg = cfg
        self.proc: asyncio.subprocess.Process | None = None
        self._pending: dict[Any, asyncio.Future] = {}
        self._reader: asyncio.Task | None = None
        self._stderr_task: asyncio.Task | None = None
        self.stderr_tail: list[str] = []
        self._ids = itertools.count(1)
        self._write_lock = asyncio.Lock()

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def start(self) -> None:
        env = {**os.environ, **(self.cfg.env or {})}
        self.proc = await asyncio.create_subprocess_exec(
            self.cfg.command, *(self.cfg.args or []), stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, env=env,
            limit=16 * 1024 * 1024, start_new_session=True)
        self._reader = asyncio.create_task(self._read_loop())
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        assert self.proc and self.proc.stderr
        with contextlib.suppress(Exception):
            async for line in self.proc.stderr:
                self.stderr_tail = (self.stderr_tail + [line.decode("utf-8", "replace").rstrip()])[-50:]

    async def _read_loop(self) -> None:
        assert self.proc and self.proc.stdout
        try:
            while True:
                line = await self.proc.stdout.readline()
                if not line:
                    break
                try:
                    msg = json.loads(line)
                except ValueError:
                    continue  # servers sometimes log garbage on stdout
                for m in (msg if isinstance(msg, list) else [msg]):
                    await self._dispatch(m)
        except Exception as exc:  # noqa: BLE001
            log.debug("mcp stdio reader stopped: %s", exc)
        finally:
            err = McpError("MCP server process exited" + (f": {self.stderr_tail[-1]}" if self.stderr_tail else ""))
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(err)
            self._pending.clear()

    async def _dispatch(self, msg: dict) -> None:
        if not isinstance(msg, dict):
            return
        if "method" in msg and "id" in msg:  # server -> client request
            if msg["method"] == "ping":
                await self._write({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
            else:
                await self._write({"jsonrpc": "2.0", "id": msg["id"],
                                   "error": {"code": -32601, "message": "method not supported by client"}})
            return
        if "id" in msg and ("result" in msg or "error" in msg):
            fut = self._pending.pop(msg["id"], None)
            if fut and not fut.done():
                fut.set_result(msg)

    async def _write(self, obj: dict) -> None:
        if not self.alive or not self.proc or not self.proc.stdin:
            raise McpError("MCP server is not running")
        async with self._write_lock:
            self.proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
            await self.proc.stdin.drain()

    async def request(self, method: str, params: dict | None, timeout: float) -> dict:
        rid = next(self._ids)
        fut = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        msg = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        try:
            await self._write(msg)
            return await asyncio.wait_for(fut, timeout)
        except asyncio.TimeoutError as exc:
            raise McpError(f"MCP request {method} timed out after {timeout:g}s") from exc
        finally:
            self._pending.pop(rid, None)

    async def notify(self, method: str, params: dict | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        await self._write(msg)

    async def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        with contextlib.suppress(Exception):
            if proc.stdin:
                proc.stdin.close()
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), 2.0)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), 3.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        await proc.wait()
        for task in (self._reader, self._stderr_task):
            if task:
                task.cancel()
                with contextlib.suppress(BaseException):
                    await task
        self.proc = None


class HttpTransport:
    def __init__(self, cfg: McpServerConfig) -> None:
        self.cfg = cfg
        self.session_id: str | None = None
        self.protocol_version: str | None = None
        self._ids = itertools.count(1)
        self._started = False

    @property
    def alive(self) -> bool:
        return self._started

    async def start(self) -> None:
        self._started = True

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
             **(self.cfg.headers or {})}
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            h["MCP-Protocol-Version"] = self.protocol_version
        return h

    def _post(self, payload: dict, timeout: float, expect_id: Any) -> dict | None:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.cfg.url or "", data=data, headers=self._headers(), method="POST")
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            body = exc.read(4000).decode("utf-8", "replace")
            raise McpError(f"HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise McpError(f"connection failed: {exc.reason}") from exc
        with resp:
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self.session_id = sid
            if expect_id is None or resp.status == 202:
                return None
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/event-stream" in ctype:
                return self._read_sse(resp, expect_id)
            raw = resp.read()
            if not raw:
                return None
            msg = json.loads(raw)
            if isinstance(msg, list):
                msg = next((m for m in msg if isinstance(m, dict) and m.get("id") == expect_id), None)
            return msg

    @staticmethod
    def _read_sse(resp: Any, expect_id: Any) -> dict | None:
        data_lines: list[str] = []
        for raw in resp:
            line = raw.decode("utf-8", "replace").rstrip("\r\n")
            if line.startswith("data:"):
                data_lines.append(line[5:].lstrip())
            elif line == "" and data_lines:
                try:
                    msg = json.loads("\n".join(data_lines))
                except ValueError:
                    msg = None
                data_lines = []
                for m in (msg if isinstance(msg, list) else [msg]):
                    if isinstance(m, dict) and m.get("id") == expect_id and ("result" in m or "error" in m):
                        return m
        if data_lines:
            with contextlib.suppress(ValueError):
                m = json.loads("\n".join(data_lines))
                if isinstance(m, dict) and m.get("id") == expect_id:
                    return m
        return None

    async def request(self, method: str, params: dict | None, timeout: float) -> dict:
        rid = next(self._ids)
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            msg["params"] = params
        res = await asyncio.to_thread(self._post, msg, timeout, rid)
        if res is None:
            raise McpError(f"no response to {method}")
        return res

    async def notify(self, method: str, params: dict | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        await asyncio.to_thread(self._post, msg, 30.0, None)

    async def close(self) -> None:
        if self.session_id and self.cfg.url:
            def _delete() -> None:
                req = urllib.request.Request(self.cfg.url or "", headers=self._headers(), method="DELETE")
                with contextlib.suppress(Exception):
                    urllib.request.urlopen(req, timeout=5).close()
            await asyncio.to_thread(_delete)
        self.session_id = None
        self._started = False


TRANSPORTS = {"stdio": StdioTransport, "http": HttpTransport}


# ---------------------------------------------------------------------------------------- client
class McpClient(ToolExecutor):
    def __init__(self, cfg: McpServerConfig, request_timeout: float = DEFAULT_TIMEOUT) -> None:
        cfg.validate()
        self.cfg = cfg
        self.plugin_id = cfg.plugin_id
        self.request_timeout = request_timeout
        self.status = "disconnected"  # disconnected | connecting | connected | error
        self.error: str | None = None
        self.server_info: dict = {}
        self._tools: list[dict] = []
        self._transport: Any = None
        self._lock = asyncio.Lock()

    @property
    def tool_count(self) -> int:
        return len(self._tools)

    def info(self) -> dict[str, Any]:
        return {"id": self.cfg.id, "name": self.cfg.name, "transport": self.cfg.transport,
                "command": self.cfg.command, "args": list(self.cfg.args or []), "url": self.cfg.url,
                "status": self.status, "error": self.error, "tool_count": self.tool_count,
                "plugin_id": self.plugin_id, "enabled": self.cfg.enabled, "server_info": self.server_info}

    async def _rpc(self, method: str, params: dict | None = None, timeout: float | None = None) -> Any:
        resp = await self._transport.request(method, params, timeout or self.request_timeout)
        if "error" in resp and resp["error"]:
            err = resp["error"]
            raise McpError(f"{method}: {err.get('message', err)}")
        return resp.get("result") or {}

    async def connect(self, timeout: float = 30.0) -> None:
        async with self._lock:
            await self._close_transport()
            self.status, self.error = "connecting", None
            try:
                self._transport = TRANSPORTS[self.cfg.transport](self.cfg)
                await self._transport.start()
                init = await self._rpc("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                                                      "clientInfo": CLIENT_INFO}, timeout)
                self.server_info = init.get("serverInfo") or {}
                if isinstance(self._transport, HttpTransport):
                    self._transport.protocol_version = init.get("protocolVersion") or PROTOCOL_VERSION
                await self._transport.notify("notifications/initialized")
                tools: list[dict] = []
                cursor = None
                for _ in range(50):
                    res = await self._rpc("tools/list", {"cursor": cursor} if cursor else {}, timeout)
                    tools.extend(t for t in res.get("tools") or [] if isinstance(t, dict) and t.get("name"))
                    cursor = res.get("nextCursor")
                    if not cursor:
                        break
                self._tools = tools
                self.status = "connected"
            except Exception as exc:  # noqa: BLE001
                self.status, self.error = "error", str(exc) or type(exc).__name__
                self._tools = []
                await self._close_transport()
                raise McpError(self.error) from exc

    def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec(name=t["name"], description=t.get("description") or "",
                         parameters=t.get("inputSchema") or {"type": "object", "properties": {}},
                         plugin_id=self.plugin_id,
                         destructive=bool((t.get("annotations") or {}).get("destructiveHint", False)))
                for t in self._tools]

    async def execute(self, tool: str, arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        if self.status != "connected" or self._transport is None or not self._transport.alive:
            try:
                await self.connect()
            except McpError as exc:
                return ToolResult(ok=False, output=None, error=f"MCP server unavailable: {exc}")
        try:
            res = await self._rpc("tools/call", {"name": tool, "arguments": arguments or {}})
        except McpError as exc:
            if self._transport is not None and not self._transport.alive:
                self.status, self.error = "error", str(exc)
            return ToolResult(ok=False, output=None, error=str(exc))
        output = self._format_result(res)
        if res.get("isError"):
            return ToolResult(ok=False, output=output, error=output if isinstance(output, str) else "tool error")
        return ToolResult(ok=True, output=output)

    @staticmethod
    def _format_result(res: dict) -> Any:
        if res.get("structuredContent") is not None:
            return res["structuredContent"]
        content = res.get("content") or []
        texts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("type") == "text"]
        if texts and len(texts) == len(content):
            joined = "\n".join(texts)
            with contextlib.suppress(ValueError):
                return json.loads(joined)
            return joined
        return content

    async def _close_transport(self) -> None:
        if self._transport is not None:
            with contextlib.suppress(Exception):
                await self._transport.close()
            self._transport = None

    async def close(self) -> None:
        async with self._lock:
            await self._close_transport()
            self.status = "disconnected"
