"""MCP client: stdio round-trip against a fake server script, Streamable HTTP (JSON + SSE), registry wiring."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from ..core.interfaces import ToolContext
from ..plugins.approvals import ApprovalBroker
from ..plugins.mcp_client import McpClient, McpServerConfig
from ..plugins.registry import PluginRegistry
from .plugins_automation_fakes import FAKE_MCP_SERVER, PYTHON, make_db, make_settings


def run(coro):
    return asyncio.run(coro)


@pytest.fixture()
def server_script(tmp_path):
    p = tmp_path / "fake_mcp.py"
    p.write_text(FAKE_MCP_SERVER)
    return str(p)


def test_stdio_client_round_trip(server_script, tmp_path):
    async def go():
        client = McpClient(McpServerConfig(name="Fake Server", transport="stdio", command=PYTHON, args=[server_script]))
        await client.connect()
        assert client.status == "connected" and client.server_info["name"] == "fake-mcp"
        assert [t.name for t in client.list_tools()] == ["echo", "add", "fail"]  # pagination followed
        ctx = ToolContext(workspace=str(tmp_path))
        res = await client.execute("echo", {"text": "hi"}, ctx)
        assert res.ok and res.output == "echo: hi"
        res = await client.execute("add", {"a": 2, "b": 3}, ctx)
        assert res.ok and res.output == {"sum": 5}
        res = await client.execute("fail", {}, ctx)
        assert not res.ok and res.error == "boom"
        # concurrent requests are matched by id
        outs = await asyncio.gather(*(client.execute("echo", {"text": str(i)}, ctx) for i in range(10)))
        assert [o.output for o in outs] == [f"echo: {i}" for i in range(10)]
        # crash -> auto reconnect on next call
        client._transport.proc.kill()
        await asyncio.sleep(0.2)
        res = await client.execute("echo", {"text": "again"}, ctx)
        assert res.ok and res.output == "echo: again"
        await client.close()
        assert client.status == "disconnected"

    run(go())


def test_stdio_connect_failure_reports_error(tmp_path):
    async def go():
        client = McpClient(McpServerConfig(name="bad", transport="stdio", command=PYTHON, args=["-c", "import sys; sys.exit(2)"]))
        with pytest.raises(Exception):
            await client.connect(timeout=5)
        assert client.status == "error" and client.error

    run(go())


def test_registry_mcp_management_and_policy(server_script, tmp_path):
    settings = make_settings(tmp_path)
    db = make_db()
    ws = tmp_path / "workspaces" / "w"
    ws.mkdir(parents=True)

    async def go():
        broker = ApprovalBroker()
        reg = PluginRegistry(settings, db, broker)
        await reg.start()
        info = await reg.add_mcp({"name": "Fake Server", "transport": "stdio", "command": PYTHON, "args": [server_script]})
        assert info["status"] == "connected" and info["tool_count"] == 3
        names = {t.name for t in reg.list_tools()}
        assert {"fake_server__echo", "fake_server__add", "fake_server__fail"} <= names
        plugin = reg.get_plugin("mcp-fake_server")
        assert plugin["kind"] == "mcp" and plugin["version"] == "9.9.9"
        assert {t["policy"] for t in plugin["tools"]} == {"ask"}
        ctx = ToolContext(workspace=str(ws), caller="agent")

        async def approve(e):
            asyncio.get_running_loop().call_soon(broker.resolve, e["approval_id"], True)

        res = await reg.execute("fake_server__echo", {"text": "yo"}, ctx, on_event=approve)
        assert res.ok and res.output == "echo: yo"
        reg.set_policy("mcp-fake_server", "auto", tool="fake_server__add")
        assert reg.get_policy("mcp-fake_server", "add") == "auto"
        res = await reg.execute("fake_server__add", {"a": 1, "b": 1}, ctx)
        assert res.ok and res.output == {"sum": 2}
        with pytest.raises(ValueError):
            await reg.add_mcp({"name": "fake server", "transport": "stdio", "command": PYTHON})
        with pytest.raises(ValueError):
            await reg.add_mcp({"name": "x", "transport": "http", "url": "ftp://nope"})
        await reg.stop()

        # persisted: a new registry reconnects on start
        reg2 = PluginRegistry(settings, db, ApprovalBroker())
        await reg2.start()
        servers = reg2.list_mcp()
        assert len(servers) == 1 and servers[0]["status"] == "connected" and servers[0]["tool_count"] == 3
        assert reg2.get_policy("mcp-fake_server", "add") == "auto"
        assert await reg2.remove_mcp(servers[0]["id"])
        assert reg2.list_mcp() == [] and not any(t.name.startswith("fake_server__") for t in reg2.list_tools())
        await reg2.stop()

    run(go())


# ------------------------------------------------------------------------------------------- streamable HTTP
class _McpHttp(BaseHTTPRequestHandler):
    sessions: set = set()
    deleted: list = []

    def log_message(self, *a):
        pass

    def do_DELETE(self):
        self.deleted.append(self.headers.get("Mcp-Session-Id"))
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert "text/event-stream" in self.headers.get("Accept", "")
        method, mid = msg.get("method"), msg.get("id")
        if method != "initialize" and self.headers.get("Mcp-Session-Id") not in self.sessions:
            self.send_response(400)
            self.end_headers()
            return
        if mid is None:
            self.send_response(202)
            self.end_headers()
            return
        if method == "initialize":
            sid = "sess-123"
            self.sessions.add(sid)
            body = json.dumps({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": "2025-06-18", "capabilities": {}, "serverInfo": {"name": "http-mcp", "version": "1"}}})
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Mcp-Session-Id", sid)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())
            return
        if method == "tools/list":
            result = {"tools": [{"name": "time", "description": "now", "inputSchema": {"type": "object"}}]}
        else:
            result = {"content": [{"type": "text", "text": "12:00"}], "structuredContent": {"time": "12:00"}}
        # SSE response with a progress notification before the result
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        note = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}})
        final = json.dumps({"jsonrpc": "2.0", "id": mid, "result": result})
        self.wfile.write(f"event: message\ndata: {note}\n\nevent: message\ndata: {final}\n\n".encode())


def test_streamable_http_transport(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _McpHttp)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/mcp"

    async def go():
        client = McpClient(McpServerConfig(name="clock", transport="http", url=url))
        await client.connect()
        assert client.status == "connected" and client._transport.session_id == "sess-123"
        assert [t.name for t in client.list_tools()] == ["time"]
        res = await client.execute("time", {}, ToolContext(workspace=str(tmp_path)))
        assert res.ok and res.output == {"time": "12:00"}
        await client.close()
        assert _McpHttp.deleted == ["sess-123"]

    try:
        run(go())
    finally:
        srv.shutdown()
