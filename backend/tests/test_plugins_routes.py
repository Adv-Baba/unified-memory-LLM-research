"""Plugin/MCP/approvals/secrets REST routes through a FastAPI app containing only our routers."""

from __future__ import annotations

import json
import threading
import time

from fastapi.testclient import TestClient

from ..core.interfaces import ToolContext
from .plugins_automation_fakes import FAKE_MCP_SERVER, PYTHON, build_app, make_container


def test_plugin_routes_end_to_end(tmp_path):
    c = make_container(tmp_path)
    app = build_app(c)
    script = tmp_path / "fake_mcp.py"
    script.write_text(FAKE_MCP_SERVER)
    ws = tmp_path / "workspaces" / "routes"
    ws.mkdir(parents=True)
    (ws / "hello.txt").write_text("hello routes")

    with TestClient(app) as client:
        plugins = client.get("/api/plugins").json()
        fs = next(p for p in plugins if p["id"] == "filesystem")
        assert set(fs) >= {"id", "name", "version", "description", "kind", "enabled", "approval_mode", "permissions", "tools"}
        assert set(fs["tools"][0]) >= {"name", "description", "policy", "parameters"}

        tools = client.get("/api/tools").json()
        assert any(t["function"]["name"] == "read_file" for t in tools)

        r = client.post("/api/tools/read_file/test", json={"arguments": {"path": "hello.txt"}, "workspace": str(ws)})
        assert r.status_code == 200 and r.json()["ok"] and r.json()["output"]["content"] == "hello routes"
        assert client.post("/api/tools/nope/test", json={"arguments": {}}).status_code == 404

        assert client.post("/api/plugins/filesystem/disable").json()["enabled"] is False
        r = client.post("/api/tools/read_file/test", json={"arguments": {"path": "hello.txt"}, "workspace": str(ws)})
        assert r.json() == {"ok": False, "output": None, "error": "disabled"}
        assert client.post("/api/plugins/filesystem/enable").json()["enabled"] is True
        assert client.post("/api/plugins/nope/enable").status_code == 404

        r = client.put("/api/plugins/terminal/policy", json={"policy": "auto", "tool": "run_command"})
        assert r.status_code == 200
        assert next(t for t in r.json()["tools"] if t["name"] == "run_command")["policy"] == "auto"
        assert client.put("/api/plugins/terminal/policy", json={"policy": "maybe"}).status_code == 400

        # secrets: names only
        assert client.put("/api/secrets/MY_KEY", json={"value": "abcd-1234"}).status_code == 200
        listed = client.get("/api/secrets").json()
        assert [s["name"] for s in listed] == ["MY_KEY"] and "abcd-1234" not in json.dumps(listed)
        assert client.delete("/api/secrets/MY_KEY").status_code == 200
        assert client.delete("/api/secrets/MY_KEY").status_code == 404

        # MCP
        r = client.post("/api/mcp", json={"name": "fake", "transport": "stdio", "command": PYTHON, "args": [str(script)]})
        assert r.status_code == 200, r.text
        mcp = r.json()
        assert mcp["status"] == "connected" and mcp["tool_count"] == 3
        assert set(mcp) >= {"id", "name", "transport", "command", "args", "url", "status", "error", "tool_count"}
        assert client.get("/api/mcp").json()[0]["id"] == mcp["id"]
        assert client.post(f"/api/mcp/{mcp['id']}/connect").json()["status"] == "connected"
        assert client.post("/api/mcp", json={"name": "x", "transport": "carrier-pigeon"}).status_code == 400
        assert any(p["kind"] == "mcp" for p in client.get("/api/plugins").json())
        assert client.delete(f"/api/mcp/{mcp['id']}").status_code == 200
        assert client.delete(f"/api/mcp/{mcp['id']}").status_code == 404

        # approvals: an "ask" tool call from another caller blocks until approved via REST
        result: dict = {}

        def call_tool():
            fut = client.portal.start_task_soon(
                lambda: c.plugins.execute("write_file", {"path": "w.txt", "content": "via approval"},
                                          ToolContext(workspace=str(ws), caller="agent"), approval_timeout=10))
            result["res"] = fut.result(timeout=15)

        th = threading.Thread(target=call_tool)
        th.start()
        pending = []
        for _ in range(100):
            pending = client.get("/api/tools/approvals").json()
            if pending:
                break
            time.sleep(0.05)
        assert pending and pending[0]["tool"] == "write_file" and pending[0]["caller"] == "agent"
        r = client.post("/api/tools/approve", json={"approval_id": pending[0]["id"], "approved": True})
        assert r.status_code == 200
        th.join(10)
        assert result["res"].ok and (ws / "w.txt").read_text() == "via approval"
        assert client.post("/api/tools/approve", json={"approval_id": pending[0]["id"], "approved": True}).status_code == 404

        r = client.post("/api/plugins/reload")
        assert r.status_code == 200 and any(p["id"] == "git" for p in r.json()["plugins"])
