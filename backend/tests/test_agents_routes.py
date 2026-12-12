"""Route smoke tests: an app containing only the agent router."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.agents.orchestrator import AgentOrchestrator
from backend.api import agent_routes
from backend.tests.test_agents_support import make_container


def _app(tmp_path: Path):
    c = make_container(tmp_path)
    c.agents = AgentOrchestrator(c)
    app = FastAPI()
    app.state.container = c
    app.include_router(agent_routes.router)
    return app, c


def _wait_status(client, pid, statuses, timeout=20.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        p = client.get(f"/api/projects/{pid}").json()
        if p["status"] in statuses:
            return p
        time.sleep(0.05)
    raise AssertionError(f"project never reached {statuses}: {p['status']}")


def test_template_routes(tmp_path: Path):
    app, _ = _app(tmp_path)
    with TestClient(app) as client:
        r = client.get("/api/agents/templates")
        assert r.status_code == 200 and len(r.json()) == 6
        assert set(r.json()[0]) >= {"id", "name", "role", "persona_prompt", "allowed_tools", "max_steps",
                                     "temperature", "builtin"}
        r = client.post("/api/agents/templates", json={"name": "Docs Writer", "role": "Technical Writer",
                                                        "persona_prompt": "Write docs.", "allowed_tools": ["filesystem"]})
        assert r.status_code == 201
        tid = r.json()["id"]
        r = client.put(f"/api/agents/templates/{tid}", json={"temperature": 0.7})
        assert r.status_code == 200 and r.json()["temperature"] == 0.7
        assert client.delete("/api/agents/templates/backend").status_code == 400
        assert client.delete(f"/api/agents/templates/{tid}").status_code == 200
        assert client.delete(f"/api/agents/templates/{tid}").status_code == 404
        assert client.put("/api/agents/templates/missing", json={"name": "x"}).status_code == 404
        assert client.post("/api/agents/templates", json={"copy_from": "qa"}).status_code == 201
        assert client.post("/api/agents/templates", json={"copy_from": "zzz"}).status_code == 404


def test_project_routes_full_run(tmp_path: Path):
    app, c = _app(tmp_path)
    with TestClient(app) as client:
        r = client.post("/api/projects", json={"name": "Route App", "brief": "calculator",
                                               "team": ["coordinator", "backend", "reviewer", "qa"]})
        assert r.status_code == 201, r.text
        p = r.json()
        pid = p["id"]
        assert p["status"] == "idle" and Path(p["workspace"]).is_dir() and len(p["agents"]) == 4
        assert client.post("/api/projects", json={"name": "x", "team": ["nope"]}).status_code == 400
        assert client.post(f"/api/projects/{pid}/pause").status_code == 409
        backend = next(a for a in p["agents"] if a["template_id"] == "backend")
        r = client.post(f"/api/projects/{pid}/guidance", json={"agent_id": backend["id"], "message": "keep it small"})
        assert r.status_code == 200 and r.json()["delivered_to"] == [backend["id"]]
        assert client.post(f"/api/projects/{pid}/guidance", json={"agent_id": "zz", "message": "x"}).status_code == 404
        assert client.post(f"/api/projects/{pid}/start").status_code == 200
        p = _wait_status(client, pid, {"done", "failed"})
        assert p["status"] == "done", p
        assert all(t["status"] == "verified" for t in p["tasks"])
        assert set(p["tasks"][0]) >= {"id", "title", "description", "assignee", "status", "depends_on", "acceptance",
                                      "result"}
        assert set(p["agents"][0]) >= {"id", "template_id", "name", "status", "steps_used"}
        listing = client.get("/api/projects").json()
        assert listing[0]["id"] == pid and listing[0]["task_counts"]["verified"] == 2
        evs = client.get(f"/api/projects/{pid}/events").json()
        assert evs and {"type", "seq", "ts"} <= set(evs[0])
        later = client.get(f"/api/projects/{pid}/events", params={"since": evs[-3]["seq"]}).json()
        assert len(later) == 2
        files = client.get(f"/api/projects/{pid}/files").json()
        assert any(f["path"] == "calc.py" for f in files)
        f = client.get(f"/api/projects/{pid}/file", params={"path": "calc.py"}).json()
        assert f["content"].startswith("def add")
        assert client.get(f"/api/projects/{pid}/file", params={"path": "../../etc/passwd"}).status_code == 400
        assert client.get(f"/api/projects/{pid}/file", params={"path": "missing.py"}).status_code == 404
        d = client.get(f"/api/projects/{pid}/diff").json()
        assert "+def add" in d["diff"]
        assert client.get(f"/api/projects/{pid}/diff", params={"format": "text"}).text == d["diff"]
        assert client.get("/api/projects/nope").status_code == 404
        assert client.post("/api/projects/nope/start").status_code == 404
        assert client.get("/api/projects/nope/events").status_code == 404
        assert client.get("/api/projects/nope/events/stream").status_code == 404
        assert client.delete(f"/api/projects/{pid}").status_code == 200
        assert client.get(f"/api/projects/{pid}").status_code == 404


def test_stop_route(tmp_path: Path):
    app, c = _app(tmp_path)
    import asyncio

    async def block(role):
        if role == "backend":
            await asyncio.Event().wait()

    c.chat_service.gate = block
    with TestClient(app) as client:
        pid = client.post("/api/projects", json={"name": "S", "brief": "b",
                                                 "team": ["coordinator", "backend", "qa"]}).json()["id"]
        client.post(f"/api/projects/{pid}/start")
        deadline = time.monotonic() + 10
        while not any(x["role"] == "backend" for x in c.chat_service.calls):
            assert time.monotonic() < deadline
            time.sleep(0.02)
        r = client.post(f"/api/projects/{pid}/stop")
        assert r.status_code == 200 and r.json()["status"] == "stopped"


def test_orchestrator_missing_returns_503(tmp_path: Path):
    c = make_container(tmp_path)
    app = FastAPI()
    app.state.container = c
    app.include_router(agent_routes.router)
    with TestClient(app) as client:
        assert client.get("/api/projects").status_code == 503
