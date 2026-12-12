"""Agent efficiency features: thinking off by default, task file ownership, trusted-project preset."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.agents.models import AgentContext
from backend.agents.multiplexer import Multiplexer, ToolGateway, normalize_path, owner_of
from backend.agents.orchestrator import AgentOrchestrator, parse_plan
from backend.agents.repository import AgentRepository
from backend.api import agent_routes
from backend.core.interfaces import ToolContext
from backend.plugins.approvals import ApprovalBroker
from backend.plugins.registry import PluginRegistry
from backend.tests.plugins_automation_fakes import make_db, make_settings
from backend.tests.test_agents_support import FakeChat, FakeDB, make_container, wait_for


def _run(coro):
    return asyncio.run(coro)


class RecordingChat(FakeChat):
    def __init__(self, plan_text: str | None = None) -> None:
        super().__init__(plan_text)
        self.params: list[tuple[str, object]] = []

    async def complete(self, messages, params, priority, tools=None, cancel=None):
        from backend.tests.test_agents_support import role_of

        self.params.append((role_of(messages[0].content), params.thinking))
        return await super().complete(messages, params, priority, tools=tools, cancel=cancel)


# ---------------------------------------------------------------- thinking
def test_agents_run_with_thinking_off_by_default_and_template_can_enable(tmp_path: Path):
    async def main():
        chat = RecordingChat()
        c = make_container(tmp_path, chat)
        orch = AgentOrchestrator(c)
        assert all(t["thinking"] is False for t in orch.list_templates())
        orch.update_template("qa", {"thinking": True})
        assert orch.get_template("qa")["thinking"] is True
        p = orch.create_project("T", "brief", ["coordinator", "backend", "qa"])
        await orch.start_project(p["id"])
        await wait_for(lambda: not orch.is_running(p["id"]))
        by_role: dict[str, set] = {}
        for role, thinking in chat.params:
            by_role.setdefault(role, set()).add(thinking)
        assert by_role["coordinator"] == {False} and by_role["backend"] == {False}
        assert by_role["qa"] == {True}

    _run(main())


def test_custom_template_thinking_roundtrip(tmp_path: Path):
    orch = AgentOrchestrator(make_container(tmp_path))
    t = orch.create_template({"name": "Thinker", "role": "Engineer", "thinking": True})
    assert t["thinking"] is True
    assert orch.create_template({"copy_from": t["id"]})["thinking"] is True
    assert orch.create_template({"name": "Plain"})["thinking"] is False


# ---------------------------------------------------------------- ownership helpers
def test_normalize_and_owner_of():
    assert normalize_path("./src//a.py") == "src/a.py"
    assert normalize_path("/src/a.py") == "src/a.py"
    assert normalize_path("../x") == "" and normalize_path(".") == ""
    assert normalize_path("tests/") == "tests/"
    owned = {"calc.py": "task A", "tests/": "task B"}
    assert owner_of("./calc.py", owned) == "task A"
    assert owner_of("tests/test_x.py", owned) == "task B"
    assert owner_of("tests", owned) == "task B"
    assert owner_of("testsuite.py", owned) is None
    assert owner_of("other.py", owned) is None and owner_of("calc.py", {}) is None


def test_plan_parses_files():
    from backend.agents.templates import builtin

    team = [builtin("coordinator"), builtin("backend"), builtin("qa")]
    text = json.dumps({"tasks": [
        {"id": "a", "title": "Core", "assignee": "backend", "files": ["./core.py", "tests/", "../evil", "core.py"]},
        {"id": "b", "title": "Glue", "assignee": "backend", "files": "app.py, cli.py"},
        {"id": "c", "title": "Verify", "assignee": "qa", "depends_on": ["a"]},
    ]})
    tasks = parse_plan(text, "p", team)
    assert [t.files for t in tasks] == [["core.py", "tests/"], ["app.py", "cli.py"], []]


# ---------------------------------------------------------------- ownership end to end
OWNERSHIP_PLAN = {"tasks": [
    {"id": "t1", "title": "Implement calculator", "assignee": "backend", "files": ["calc.py"],
     "acceptance": "calc.py defines add"},
    {"id": "t2", "title": "Write the tests", "assignee": "architect", "files": ["test_calc.py"],
     "depends_on": ["t1"], "acceptance": "test_calc.py exists"},
]}


def test_write_to_file_owned_by_pending_task_is_refused(tmp_path: Path):
    async def main():
        chat = FakeChat("```json\n" + json.dumps(OWNERSHIP_PLAN) + "\n```")
        c = make_container(tmp_path, chat)
        orch = AgentOrchestrator(c)
        p = orch.create_project("Own", "brief", ["coordinator", "backend", "architect"])
        ws = Path(p["workspace"])
        await orch.start_project(p["id"])
        await wait_for(lambda: not orch.is_running(p["id"]))
        p = orch.get_project(p["id"])
        assert p["status"] == "done", p
        assert [t["files"] for t in p["tasks"]] == [["calc.py"], ["test_calc.py"]]
        results = [e for e in orch.events(p["id"]) if e["type"] == "tool_result"]
        refused = [e for e in results if not e["result"]["ok"]]
        # Backend's write of test_calc.py (owned by the pending architect task) was refused; calc.py was written.
        assert len(refused) == 1 and refused[0]["agent"] == "Backend Engineer"
        assert "owned by task 'Write the tests' (architect)" in refused[0]["result"]["error"]
        # Once task 1 is verified its files are open again, so the architect may touch calc.py and its own file.
        arch_results = [e for e in results if e["agent"] == "System Architect"]
        assert arch_results and all(e["result"]["ok"] for e in arch_results)
        assert (ws / "test_calc.py").exists() and (ws / "calc.py").exists()
        # The task prompt told the backend what it owns and that others' files are read-only.
        backend_prompt = next(m.content for call in chat.calls if call["role"] == "backend"
                              for m in call["messages"] if m.role == "user" and "## Your task" in m.content)
        assert "Files you own: calc.py" in backend_prompt and "read-only for you" in backend_prompt
        assert "owns: test_calc.py" in backend_prompt

    _run(main())


def test_ownership_check_only_applies_to_write_tools():
    ctx = AgentContext(agent_id="a", template_id="backend", name="B", role="r", system_prompt="", workspace="/tmp",
                       owned_elsewhere={"x.py": "task X"})
    assert Multiplexer.ownership_violation(ctx, "read_file", {"path": "x.py"}) is None
    assert Multiplexer.ownership_violation(ctx, "write_file", {"path": "y.py"}) is None
    res = Multiplexer.ownership_violation(ctx, "edit_file", {"path": "./x.py"})
    assert res is not None and not res.ok and "owned by task X" in res.error


# ---------------------------------------------------------------- trusted preset
def test_trusted_auto_allows_workspace_tools_only(tmp_path: Path):
    async def main():
        settings = make_settings(tmp_path)
        broker = ApprovalBroker()
        reg = PluginRegistry(settings, make_db(), broker)
        await reg.start()
        ws = tmp_path / "workspaces" / "proj"
        ws.mkdir(parents=True)
        gw = ToolGateway(reg)
        assert reg.get_policy("filesystem", "write_file") == "ask"

        # trusted: write_file runs without an approval
        res = await gw.execute("write_file", {"path": "a.txt", "content": "hi"}, str(ws), trusted=True)
        assert res.ok and (ws / "a.txt").read_text() == "hi" and broker.list_pending() == []

        # not trusted: the same tool waits for approval
        task = asyncio.create_task(gw.execute("write_file", {"path": "b.txt", "content": "x"}, str(ws)))
        await wait_for(lambda: len(broker.list_pending()) == 1, timeout=5)
        broker.resolve(broker.list_pending()[0]["id"], False)
        assert not (await task).ok and not (ws / "b.txt").exists()

        # trusted never covers network tools
        assert gw.plugin_of("http_request") == "http_client"
        task = asyncio.create_task(gw.execute("http_request", {"method": "GET", "url": "http://127.0.0.1:9"},
                                              str(ws), trusted=True))
        await wait_for(lambda: len(broker.list_pending()) == 1, timeout=5)
        assert broker.list_pending()[0]["tool"] == "http_request"
        broker.resolve(broker.list_pending()[0]["id"], False)
        assert not (await task).ok

        # "disabled" still wins over trusted
        reg.set_policy("filesystem", "disabled", tool="write_file")
        res = await gw.execute("write_file", {"path": "c.txt", "content": "x"}, str(ws), trusted=True)
        assert not res.ok and res.error == "disabled"
        await reg.stop()

    _run(main())


def test_trusted_project_routes(tmp_path: Path):
    c = make_container(tmp_path)
    c.agents = AgentOrchestrator(c)
    app = FastAPI()
    app.state.container = c
    app.include_router(agent_routes.router)
    client = TestClient(app)
    p = client.post("/api/projects", json={"name": "Trusty", "brief": "b", "team": ["backend"], "trusted": True}).json()
    assert p["trusted"] is True
    assert client.get("/api/projects").json()[0]["trusted"] is True
    p2 = client.patch(f"/api/projects/{p['id']}", json={"trusted": False}).json()
    assert p2["trusted"] is False and client.get(f"/api/projects/{p['id']}").json()["trusted"] is False
    assert client.post("/api/projects", json={"name": "Default"}).json()["trusted"] is False
    assert client.patch("/api/projects/nope", json={"trusted": True}).status_code == 404
    msgs = [e["content"] for e in client.get(f"/api/projects/{p['id']}/events").json() if e["type"] == "agent_message"]
    assert any("Trusted mode off" in m for m in msgs)
    t = client.put("/api/agents/templates/backend", json={"thinking": True}).json()
    assert t["thinking"] is True


def test_trusted_flag_reaches_tool_calls_during_a_run(tmp_path: Path):
    class FakePlugins:
        def __init__(self) -> None:
            self.calls: list[tuple[str, bool]] = []

        def list_tools(self, allowed):
            from backend.agents.workspace import FALLBACK_SPECS

            return [s for s in FALLBACK_SPECS if s.name == "write_file"]

        def resolve_tool(self, name):
            return type("Ref", (), {"plugin_id": "filesystem"})()

        async def execute(self, name, arguments, ctx: ToolContext, on_event=None, pre_approved=False):
            from backend.core.interfaces import ToolResult

            self.calls.append((name, pre_approved))
            return ToolResult(True, {"path": arguments.get("path")})

    async def main():
        c = make_container(tmp_path)
        c.plugins = FakePlugins()
        orch = AgentOrchestrator(c)
        p = orch.create_project("Trusted run", "brief", ["coordinator", "backend"], trusted=True)
        await orch.start_project(p["id"])
        await wait_for(lambda: not orch.is_running(p["id"]))
        assert c.plugins.calls and all(pre for _, pre in c.plugins.calls)

        c.plugins.calls.clear()
        p2 = orch.create_project("Untrusted run", "brief", ["coordinator", "backend"])
        await orch.start_project(p2["id"])
        await wait_for(lambda: not orch.is_running(p2["id"]))
        assert c.plugins.calls and not any(pre for _, pre in c.plugins.calls)

    _run(main())


# ---------------------------------------------------------------- migration
def test_old_database_is_migrated(tmp_path: Path):
    db = FakeDB()
    db.ensure_schema("""
    CREATE TABLE agent_templates (id TEXT PRIMARY KEY, name TEXT NOT NULL, role TEXT NOT NULL,
        persona_prompt TEXT NOT NULL, allowed_tools TEXT NOT NULL DEFAULT '[]', max_steps INTEGER NOT NULL DEFAULT 30,
        temperature REAL NOT NULL DEFAULT 0.2, builtin INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL, updated_at REAL NOT NULL);
    CREATE TABLE agent_projects (id TEXT PRIMARY KEY, name TEXT NOT NULL, brief TEXT NOT NULL, workspace TEXT NOT NULL,
        team TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'idle', error TEXT,
        created_at REAL NOT NULL, updated_at REAL NOT NULL);
    CREATE TABLE agent_tasks (id TEXT PRIMARY KEY, project_id TEXT NOT NULL, ord INTEGER NOT NULL DEFAULT 0,
        title TEXT NOT NULL, description TEXT NOT NULL DEFAULT '', assignee TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending', depends_on TEXT NOT NULL DEFAULT '[]',
        acceptance TEXT NOT NULL DEFAULT '', result TEXT NOT NULL DEFAULT '', attempts INTEGER NOT NULL DEFAULT 0,
        updated_at REAL NOT NULL);
    INSERT INTO agent_projects VALUES ('old', 'Old', 'b', '/tmp/x', '[]', 'idle', NULL, 1, 1);
    INSERT INTO agent_tasks (id, project_id, title, assignee, updated_at) VALUES ('t', 'old', 'T', 'backend', 1);
    """)
    repo = AgentRepository(db)
    AgentRepository(db)  # idempotent
    assert repo.get_project("old").trusted is False
    assert repo.list_tasks("old")[0].files == []
    assert repo.get_template("backend").thinking is False
