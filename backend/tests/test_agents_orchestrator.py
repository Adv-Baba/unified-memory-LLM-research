"""End-to-end orchestration tests for the Sub-Agent Studio (fake chat service, real temp workspace)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from backend.agents.orchestrator import (AgentOrchestrator, ProjectStateError, default_plan, extract_json,
                                         parse_plan, qa_verdict, review_verdict)
from backend.agents.repository import AgentRepository
from backend.tests.test_agents_support import FakeChat, FakeDB, make_container, wait_for

TEAM = ["coordinator", "backend", "reviewer", "qa"]


def _run(coro):
    return asyncio.run(coro)


async def _finish(orch: AgentOrchestrator, pid: str, timeout: float = 20.0) -> dict:
    await wait_for(lambda: not orch.is_running(pid), timeout=timeout)
    return orch.get_project(pid)


def _types(orch, pid):
    return [e["type"] for e in orch.events(pid)]


# ---------------------------------------------------------------- end to end
def test_end_to_end_project_verified(tmp_path: Path):
    async def main():
        c = make_container(tmp_path)
        orch = AgentOrchestrator(c)
        await orch.start()
        p = orch.create_project("Calc App", "Build a tiny calculator library with tests", TEAM)
        ws = Path(p["workspace"])
        assert ws.parent == (tmp_path / "workspaces").resolve()
        assert (ws / ".git").exists() and (ws / "README.md").exists()
        await orch.start_project(p["id"])
        p = await _finish(orch, p["id"])
        assert p["status"] == "done", p
        assert [t["status"] for t in p["tasks"]] == ["verified", "verified"]
        assert [t["assignee"] for t in p["tasks"]] == ["backend", "qa"]
        assert p["tasks"][1]["depends_on"] == [p["tasks"][0]["id"]]
        assert "exit 0" in p["tasks"][1]["result"] and "ok: 1 passed" in p["tasks"][1]["result"]
        assert (ws / "calc.py").read_text() .startswith("def add")
        assert (ws / "test_calc.py").exists()
        types = _types(orch, p["id"])
        for t in ("status", "task_update", "agent_message", "tool_call", "tool_result", "terminal", "file_changed"):
            assert t in types, t
        terms = [e for e in orch.events(p["id"]) if e["type"] == "terminal"]
        assert terms and all(e["exit_code"] == 0 for e in terms) and terms[0]["agent"] == "QA Verifier"
        changed = {e["path"] for e in orch.events(p["id"]) if e["type"] == "file_changed"}
        assert {"calc.py", "test_calc.py"} <= changed
        assert orch.events(p["id"])[-1] == {**orch.events(p["id"])[-1], "type": "status", "status": "done"}
        diff = orch.diff(p["id"])
        assert "calc.py" in diff and "+def add" in diff
        files = {f["path"] for f in orch.files(p["id"])}
        assert {"calc.py", "test_calc.py", "README.md"} <= files and not any(f == ".git" or f.startswith(".git/") for f in files)
        agents = {a["template_id"]: a for a in p["agents"]}
        assert agents["backend"]["steps_used"] >= 2 and agents["qa"]["steps_used"] >= 4
        # since= filtering
        evs = orch.events(p["id"])
        assert orch.events(p["id"], since=evs[-2]["seq"]) == evs[-1:]
        # every LLM call went through the AGENT priority
        assert all(int(call["priority"]) == 2 for call in c.chat_service.calls)
        await orch.stop()

    _run(main())


def test_history_isolation_and_transient_reset(tmp_path: Path):
    async def main():
        c = make_container(tmp_path)
        orch = AgentOrchestrator(c)
        p = orch.create_project("Iso", "brief", TEAM)
        await orch.start_project(p["id"])
        await _finish(orch, p["id"])
        chat: FakeChat = c.chat_service
        for call in chat.calls:
            sys_prompt = call["messages"][0].content
            others = [m.content for m in call["messages"][1:]]
            if call["role"] == "reviewer":
                assert not any("Writing files." in o for o in others)  # backend's own output never leaks
                assert call["tools"] and {t.name for t in call["tools"]} == {"write_file", "read_file", "list_dir"}
            if call["role"] == "backend":
                assert not any("VERDICT" in o for o in others)
            assert sys_prompt.count("You are the") == 1
            if call["role"] == "coordinator":
                assert call["tools"] is None
        ctxs = orch._contexts[p["id"]]
        by_role = {x.template_id: x for x in ctxs.values()}
        assert all("VERDICT" not in m["content"] for m in by_role["backend"].history)
        assert any("VERDICT: APPROVE" in m["content"] for m in by_role["reviewer"].history)
        # persisted history matches the in-memory isolated context
        assert orch.repo.get_history(by_role["backend"].agent_id) == by_role["backend"].history
        # switching agents resets transient state on the shared slab, never reloads
        assert orch.mux.switches > 0
        assert c.engine_manager.provider.transient_resets == orch.mux.switches
        assert c.engine_manager.provider.reloads == 0

    _run(main())


# ---------------------------------------------------------------- lifecycle
def test_pause_and_resume(tmp_path: Path):
    async def main():
        chat = FakeChat()
        gate = asyncio.Event()
        first = asyncio.Event()

        async def hook(role):
            first.set()
            await gate.wait()

        chat.gate = hook
        c = make_container(tmp_path, chat)
        orch = AgentOrchestrator(c)
        p = orch.create_project("Pausable", "brief", TEAM)
        await orch.start_project(p["id"])
        await asyncio.wait_for(first.wait(), 5)
        await orch.pause_project(p["id"])
        assert orch.get_project(p["id"])["status"] == "paused"
        gate.set()  # in-flight coordinator call completes; runner must block at the next checkpoint
        await asyncio.sleep(0.3)
        n = len(chat.calls)
        await asyncio.sleep(0.3)
        assert len(chat.calls) == n == 1
        assert orch.is_running(p["id"])
        await orch.resume_project(p["id"])
        p2 = await _finish(orch, p["id"])
        assert p2["status"] == "done"
        statuses = [e["status"] for e in orch.events(p["id"]) if e["type"] == "status"]
        assert statuses == ["running", "paused", "running", "done"]

    _run(main())


def test_stop_cancels_cleanly_and_restart_completes(tmp_path: Path):
    async def main():
        chat = FakeChat()
        block = asyncio.Event()
        state = {"block": True}

        async def hook(role):
            if role == "backend" and state["block"]:
                await block.wait()  # never set: stop must cancel this in-flight call

        chat.gate = hook
        c = make_container(tmp_path, chat)
        orch = AgentOrchestrator(c)
        p = orch.create_project("Stoppable", "brief", TEAM)
        await orch.start_project(p["id"])
        await wait_for(lambda: any(x["role"] == "backend" for x in chat.calls))
        res = await orch.stop_project(p["id"], timeout=5)
        assert res["status"] == "stopped"
        assert not orch.is_running(p["id"])
        assert [t["status"] for t in res["tasks"]] == ["pending", "pending"]  # in-flight task rolled back
        with pytest.raises(ProjectStateError):
            await orch.pause_project(p["id"])
        state["block"] = False
        await orch.start_project(p["id"])  # restart continues from the existing plan
        p2 = await _finish(orch, p["id"])
        assert p2["status"] == "done"
        assert sum(1 for x in chat.calls if x["role"] == "coordinator") == 1

    _run(main())


def test_double_start_rejected(tmp_path: Path):
    async def main():
        chat = FakeChat()
        gate = asyncio.Event()

        async def hook(role):
            await gate.wait()

        chat.gate = hook
        orch = AgentOrchestrator(make_container(tmp_path, chat))
        p = orch.create_project("Twice", "brief", TEAM)
        await orch.start_project(p["id"])
        with pytest.raises(ProjectStateError):
            await orch.start_project(p["id"])
        gate.set()
        await _finish(orch, p["id"])

    _run(main())


# ---------------------------------------------------------------- guidance
def test_guidance_reaches_only_target_agent(tmp_path: Path):
    async def main():
        c = make_container(tmp_path)
        orch = AgentOrchestrator(c)
        p = orch.create_project("Guided", "brief", TEAM)
        backend = next(a for a in p["agents"] if a["template_id"] == "backend")
        res = await orch.add_guidance(p["id"], "Use type hints everywhere", backend["id"])
        assert res["delivered_to"] == [backend["id"]]
        with pytest.raises(KeyError):
            await orch.add_guidance(p["id"], "x", "nope")
        await orch.start_project(p["id"])
        await _finish(orch, p["id"])
        by_role = {x.template_id: x for x in orch._contexts[p["id"]].values()}
        assert any("Use type hints everywhere" in m["content"] for m in by_role["backend"].history)
        for other in ("reviewer", "qa", "coordinator"):
            assert not any("type hints" in m["content"] for m in by_role[other].history)
        backend_calls = [x for x in c.chat_service.calls if x["role"] == "backend"]
        assert any("Use type hints everywhere" in m.content for m in backend_calls[0]["messages"])
        ev = [e for e in orch.events(p["id"]) if e["type"] == "agent_message" and e.get("guidance")]
        assert ev and ev[0]["agent"] == "human" and ev[0]["target"] == backend["id"]

    _run(main())


def test_guidance_mid_run_and_broadcast(tmp_path: Path):
    async def main():
        chat = FakeChat()
        gate = asyncio.Event()
        reached = asyncio.Event()

        async def hook(role):
            if role == "backend" and not gate.is_set():
                reached.set()
                await gate.wait()

        chat.gate = hook
        orch = AgentOrchestrator(make_container(tmp_path, chat))
        p = orch.create_project("Mid", "brief", TEAM)
        await orch.start_project(p["id"])
        await asyncio.wait_for(reached.wait(), 5)
        res = await orch.add_guidance(p["id"], "BROADCAST-NOTE")  # all agents
        assert len(res["delivered_to"]) == 4
        gate.set()
        await _finish(orch, p["id"])
        # backend got it before its next LLM round (mid-turn), reviewer/qa at their next turn
        by_role = {x.template_id: x for x in orch._contexts[p["id"]].values()}
        for role in ("backend", "reviewer", "qa"):
            assert any("BROADCAST-NOTE" in m["content"] for m in by_role[role].history), role
        second_backend = [x for x in chat.calls if x["role"] == "backend"][1]
        assert any("BROADCAST-NOTE" in m.content for m in second_backend["messages"])

    _run(main())


# ---------------------------------------------------------------- planning
def test_unparseable_plan_falls_back_to_default(tmp_path: Path):
    async def main():
        chat = FakeChat(plan_text="Sure! I will get the team started right away.")
        orch = AgentOrchestrator(make_container(tmp_path, chat))
        p = orch.create_project("Fallback", "brief", ["coordinator", "architect", "backend", "reviewer", "qa"])
        await orch.start_project(p["id"])
        p = await _finish(orch, p["id"])
        assert [t["assignee"] for t in p["tasks"]] == ["architect", "backend", "reviewer", "qa"]
        arch, be, rev, qa = p["tasks"]
        assert be["depends_on"] == [arch["id"]] and rev["depends_on"] == [be["id"]] and qa["depends_on"] == [rev["id"]]
        msgs = [e["content"] for e in orch.events(p["id"]) if e["type"] == "agent_message" and e["agent"] == "system"]
        assert any("default plan" in m for m in msgs)
        assert p["status"] == "done"

    _run(main())


def test_plan_parsing_helpers():
    from backend.agents.templates import BUILTIN_TEMPLATES

    team = [t for t in BUILTIN_TEMPLATES]
    text = 'Plan below {not json}\n```json\n{"tasks":[{"id":"a","title":"Design","assignee":"System Architect"},' \
           '{"id":"b","title":"Build API","assignee":"backend","depends_on":["a"]},' \
           '{"id":"c","title":"Write UI tests","depends_on":["b","zzz"]}]}\n```'
    tasks = parse_plan(text, "p1", team)
    assert [t.assignee for t in tasks] == ["architect", "backend", "qa"]
    assert tasks[1].depends_on == [tasks[0].id] and tasks[2].depends_on == [tasks[1].id]
    # bare list + cycle gets broken (only deps on earlier tasks survive)
    cyc = '[{"id":1,"title":"A","assignee":"backend","depends_on":[2]},{"id":2,"title":"B","depends_on":[1]}]'
    t2 = parse_plan(cyc, "p", team)
    assert t2[0].depends_on == [] and t2[1].depends_on == [t2[0].id]
    assert parse_plan("no json here", "p", team) is None
    assert extract_json('{"foo": 1} then {"tasks": [{"title": "x"}]}') == {"tasks": [{"title": "x"}]}
    # default plan restricted to the team
    small = [t for t in team if t.id in ("coordinator", "backend", "qa")]
    dp = default_plan("p", "brief", small)
    assert [t.assignee for t in dp] == ["backend", "qa"] and dp[1].depends_on == [dp[0].id]
    only_review = [t for t in team if t.id in ("coordinator", "reviewer")]
    dp2 = default_plan("p", "brief", only_review)
    assert dp2[0].title == "Implement the brief"


def test_verdict_parsing():
    assert review_verdict("ok\nVERDICT: APPROVE") is True
    assert review_verdict("VERDICT: CHANGES_REQUESTED\n- fix") is False
    assert review_verdict("I request changes") is False
    assert review_verdict("hmm") is None
    assert qa_verdict("VERDICT: VERIFIED", []) is True
    assert qa_verdict("VERDICT: FAILED", [{"exit_code": 0}]) is False
    assert qa_verdict("done", [{"exit_code": 0}, {"exit_code": 1}]) is False
    assert qa_verdict("done", [{"exit_code": 0}]) is True


# ---------------------------------------------------------------- gates
def test_reviewer_requests_changes_then_approves(tmp_path: Path):
    async def main():
        chat = FakeChat()
        chat.review_responses = ["Missing input validation.\nVERDICT: CHANGES_REQUESTED\n- validate types"]
        orch = AgentOrchestrator(make_container(tmp_path, chat))
        p = orch.create_project("Review", "brief", TEAM)
        await orch.start_project(p["id"])
        p = await _finish(orch, p["id"])
        assert p["status"] == "done"
        backend_prompts = [x["messages"][-1].content for x in chat.calls if x["role"] == "backend"]
        assert any("validate types" in m for m in backend_prompts)
        statuses = [e["task"]["status"] for e in orch.events(p["id"])
                    if e["type"] == "task_update" and e["task"]["assignee"] == "backend"]
        assert statuses[:5] == ["pending", "in_progress", "review", "in_progress", "review"]

    _run(main())


def test_qa_failure_marks_failed_with_evidence_and_blocks_dependents(tmp_path: Path):
    async def main():
        chat = FakeChat()
        chat.qa_command = "python -c \"import sys; print('boom: 1 failed'); sys.exit(1)\""
        chat.qa_final = "Tests fail.\nVERDICT: FAILED"
        orch = AgentOrchestrator(make_container(tmp_path, chat), max_qa_rounds=1)
        p = orch.create_project("QA", "brief", TEAM)
        await orch.start_project(p["id"])
        p = await _finish(orch, p["id"])
        assert p["status"] == "failed"
        t1, t2 = p["tasks"]
        assert t1["status"] == "failed" and "boom: 1 failed" in t1["result"] and "exit 1" in t1["result"]
        assert t2["status"] == "failed" and t2["result"].startswith("Blocked")
        terms = [e for e in orch.events(p["id"]) if e["type"] == "terminal"]
        assert terms and terms[0]["exit_code"] == 1

    _run(main())


def test_engine_error_marks_project_failed(tmp_path: Path):
    async def main():
        chat = FakeChat()
        chat.raise_on = "backend"
        orch = AgentOrchestrator(make_container(tmp_path, chat))
        p = orch.create_project("Boom", "brief", TEAM)
        await orch.start_project(p["id"])
        p = await _finish(orch, p["id"])
        assert p["status"] == "failed" and "engine exploded" in p["error"]
        assert any(e["type"] == "agent_message" and "Run failed" in e["content"] for e in orch.events(p["id"]))
        assert all(t["status"] == "pending" for t in p["tasks"])  # rolled back, restartable

    _run(main())


def test_startup_marks_orphaned_running_projects_paused(tmp_path: Path):
    async def main():
        c = make_container(tmp_path)
        orch = AgentOrchestrator(c)
        p = orch.create_project("Orphan", "brief", TEAM)
        orch.repo.set_project_status(p["id"], "running")
        orch2 = AgentOrchestrator(c)
        await orch2.start()
        assert orch2.get_project(p["id"])["status"] == "paused"
        await orch2.resume_project(p["id"])
        assert (await _finish(orch2, p["id"]))["status"] == "done"

    _run(main())


# ---------------------------------------------------------------- automation entry
def test_run_single(tmp_path: Path):
    async def main():
        c = make_container(tmp_path)
        orch = AgentOrchestrator(c)
        ws = tmp_path / "auto"
        out = await orch.run_single("backend", "Write the calculator", str(ws))
        assert out == "Implemented calc.py with tests."
        assert (ws / "calc.py").exists()
        with pytest.raises(ValueError):
            await orch.run_single("nope", "x")
        out2 = await orch.run_single("reviewer", "Review nothing")
        assert "APPROVE" in out2

    _run(main())


# ---------------------------------------------------------------- templates
def test_templates_crud(tmp_path: Path):
    orch = AgentOrchestrator(make_container(tmp_path))
    ids = [t["id"] for t in orch.list_templates()]
    assert ids == ["coordinator", "architect", "backend", "frontend", "reviewer", "qa"]
    for t in orch.list_templates():
        assert t["builtin"] and "<tool_call>" in t["persona_prompt"] or t["id"] == "coordinator"
    with pytest.raises(PermissionError):
        orch.delete_template("backend")
    edited = orch.update_template("backend", {"max_steps": 5})
    assert edited["max_steps"] == 5 and edited["builtin"]
    custom = orch.create_template({"name": "DevOps", "role": "DevOps Engineer", "persona_prompt": "You are DevOps.",
                                   "allowed_tools": ["terminal"], "max_steps": 7})
    assert not custom["builtin"] and orch.get_template(custom["id"])["allowed_tools"] == ["terminal"]
    copy = orch.create_template({"copy_from": "reviewer", "name": "Strict Reviewer"})
    assert copy["persona_prompt"] == orch.get_template("reviewer")["persona_prompt"] and not copy["builtin"]
    assert orch.delete_template(custom["id"]) is True
    assert orch.get_template(custom["id"]) is None
    with pytest.raises(ValueError):
        orch.create_project("x", "y", ["unknown-template"])
    # builtins survive a re-seed and keep user edits
    repo2 = AgentRepository(orch.repo.db)
    assert repo2.get_template("backend").max_steps == 5


def test_custom_team_without_coordinator_still_plans(tmp_path: Path):
    async def main():
        orch = AgentOrchestrator(make_container(tmp_path))
        p = orch.create_project("NoCoord", "brief", ["backend"])
        assert {a["template_id"] for a in p["agents"]} == {"coordinator", "backend"}
        await orch.start_project(p["id"])
        p = await _finish(orch, p["id"])
        # plan's QA task is reassigned to the only engineer; no reviewer/qa gate -> verified directly
        assert p["status"] == "done" and all(t["assignee"] == "backend" for t in p["tasks"])

    _run(main())


def test_fallback_db_when_container_has_none(tmp_path: Path):
    c = make_container(tmp_path)
    c.db = None
    orch = AgentOrchestrator(c)
    assert len(orch.list_templates()) == 6


def test_delete_project_removes_rows_and_optionally_files(tmp_path: Path):
    async def main():
        orch = AgentOrchestrator(make_container(tmp_path))
        p = orch.create_project("Del", "brief", TEAM)
        ws = Path(p["workspace"])
        await orch.delete_project(p["id"], delete_files=True)
        assert orch.get_project(p["id"]) is None and not ws.exists()
        with pytest.raises(KeyError):
            await orch.start_project(p["id"])

    _run(main())
