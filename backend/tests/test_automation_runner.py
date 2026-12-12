"""WorkflowRunner via AutomationScheduler: llm -> tool -> condition -> output, branching, failures, cancel."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from ..automation.models import WorkflowValidationError
from .plugins_automation_fakes import FakeChatService, make_container


def run(coro):
    return asyncio.run(coro)


async def _boot(c):
    await c.plugins.start()
    await c.automation.start()


async def _shutdown(c):
    await c.automation.stop()
    await c.plugins.stop()


def test_llm_tool_condition_output_file(tmp_path):
    chat = FakeChatService(script=["Status report: ALL GREEN"])
    c = make_container(tmp_path, chat=chat)

    async def go():
        await _boot(c)
        c.plugins.set_policy("filesystem", "auto", tool="write_file")
        wf = c.automation.create_workflow({
            "name": "Report", "trigger": {"kind": "manual", "config": {}},
            "steps": [
                {"id": "gen", "name": "Generate", "kind": "llm",
                 "config": {"prompt": "Summarise for {{trigger.payload.team}}", "system": "Be terse", "max_tokens": 64}},
                {"id": "save", "kind": "tool",
                 "config": {"tool": "write_file", "arguments": {"path": "notes/report.txt", "content": "{{steps.gen.output}}"}}},
                {"id": "check", "kind": "condition",
                 "config": {"expression": "{{steps.gen.output}} contains GREEN and {{steps.save.output.bytes}} > 0"}},
                {"id": "out", "kind": "output",
                 "config": {"action": "file", "path": "final.md", "content": "# {{workflow.name}}\n{{steps.gen.output}}"}},
                {"id": "ping", "kind": "output", "config": {"action": "notify", "content": "done"}},
            ]})
        run_id = await c.automation.run_now(wf["id"], payload={"team": "infra"})
        r = await c.automation.wait_run(run_id, 10)
        assert r["status"] == "success", r
        assert [s["status"] for s in r["steps"]] == ["success"] * 5
        gen = r["steps"][0]
        assert gen["output"] == "Status report: ALL GREEN" and gen["tokens"] > 0 and gen["duration_ms"] >= 0
        assert gen["input"]["prompt"] == "Summarise for infra"
        # LLM went through ChatService at AUTOMATION priority (3) with the system prompt
        call = chat.calls[0]
        assert int(call["priority"]) == 3
        assert [m.role for m in call["messages"]] == ["system", "user"] and call["params"].max_tokens == 64
        ws = Path(c.settings.workspace_root) / "automations" / wf["id"]
        assert (ws / "notes/report.txt").read_text() == "Status report: ALL GREEN"
        assert (ws / "final.md").read_text() == "# Report\nStatus report: ALL GREEN"
        assert r["steps"][2]["output"] is True
        assert r["steps"][4]["output"]["skipped"] is True  # notifications skipped in tests
        assert c.automation.get_workflow(wf["id"]).last_run_status == "success"
        await _shutdown(c)

    run(go())


def test_condition_stop_and_skip_next(tmp_path):
    c = make_container(tmp_path, chat=FakeChatService(script=["nope", "nope"]))

    async def go():
        await _boot(c)
        base = [{"id": "gen", "kind": "llm", "config": {"prompt": "x"}}]
        wf1 = c.automation.create_workflow({"name": "stop", "steps": base + [
            {"id": "c", "kind": "condition", "config": {"expression": "{{steps.gen.output}} == yes"}},
            {"id": "o1", "kind": "output", "config": {"action": "file", "path": "o1.txt", "content": "x"}},
            {"id": "o2", "kind": "output", "config": {"action": "file", "path": "o2.txt", "content": "x"}}]})
        r = await c.automation.wait_run(await c.automation.run_now(wf1["id"]))
        assert r["status"] == "success"
        assert [s["status"] for s in r["steps"]] == ["success", "success", "skipped", "skipped"]

        wf2 = c.automation.create_workflow({"name": "skip", "steps": base + [
            {"id": "c", "kind": "condition", "config": {"expression": "{{steps.gen.output}} == yes", "on_false": "skip_next"}},
            {"id": "o1", "kind": "output", "config": {"action": "file", "path": "o1.txt", "content": "x"}},
            {"id": "o2", "kind": "output", "config": {"action": "file", "path": "o2.txt", "content": "x"}}]})
        r = await c.automation.wait_run(await c.automation.run_now(wf2["id"]))
        assert [s["status"] for s in r["steps"]] == ["success", "success", "skipped", "success"]
        ws = Path(c.settings.workspace_root) / "automations" / wf2["id"]
        assert not (ws / "o1.txt").exists() and (ws / "o2.txt").exists()
        await _shutdown(c)

    run(go())


def test_failures_json_schema_agent_and_escape(tmp_path):
    c = make_container(tmp_path, chat=FakeChatService(script=['```json\n{"score": 9, "tags": ["a"]}\n```', "not json"]))

    async def go():
        await _boot(c)
        wf = c.automation.create_workflow({"name": "json", "steps": [
            {"id": "j", "kind": "llm", "config": {"prompt": "rate", "json_schema": {"type": "object"}}},
            {"id": "a", "kind": "agent", "config": {"template_id": "qa", "prompt": "verify score {{steps.j.output.score}}"}},
            {"id": "c", "kind": "condition", "config": {"expression": "{{steps.j.output.score}} >= 9"}}]})
        r = await c.automation.wait_run(await c.automation.run_now(wf["id"]))
        assert r["status"] == "success", r
        assert r["steps"][0]["output"] == {"score": 9, "tags": ["a"]}
        assert "Respond ONLY with a single JSON" in c.chat_service.calls[0]["messages"][0].content
        assert c.agents.calls[0][:2] == ("qa", "verify score 9")
        assert r["steps"][1]["output"].startswith("agent qa done")

        # second LLM response is not JSON -> step fails, rest skipped
        r = await c.automation.wait_run(await c.automation.run_now(wf["id"]))
        assert r["status"] == "failed" and "not valid JSON" in r["error"]
        assert [s["status"] for s in r["steps"]] == ["failed", "skipped", "skipped"]

        # output escaping workspace_root and an unapproved tool both fail cleanly
        wf2 = c.automation.create_workflow({"name": "escape", "steps": [
            {"id": "o", "kind": "output", "config": {"action": "file", "path": "../../../evil.txt", "content": "x"}}]})
        r = await c.automation.wait_run(await c.automation.run_now(wf2["id"]))
        assert r["status"] == "failed" and "escapes workspace_root" in r["error"]
        wf3 = c.automation.create_workflow({"name": "ask", "steps": [
            {"id": "t", "kind": "tool", "config": {"tool": "run_command", "arguments": {"command": "echo hi"},
                                                   "approval_timeout": 0.2}}]})
        r = await c.automation.wait_run(await c.automation.run_now(wf3["id"]))
        assert r["status"] == "failed" and "approval timed out" in r["error"]

        with pytest.raises(WorkflowValidationError):
            c.automation.create_workflow({"name": "bad", "steps": [{"id": "x", "kind": "teleport"}]})
        with pytest.raises(WorkflowValidationError):
            c.automation.create_workflow({"name": "bad", "trigger": {"kind": "cron", "config": {"expression": "nope"}}})
        with pytest.raises(WorkflowValidationError):
            c.automation.create_workflow({"name": "bad", "steps": [{"id": "a", "kind": "llm", "config": {"prompt": "x"}},
                                                                    {"id": "a", "kind": "llm", "config": {"prompt": "y"}}]})
        await _shutdown(c)

    run(go())


def test_tool_step_waits_for_approval(tmp_path):
    c = make_container(tmp_path)

    async def go():
        await _boot(c)
        wf = c.automation.create_workflow({"name": "approve", "steps": [
            {"id": "t", "kind": "tool", "config": {"tool": "run_command", "arguments": {"command": "echo approved-run"}}}]})
        run_id = await c.automation.run_now(wf["id"])
        for _ in range(100):
            pending = c.approvals.list_pending()
            if pending:
                break
            await asyncio.sleep(0.02)
        assert pending[0]["caller"] == "automation" and pending[0]["tool"] == "run_command"
        c.approvals.resolve(pending[0]["id"], True)
        r = await c.automation.wait_run(run_id)
        assert r["status"] == "success" and "approved-run" in r["steps"][0]["output"]["stdout"]
        await _shutdown(c)

    run(go())


def test_cancel_and_retry(tmp_path):
    c = make_container(tmp_path)

    async def go():
        await _boot(c)
        c.plugins.set_policy("terminal", "auto")
        wf = c.automation.create_workflow({"name": "slow", "steps": [
            {"id": "t", "kind": "tool", "config": {"tool": "run_command", "arguments": {"command": "sleep 5"}}},
            {"id": "o", "kind": "output", "config": {"action": "file", "path": "never.txt", "content": "x"}}]})
        run_id = await c.automation.run_now(wf["id"], payload={"n": 1})
        await asyncio.sleep(0.3)
        assert await c.automation.cancel_run(run_id)
        r = c.automation.get_run(run_id)
        assert r["status"] == "cancelled"
        assert [s["status"] for s in r["steps"]] == ["cancelled", "cancelled"]
        assert await c.automation.cancel_run(run_id) is False
        new_id = await c.automation.retry(run_id)
        assert new_id != run_id
        r2 = c.automation.get_run(new_id)
        assert r2["payload"] == {"n": 1} and r2["trigger"].startswith("retry:")
        await c.automation.cancel_run(new_id)
        await _shutdown(c)

    run(go())


def test_session_output(tmp_path):
    c = make_container(tmp_path)
    try:
        from ..storage.repositories import Repositories
    except Exception:  # pragma: no cover - CORE storage not present
        pytest.skip("storage.repositories not available")
    c.repos = Repositories(c.db)
    session = c.repos.sessions.create(title="digest")

    async def go():
        await _boot(c)
        wf = c.automation.create_workflow({"name": "to-chat", "steps": [
            {"id": "o", "kind": "output", "config": {"action": "session", "session_id": session["id"],
                                                     "content": "Digest for {{trigger.payload.day}}"}}]})
        r = await c.automation.wait_run(await c.automation.run_now(wf["id"], payload={"day": "Mon"}))
        assert r["status"] == "success", r
        msgs = c.repos.messages.list(session["id"])
        assert msgs[-1]["role"] == "assistant" and msgs[-1]["content"] == "Digest for Mon"
        wf2 = c.automation.create_workflow({"name": "bad-session", "steps": [
            {"id": "o", "kind": "output", "config": {"action": "session", "session_id": "nope", "content": "x"}}]})
        r = await c.automation.wait_run(await c.automation.run_now(wf2["id"]))
        assert r["status"] == "failed" and "not found" in r["error"]
        await _shutdown(c)

    run(go())

