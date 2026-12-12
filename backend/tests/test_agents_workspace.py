"""Workspace confinement, fallback toolset, event bus and multiplexer unit tests."""

from __future__ import annotations

import asyncio
import contextlib
import os
from pathlib import Path

import pytest

from backend.agents.events import AgentEventBus
from backend.agents.models import AgentContext
from backend.agents.multiplexer import Multiplexer, ToolGateway
from backend.agents.repository import AgentRepository
from backend.agents.workspace import FallbackToolset, PathEscapeError, Workspace, resolve_in_workspace
from backend.core.interfaces import ToolResult, ToolSpec
from backend.tests.test_agents_support import FakeChat, FakeDB, make_container


def _run(coro):
    return asyncio.run(coro)


def test_path_escape_rejected(tmp_path: Path):
    ws = Workspace.create(tmp_path, "Escape Test", "abcdef123")
    assert resolve_in_workspace(ws.root, "a/b.txt") == ws.root / "a" / "b.txt"
    for bad in ("../evil.txt", "/etc/passwd", "a/../../evil", "..", "x\x00y"):
        with pytest.raises(PathEscapeError):
            ws.resolve(bad)
    outside = tmp_path / "outside.txt"
    outside.write_text("secret")
    os.symlink(outside, ws.root / "link.txt")
    with pytest.raises(PathEscapeError):
        ws.read_file("link.txt")
    tools = FallbackToolset()
    res = _run(tools.execute("write_file", {"path": "../evil.txt", "content": "x"}, str(ws.root)))
    assert not res.ok and "escapes" in res.error and not (tmp_path / "evil.txt").exists()
    res = _run(tools.execute("read_file", {"path": "/etc/passwd"}, str(ws.root)))
    assert not res.ok


def test_fallback_tools_happy_path_and_command_policy(tmp_path: Path):
    ws = Workspace.create(tmp_path, "Tools", "123456789")
    tools = FallbackToolset()
    root = str(ws.root)
    assert _run(tools.execute("write_file", {"path": "pkg/mod.py", "content": "print('hi')\n"}, root)).ok
    r = _run(tools.execute("read_file", {"path": "pkg/mod.py"}, root))
    assert r.ok and r.output["content"] == "print('hi')\n"
    r = _run(tools.execute("list_dir", {"path": "pkg"}, root))
    assert [e["path"] for e in r.output] == ["pkg/mod.py"]
    r = _run(tools.execute("run_command", {"command": "python pkg/mod.py"}, root))
    assert r.ok and r.output["exit_code"] == 0 and "hi" in r.output["output"]
    r = _run(tools.execute("run_command", {"command": "python -c \"import sys; print(1); sys.exit(3)\""}, root))
    assert not r.ok and r.output["exit_code"] == 3
    for cmd, frag in (("rm -rf /", "not allowed"), ("curl http://x", "not allowed"),
                      ("cat /etc/passwd", "escapes"), ("ls ../..", "escapes"), ("ls && rm x", "operators")):
        r = _run(tools.execute("run_command", {"command": cmd}, root))
        assert not r.ok and frag in r.error, (cmd, r.error)
    names = {s.name for s in tools.list_tools(["filesystem"])}
    assert names == {"write_file", "read_file", "list_dir"}
    assert tools.list_tools([]) == []


def test_workspace_tree_and_diff_include_untracked(tmp_path: Path):
    ws = Workspace.create(tmp_path, "Diff", "999999999", brief="hello")
    (ws.root / "node_modules").mkdir()
    (ws.root / "node_modules" / "junk.js").write_text("x")
    (ws.root / "new.py").write_text("x = 1\n")
    (ws.root / "README.md").write_text("# changed\n")
    paths = [e["path"] for e in ws.tree()]
    assert "new.py" in paths and not any(p.startswith("node_modules") for p in paths)
    diff = ws.diff()
    assert "+x = 1" in diff and "-# Diff" in diff and "junk.js" not in diff
    assert ws.commit("checkpoint")
    assert ws.diff("head") == ""
    assert "+x = 1" in ws.diff("initial")


def test_event_bus_history_and_subscribe(tmp_path: Path):
    async def main():
        bus = AgentEventBus(AgentRepository(FakeDB()))
        bus.publish_nowait("p1", "status", status="running")
        got = []

        async def consume():
            async with contextlib.aclosing(bus.subscribe("p1", since=0, heartbeat=0.05)) as agen:
                async for ev in agen:
                    got.append(ev)
                    if len([g for g in got if g]) >= 2:
                        break

        task = asyncio.create_task(consume())
        await asyncio.sleep(0.12)  # at least one heartbeat (None)
        await bus.publish("p1", "agent_message", agent="x", content="hi")
        await asyncio.wait_for(task, 2)
        real = [g for g in got if g]
        assert [e["type"] for e in real] == ["status", "agent_message"]
        assert None in got
        assert bus.subscriber_count("p1") == 0
        assert [e["type"] for e in bus.history("p1", since=real[0]["seq"])] == ["agent_message"]
        assert bus.history("other") == []

    _run(main())


class _FakePlugins:
    """PluginRegistry stand-in: one 'ask' tool that emits approval_required then succeeds."""

    def __init__(self):
        self.calls = []

    def list_tools(self, allowed=None):
        return [ToolSpec("shell", "run", {"type": "object"}, "terminal", True)]

    async def execute(self, name, arguments, context, on_event=None, approval_timeout=300.0):
        self.calls.append((name, arguments, context))
        if on_event:
            await on_event({"type": "approval_required", "approval_id": "ap1", "name": name, "arguments": arguments})
        return ToolResult(True, {"stdout": "done\n", "stderr": "", "returncode": 0})


def test_multiplexer_uses_plugins_and_forwards_approvals(tmp_path: Path):
    async def main():
        from backend.tests.test_agents_support import ToolCall, _result

        class Chat:
            def __init__(self):
                self.n = 0

            async def complete(self, messages, params, priority, tools=None, cancel=None):
                self.n += 1
                if self.n == 1:
                    return _result("", [ToolCall("c1", "shell", {"command": "make test"})])
                return _result("finished")

        c = make_container(tmp_path, Chat())
        plugins = _FakePlugins()
        mux = Multiplexer(c, ToolGateway(plugins))
        ctx = AgentContext(agent_id="a1", template_id="qa", name="QA", role="qa", system_prompt="sys",
                           workspace=str(tmp_path), allowed_tools=["terminal"], max_steps=5)
        events = []

        async def emit(type_, **data):
            events.append({"type": type_, **data})

        res = await mux.run_turn(ctx, "go", emit)
        assert res.content == "finished" and res.steps == 2 and ctx.steps_used == 2 and res.tokens == 120
        assert plugins.calls[0][2].caller == "agent" and plugins.calls[0][2].workspace == str(tmp_path)
        types = [e["type"] for e in events]
        assert types == ["tool_call", "approval_required", "tool_result", "terminal", "agent_message"]
        term = events[3]
        assert term["command"] == "make test" and term["output"] == "done\n" and term["exit_code"] == 0
        assert events[1]["approval_id"] == "ap1" and events[1]["agent"] == "QA"
        assert [m["role"] for m in ctx.history] == ["user", "assistant", "tool", "assistant"]

    _run(main())


def test_multiplexer_step_budget_bounds_tool_loop(tmp_path: Path):
    async def main():
        from backend.tests.test_agents_support import ToolCall, _result

        class Loop:
            async def complete(self, messages, params, priority, tools=None, cancel=None):
                return _result("again", [ToolCall("c", "list_dir", {"path": "."})])

        c = make_container(tmp_path, Loop())
        mux = Multiplexer(c, ToolGateway(None))
        ctx = AgentContext(agent_id="a", template_id="backend", name="B", role="b", system_prompt="s",
                           workspace=str(tmp_path), allowed_tools=["filesystem"], max_steps=3)
        res = await mux.run_turn(ctx, "loop forever")
        assert res.steps == 3 and res.budget_exhausted and ctx.steps_remaining == 0
        res2 = await mux.run_turn(ctx, "more")
        assert res2.steps == 0 and res2.budget_exhausted

    _run(main())


def test_history_trimming_keeps_recent_messages():
    ctx = AgentContext(agent_id="a", template_id="t", name="n", role="r", system_prompt="SYS", workspace="/tmp")
    ctx.history = [{"role": "tool", "content": "x" * 30_000}] + [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "y" * 20_000} for i in range(6)]
    msgs = Multiplexer(make_container.__globals__["Container"](settings=None), ToolGateway(None)).build_messages(ctx)
    assert msgs[0].content == "SYS" and "truncated" in msgs[1].content
    assert sum(len(m.content) for m in msgs) < 90_000 and msgs[-1].content == "y" * 20_000
