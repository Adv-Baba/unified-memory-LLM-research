"""Shared fakes for the sub-agent tests (no real model, no core dependencies)."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from backend.config import AppSettings
from backend.container import Container
from backend.core.interfaces import GenerationMetrics


class FakeDB:
    """sqlite-backed stand-in implementing the storage.database.Database contract."""

    def __init__(self, path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = lambda c, r: {d[0]: r[i] for i, d in enumerate(c.description)}
        self.lock = threading.RLock()

    def ensure_schema(self, ddl: str) -> None:
        with self.lock:
            self.conn.executescript(ddl)
            self.conn.commit()

    def execute(self, sql: str, params: tuple = ()) -> int:
        with self.lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur.lastrowid or 0

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.lock:
            return list(self.conn.execute(sql, params).fetchall())

    def query_one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class CompletionResult:
    text: str
    content: str
    reasoning: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    metrics: GenerationMetrics = field(default_factory=lambda: GenerationMetrics(tokens_generated=10, prompt_tokens=50))


def role_of(system_prompt: str) -> str:
    for marker, role in (("You are the Coordinator", "coordinator"), ("You are the System Architect", "architect"),
                         ("You are the Backend Engineer", "backend"), ("You are the Frontend UI Engineer", "frontend"),
                         ("You are the Code Reviewer", "reviewer"), ("You are the QA", "qa")):
        if system_prompt.startswith(marker):
            return role
    return "custom"


PLAN = {"tasks": [
    {"id": "t1", "title": "Implement calculator", "description": "calc.py with add() and tests",
     "assignee": "backend", "depends_on": [], "acceptance": "python test_calc.py passes"},
    {"id": "t2", "title": "Verify the build", "description": "Run the tests",
     "assignee": "qa", "depends_on": ["t1"], "acceptance": "all tests pass"},
]}

CALC = "def add(a, b):\n    return a + b\n"
TEST = "from calc import add\nassert add(2, 3) == 5\nprint('ok: 1 passed')\n"


def _tc(name: str, **args: Any) -> ToolCall:
    return ToolCall(id=f"call_{name}", name=name, arguments=args)


def _result(content: str = "", calls: list[ToolCall] | None = None) -> CompletionResult:
    text = content + "".join(f"\n<tool_call>\n{json.dumps({'name': c.name, 'arguments': c.arguments})}\n</tool_call>"
                             for c in calls or [])
    return CompletionResult(text=text, content=content, tool_calls=list(calls or []))


class FakeChat:
    """Role-aware scripted chat service.

    Overridable behaviours: plan_text, review_responses (list consumed in order), qa_command, gate (async hook).
    """

    def __init__(self, plan_text: str | None = None) -> None:
        self.plan_text = plan_text if plan_text is not None else "Here is the plan:\n```json\n" + json.dumps(PLAN) + "\n```"
        self.calls: list[dict[str, Any]] = []
        self.review_responses: list[str] = []
        self.qa_command = "python test_calc.py"
        self.qa_final = "All tests pass.\nVERDICT: VERIFIED"
        self.gate: Callable[[str], Awaitable[None]] | None = None
        self.raise_on: str | None = None

    async def complete(self, messages, params, priority, tools=None, cancel=None):
        role = role_of(messages[0].content)
        self.calls.append({"role": role, "messages": list(messages), "tools": tools, "priority": priority})
        if self.gate is not None:
            await self.gate(role)
        if self.raise_on == role:
            raise RuntimeError("engine exploded")
        last = messages[-1]
        after_tool = last.role == "tool"
        if role == "coordinator":
            return _result(self.plan_text)
        if role in ("backend", "architect", "frontend", "custom"):
            if after_tool:
                return _result("Implemented calc.py with tests.")
            if "found problems" in last.content:
                return _result("", [_tc("write_file", path="calc.py", content=CALC)])
            return _result("Writing files.", [_tc("write_file", path="calc.py", content=CALC),
                                              _tc("write_file", path="test_calc.py", content=TEST)])
        if role == "reviewer":
            if self.review_responses:
                return _result(self.review_responses.pop(0))
            return _result("Looks correct and safe.\nVERDICT: APPROVE")
        if role == "qa":
            if after_tool:
                return _result(self.qa_final)
            return _result("", [_tc("run_command", command=self.qa_command)])
        return _result("ok")


class FakeProvider:
    def __init__(self) -> None:
        self.transient_resets = 0
        self.reloads = 0

    def reset_transient(self) -> None:
        self.transient_resets += 1


class FakeEngineManager:
    def __init__(self) -> None:
        self.provider = FakeProvider()

    def current(self) -> FakeProvider:
        return self.provider


def make_container(tmp_path: Path, chat: Any | None = None) -> Container:
    settings = AppSettings(data_dir=tmp_path / "data", workspace_root=tmp_path / "workspaces",
                           models_root=tmp_path / "models")
    c = Container(settings=settings)
    c.db = FakeDB()
    c.chat_service = chat if chat is not None else FakeChat()
    c.engine_manager = FakeEngineManager()
    return c


async def wait_for(predicate: Callable[[], bool], timeout: float = 15.0, interval: float = 0.02) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    raise AssertionError("timed out waiting for condition")
