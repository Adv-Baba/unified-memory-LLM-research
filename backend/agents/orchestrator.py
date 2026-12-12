"""AgentOrchestrator: Coordinator loop, Task DAG scheduling, review/QA gates, guidance and lifecycle.

Depends only on abstractions in the Container (DIP): `db`, `chat_service`, `plugins`, `engine_manager`, `settings`.
All LLM work flows through the Multiplexer (shared slab, Priority.AGENT). Projects run as background asyncio tasks;
pause/stop are cooperative between LLM calls, stop additionally cancels the in-flight call cleanly.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .events import AgentEventBus
from .models import (TERMINAL_TASK_STATUSES, AgentContext, AgentInstance, AgentTemplate, Project, TaskNode,
                     TurnResult, new_id)
from .multiplexer import Multiplexer, ToolGateway, normalize_path
from .repository import AgentRepository
from .templates import builtin
from .workspace import PathEscapeError, Workspace

log = logging.getLogger(__name__)

MAX_PLAN_TASKS = 12


class ProjectStopped(Exception):
    """Raised at a checkpoint when the project was stopped."""


class ProjectStateError(Exception):
    """Invalid lifecycle transition (HTTP 409)."""


# ====================================================================== pure helpers
def role_kind(t: AgentTemplate) -> str:
    """coordinator | reviewer | qa | engineer (by id for built-ins, by role/name keywords for custom templates)."""
    if t.id in ("coordinator", "reviewer", "qa"):
        return t.id
    text = f"{t.role} {t.name}".lower()
    if "coordinator" in text or "tech lead" in text:
        return "coordinator"
    if "review" in text or "security" in text or "audit" in text:
        return "reviewer"
    if re.search(r"\bqa\b", text) or "verif" in text or "tester" in text or "quality" in text:
        return "qa"
    return "engineer"


def _looks_like_plan(obj: Any) -> bool:
    items = _plan_items(obj)
    return bool(items) and any(isinstance(i, dict) and _title_of(i) for i in items)


def _plan_items(obj: Any) -> list | None:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("tasks", "plan", "task_dag", "dag", "milestones", "steps"):
            if isinstance(obj.get(key), list):
                return obj[key]
    return None


def _title_of(item: dict) -> str:
    return str(item.get("title") or item.get("name") or item.get("task") or "").strip()


def extract_json(text: str) -> Any | None:
    """Return the first JSON value in `text` that looks like a task plan (fenced blocks first)."""
    if not text:
        return None
    candidates = re.findall(r"```(?:json|JSON)?\s*(.*?)```", text, re.S) + [text]
    decoder = json.JSONDecoder()
    for cand in candidates:
        for i, ch in enumerate(cand):
            if ch not in "{[":
                continue
            try:
                obj, _ = decoder.raw_decode(cand[i:])
            except ValueError:
                continue
            if _looks_like_plan(obj):
                return obj
    return None


def resolve_assignee(value: Any, title: str, team: list[AgentTemplate]) -> str:
    ids = [t.id for t in team]
    v = str(value or "").strip().lower()
    if v:
        for t in team:
            if v in (t.id.lower(), t.name.lower(), t.role.lower()):
                return t.id
        for t in team:
            if v in t.name.lower() or v in t.role.lower() or t.id.lower() in v:
                return t.id
    wanted = {"review": "reviewer", "audit": "reviewer", "security": "reviewer", "test": "qa", " qa": "qa",
              "verif": "qa", "architect": "architect", "design": "architect", "frontend": "frontend",
              " ui": "frontend", "backend": "backend", "api": "backend"}
    hay = f" {v} {title.lower()}"
    for kw, tid in wanted.items():
        if kw in hay:
            match = _find_kind(team, tid)
            if match:
                return match
    for tid in ("backend", "frontend", "architect"):
        if tid in ids:
            return tid
    engineers = [t.id for t in team if role_kind(t) == "engineer"]
    if engineers:
        return engineers[0]
    others = [t.id for t in team if role_kind(t) != "coordinator"]
    return others[0] if others else (ids[0] if ids else "coordinator")


def _find_kind(team: list[AgentTemplate], wanted: str) -> str | None:
    for t in team:
        if t.id == wanted:
            return t.id
    for t in team:
        kind = role_kind(t)
        if wanted in ("reviewer", "qa", "coordinator") and kind == wanted:
            return t.id
        if wanted not in ("reviewer", "qa", "coordinator") and kind == "engineer" and wanted in t.role.lower():
            return t.id
    return None


def _break_cycles(tasks: list[TaskNode]) -> None:
    by_id = {t.id: t for t in tasks}
    indeg = {t.id: 0 for t in tasks}
    for t in tasks:
        t.depends_on = [d for d in dict.fromkeys(t.depends_on) if d in by_id and d != t.id]
        for _ in t.depends_on:
            indeg[t.id] += 1
    ready = [tid for tid, d in indeg.items() if d == 0]
    seen = 0
    children: dict[str, list[str]] = {t.id: [] for t in tasks}
    for t in tasks:
        for d in t.depends_on:
            children[d].append(t.id)
    while ready:
        tid = ready.pop()
        seen += 1
        for c in children[tid]:
            indeg[c] -= 1
            if indeg[c] == 0:
                ready.append(c)
    if seen != len(tasks):  # cycle: only keep dependencies on earlier tasks
        order = {t.id: t.ord for t in tasks}
        for t in tasks:
            t.depends_on = [d for d in t.depends_on if order[d] < t.ord]


def build_tasks(project_id: str, items: list, team: list[AgentTemplate]) -> list[TaskNode]:
    tasks: list[TaskNode] = []
    key_map: dict[str, str] = {}
    raw_deps: list[list] = []
    for item in items[:MAX_PLAN_TASKS]:
        if not isinstance(item, dict) or not _title_of(item):
            continue
        title = _title_of(item)
        t = TaskNode(
            id=new_id(), project_id=project_id, title=title[:200],
            description=str(item.get("description") or item.get("details") or ""),
            assignee=resolve_assignee(item.get("assignee") or item.get("owner") or item.get("agent"), title, team),
            acceptance=_as_text(item.get("acceptance") or item.get("acceptance_criteria") or ""),
            ord=len(tasks), files=_as_files(item.get("files") or item.get("owns") or item.get("owned_files") or []),
        )
        for k in (item.get("id"), title, str(len(tasks) + 1)):
            if k is not None:
                key_map.setdefault(str(k).strip().lower(), t.id)
        deps = item.get("depends_on") or item.get("dependencies") or item.get("deps") or []
        raw_deps.append(deps if isinstance(deps, list) else [deps])
        tasks.append(t)
    for t, deps in zip(tasks, raw_deps):
        t.depends_on = [key_map[str(d).strip().lower()] for d in deps if str(d).strip().lower() in key_map]
    _break_cycles(tasks)
    return tasks


def _as_files(value: Any) -> list[str]:
    items = value if isinstance(value, list) else ([value] if isinstance(value, str) else [])
    out: list[str] = []
    for item in items:
        for part in str(item).split(","):
            norm = normalize_path(part)
            if norm and norm not in out:
                out.append(norm)
    return out[:40]


def _as_text(value: Any) -> str:
    if isinstance(value, list):
        return "; ".join(str(v) for v in value)
    return str(value)


def parse_plan(text: str, project_id: str, team: list[AgentTemplate]) -> list[TaskNode] | None:
    obj = extract_json(text)
    if obj is None:
        return None
    tasks = build_tasks(project_id, _plan_items(obj) or [], team)
    return tasks or None


def default_plan(project_id: str, brief: str, team: list[AgentTemplate]) -> list[TaskNode]:
    """Architect -> Backend/Frontend -> Reviewer -> QA, restricted to the roles present in the team."""
    slots = [
        ("arch", "architect", "Design the architecture",
         "Write ARCHITECTURE.md (folder layout, modules, interfaces, data model) and skeleton files for the brief.",
         "ARCHITECTURE.md exists and describes every module", []),
        ("be", "backend", "Implement the core/backend",
         "Implement the core logic/services described by the brief with unit tests.",
         "Unit tests exist and `python -m pytest -q` passes", ["arch"]),
        ("fe", "frontend", "Implement the user interface",
         "Implement the UI described by the brief (plain HTML/CSS/JS unless tooling exists).",
         "UI files exist and reference the core correctly", ["arch"]),
        ("rev", "reviewer", "Review the codebase",
         "Review all code for correctness, SOLID and security issues.", "Reviewer approves", ["be", "fe"]),
        ("qa", "qa", "Verify build and tests",
         "Run the test-suite and smoke checks; report exact evidence.", "All tests pass", ["rev"]),
    ]
    chosen: dict[str, TaskNode] = {}
    skipped_deps: dict[str, list[str]] = {}
    tasks: list[TaskNode] = []
    for key, kind, title, desc, acc, deps in slots:
        assignee = _find_kind(team, kind)
        resolved: list[str] = []
        for d in deps:
            resolved += [d] if d in chosen else skipped_deps.get(d, [])
        if assignee is None:
            skipped_deps[key] = resolved
            continue
        t = TaskNode(id=new_id(), project_id=project_id, title=title, description=f"{desc}\n\nBrief: {brief}",
                     assignee=assignee, acceptance=acc, ord=len(tasks),
                     depends_on=[chosen[d].id for d in dict.fromkeys(resolved)],
                     files=["ARCHITECTURE.md"] if key == "arch" else [])
        chosen[key] = t
        tasks.append(t)
    _transitive_reduce(tasks)
    if not any(_kind_of(team, t.assignee) == "engineer" for t in tasks):
        t = TaskNode(id=new_id(), project_id=project_id, title="Implement the brief", description=brief,
                     assignee=resolve_assignee("", "implement", team), acceptance="The brief is implemented",
                     ord=0)
        for other in tasks:
            other.ord += 1
            other.depends_on = other.depends_on or [t.id]
        tasks.insert(0, t)
    return tasks


def _transitive_reduce(tasks: list[TaskNode]) -> None:
    """Drop dependencies already implied through another dependency (keeps the DAG readable)."""
    by_id = {t.id: t for t in tasks}

    def ancestors(tid: str, seen: set[str]) -> set[str]:
        for d in by_id[tid].depends_on:
            if d not in seen:
                seen.add(d)
                ancestors(d, seen)
        return seen

    for t in tasks:
        implied: set[str] = set()
        for d in t.depends_on:
            implied |= ancestors(d, set())
        t.depends_on = [d for d in t.depends_on if d not in implied]


def _kind_of(team: list[AgentTemplate], template_id: str) -> str:
    for t in team:
        if t.id == template_id:
            return role_kind(t)
    return "engineer"


def parse_verdict(text: str, positive: tuple[str, ...], negative: tuple[str, ...]) -> bool | None:
    t = (text or "").upper()
    m = re.search(r"VERDICT\s*[:\-=]?\s*\**\s*([A-Z_ ]{3,40})", t)
    if m:
        word = m.group(1).strip()
        if any(word.startswith(n) for n in negative):
            return False
        if any(word.startswith(p) for p in positive):
            return True
    if any(re.search(rf"\b{re.escape(n)}\b", t) for n in negative):
        return False
    if any(re.search(rf"\b{re.escape(p)}\b", t) for p in positive):
        return True
    return None


def review_verdict(text: str) -> bool | None:
    return parse_verdict(text, ("APPROVE", "APPROVED", "LGTM"),
                         ("CHANGES_REQUESTED", "CHANGES REQUESTED", "REQUEST CHANGES", "REJECT", "NOT APPROVED"))


def qa_verdict(text: str, terminal: list[dict]) -> bool:
    v = parse_verdict(text, ("VERIFIED", "PASS", "PASSED"), ("FAILED", "FAIL", "NOT VERIFIED"))
    if v is not None:
        return v
    if terminal:
        return all(int(t.get("exit_code") or 0) == 0 for t in terminal)
    return True


def _evidence(turn: TurnResult, limit: int = 1500) -> str:
    lines = []
    for t in turn.terminal[-5:]:
        out = (t.get("output") or "").strip()
        if len(out) > limit:
            out = "..." + out[-limit:]
        lines.append(f"$ {t['command']}  (exit {t['exit_code']})\n{out}")
    return "\n".join(lines)


# ====================================================================== runtime state
@dataclass
class _Runner:
    project_id: str
    resume: asyncio.Event = field(default_factory=asyncio.Event)
    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    stop_requested: bool = False
    shutdown: bool = False
    task: asyncio.Task | None = None

    def __post_init__(self) -> None:
        self.resume.set()


class AgentOrchestrator:
    def __init__(self, container: Any, *, max_review_rounds: int = 2, max_qa_rounds: int = 2) -> None:
        self.container = container
        self.repo = AgentRepository(getattr(container, "db", None))
        self.bus = AgentEventBus(self.repo)
        self.gateway = ToolGateway(getattr(container, "plugins", None))
        self.mux = Multiplexer(container, self.gateway)
        self.max_review_rounds = max_review_rounds
        self.max_qa_rounds = max_qa_rounds
        self._runners: dict[str, _Runner] = {}
        self._contexts: dict[str, dict[str, AgentContext]] = {}

    # ------------------------------------------------------------ service lifecycle
    async def start(self) -> None:
        self.gateway.plugins = getattr(self.container, "plugins", None)
        for p in self.repo.list_projects():
            if p.status == "running":  # orphaned by a previous shutdown/crash -> resumable
                self._reset_unfinished(p.id)
                self.repo.set_project_status(p.id, "paused", p.error)

    async def stop(self) -> None:
        runners = list(self._runners.values())
        for r in runners:
            r.shutdown = True
            self._signal_stop(r)
        await asyncio.gather(*(r.task for r in runners if r.task), return_exceptions=True)

    # ------------------------------------------------------------ templates
    def list_templates(self) -> list[dict]:
        return [t.as_dict() for t in self.repo.list_templates()]

    def get_template(self, template_id: str) -> dict | None:
        t = self.repo.get_template(template_id)
        return t.as_dict() if t else None

    def create_template(self, data: dict) -> dict:
        data = dict(data)
        src_id = data.pop("copy_from", None)
        if src_id:
            src = self.repo.get_template(src_id)
            if src is None:
                raise KeyError(src_id)
            base = src.as_dict()
            base.pop("id")
            base["name"] = f"{src.name} (copy)"
            base.update({k: v for k, v in data.items() if v is not None})
            data = base
        return self.repo.create_template(data).as_dict()

    def update_template(self, template_id: str, data: dict) -> dict | None:
        t = self.repo.update_template(template_id, data)
        return t.as_dict() if t else None

    def delete_template(self, template_id: str) -> bool:
        return self.repo.delete_template(template_id)

    # ------------------------------------------------------------ projects
    def _workspace_root(self) -> Path:
        return Path(self.container.settings.workspace_root)

    def create_project(self, name: str, brief: str, team: list[str] | None = None, trusted: bool = False) -> dict:
        name = (name or "").strip() or "Untitled project"
        team = list(dict.fromkeys(team or [t.id for t in self.repo.list_templates() if t.builtin]))
        templates = []
        for tid in team:
            t = self.repo.get_template(tid)
            if t is None:
                raise ValueError(f"unknown template: {tid}")
            templates.append(t)
        pid = new_id()
        ws = Workspace.create(self._workspace_root(), name, pid, brief)
        project = self.repo.create_project(Project(id=pid, name=name, brief=brief or "", workspace=str(ws.root),
                                                   team=team, trusted=bool(trusted)))
        instance_templates = list(templates)
        if not any(role_kind(t) == "coordinator" for t in templates):
            coord = self.repo.get_template("coordinator") or builtin("coordinator")
            instance_templates.insert(0, coord)
        for t in instance_templates:
            self.repo.create_instance(AgentInstance(id=new_id(), project_id=pid, template_id=t.id, name=t.name))
        return self.get_project(project.id) or {}

    def list_projects(self) -> list[dict]:
        out = []
        for p in self.repo.list_projects():
            tasks = self.repo.list_tasks(p.id)
            out.append({**self._project_dict(p), "task_counts": {
                s: sum(1 for t in tasks if t.status == s) for s in ("pending", "in_progress", "review", "verified",
                                                                   "failed")}, "task_total": len(tasks)})
        return out

    def _project_dict(self, p: Project) -> dict:
        return {"id": p.id, "name": p.name, "brief": p.brief, "status": p.status, "workspace": p.workspace,
                "team": p.team, "error": p.error, "trusted": p.trusted, "created_at": p.created_at, "updated_at": p.updated_at}

    def get_project(self, project_id: str) -> dict | None:
        p = self.repo.get_project(project_id)
        if p is None:
            return None
        live = self._contexts.get(project_id, {})
        agents = []
        for inst in self.repo.list_instances(project_id):
            d = inst.as_dict()
            ctx = live.get(inst.id)
            if ctx is not None:
                d["steps_used"], d["tokens_used"] = ctx.steps_used, ctx.tokens_used
            agents.append(d)
        return {**self._project_dict(p), "tasks": [t.as_dict() for t in self.repo.list_tasks(project_id)],
                "agents": agents}

    async def update_project(self, project_id: str, *, trusted: bool | None = None) -> dict:
        """Settings that may change at any time; a running project picks them up on its next tool call."""
        self._require(project_id)
        if trusted is not None:
            self.repo.set_project_trusted(project_id, trusted)
            await self.bus.publish(project_id, "agent_message", agent="system", agent_id=None,
                                   content="Trusted mode on: file, terminal and git tools run without asking "
                                           "(inside the workspace only)." if trusted else
                                           "Trusted mode off: tools follow their Plugin Hub policies again.")
        return self.get_project(project_id) or {}

    def _require(self, project_id: str) -> Project:
        p = self.repo.get_project(project_id)
        if p is None:
            raise KeyError(project_id)
        return p

    def is_running(self, project_id: str) -> bool:
        r = self._runners.get(project_id)
        return bool(r and r.task and not r.task.done())

    async def start_project(self, project_id: str) -> dict:
        p = self._require(project_id)
        if self.is_running(project_id):
            r = self._runners[project_id]
            if not r.resume.is_set():
                return await self.resume_project(project_id)
            raise ProjectStateError("project is already running")
        if p.status in ("failed", "stopped", "done", "paused"):
            self._reset_unfinished(project_id, include_failed=True)
        runner = _Runner(project_id)
        self._runners[project_id] = runner
        self.repo.set_project_status(project_id, "running")
        runner.task = asyncio.create_task(self._run_project(runner), name=f"agent-project-{project_id[:8]}")
        return self.get_project(project_id) or {}

    async def pause_project(self, project_id: str) -> dict:
        self._require(project_id)
        r = self._runners.get(project_id)
        if r is None or not self.is_running(project_id):
            raise ProjectStateError("project is not running")
        r.resume.clear()
        self.repo.set_project_status(project_id, "paused")
        await self.bus.publish(project_id, "status", status="paused")
        return self.get_project(project_id) or {}

    async def resume_project(self, project_id: str) -> dict:
        p = self._require(project_id)
        r = self._runners.get(project_id)
        if r is None or not self.is_running(project_id):
            if p.status in ("paused", "stopped", "idle", "failed"):
                return await self.start_project(project_id)
            raise ProjectStateError(f"cannot resume a project in status '{p.status}'")
        self.repo.set_project_status(project_id, "running")
        r.resume.set()
        await self.bus.publish(project_id, "status", status="running")
        return self.get_project(project_id) or {}

    async def stop_project(self, project_id: str, timeout: float = 10.0) -> dict:
        self._require(project_id)
        r = self._runners.get(project_id)
        if r is not None and r.task and not r.task.done():
            self._signal_stop(r)
            try:
                await asyncio.wait_for(asyncio.shield(r.task), timeout=timeout)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                pass
        else:
            self._reset_unfinished(project_id)
            self.repo.set_project_status(project_id, "stopped")
            await self.bus.publish(project_id, "status", status="stopped")
        return self.get_project(project_id) or {}

    def _signal_stop(self, r: _Runner) -> None:
        r.stop_requested = True
        r.cancel.set()
        r.resume.set()
        if r.task and not r.task.done():
            r.task.cancel()

    async def delete_project(self, project_id: str, delete_files: bool = False) -> None:
        p = self._require(project_id)
        if self.is_running(project_id):
            await self.stop_project(project_id)
        self._runners.pop(project_id, None)
        self._contexts.pop(project_id, None)
        self.repo.delete_project(project_id)
        if delete_files:
            root = self._workspace_root().resolve()
            ws = Path(p.workspace).resolve()
            if root in ws.parents:
                shutil.rmtree(ws, ignore_errors=True)

    async def add_guidance(self, project_id: str, message: str, agent_id: str | None = None) -> dict:
        p = self._require(project_id)
        message = (message or "").strip()
        if not message:
            raise ValueError("message is required")
        contexts = self._load_contexts(p)
        if agent_id:
            if agent_id not in contexts:
                # also accept a template id for convenience
                match = [c for c in contexts.values() if c.template_id == agent_id]
                if not match:
                    raise KeyError(agent_id)
                targets = match
            else:
                targets = [contexts[agent_id]]
        else:
            targets = list(contexts.values())
        for ctx in targets:
            ctx.pending_guidance.append(message)
        await self.bus.publish(project_id, "agent_message", agent="human", agent_id=None, content=message,
                               target=agent_id, guidance=True)
        return {"ok": True, "delivered_to": [c.agent_id for c in targets]}

    # ------------------------------------------------------------ events / files
    def events(self, project_id: str, since: int = 0) -> list[dict]:
        self._require(project_id)
        return self.bus.history(project_id, since=since)

    def workspace(self, project_id: str) -> Workspace:
        return Workspace(self._require(project_id).workspace)

    def files(self, project_id: str) -> list[dict]:
        return self.workspace(project_id).tree()

    def read_file(self, project_id: str, path: str) -> dict:
        return self.workspace(project_id).read_file(path)

    def diff(self, project_id: str, against: str = "initial") -> str:
        return self.workspace(project_id).diff(against)

    # ------------------------------------------------------------ automation entry point
    async def run_single(self, template_id: str, prompt: str, workspace: str | None = None) -> str:
        t = self.repo.get_template(template_id)
        if t is None:
            raise ValueError(f"unknown template: {template_id}")
        self.gateway.plugins = getattr(self.container, "plugins", None)
        if workspace:
            ws_path = Path(workspace).expanduser()
            ws_path.mkdir(parents=True, exist_ok=True)
        else:
            ws_path = Workspace.create(self._workspace_root() / "automation", f"{t.id}-run", new_id(), prompt[:200]).root
        ctx = AgentContext(agent_id=new_id(), template_id=t.id, name=t.name, role=t.role,
                           system_prompt=self._system_prompt(t, None, str(ws_path)), workspace=str(ws_path),
                           allowed_tools=list(t.allowed_tools), max_steps=t.max_steps, temperature=t.temperature,
                           thinking=t.thinking)
        turn = await self.mux.run_turn(ctx, prompt)
        return turn.content

    # ====================================================================== internals
    def _reset_unfinished(self, project_id: str, include_failed: bool = False) -> None:
        states = ("in_progress", "review") + (("failed",) if include_failed else ())
        for t in self.repo.list_tasks(project_id):
            if t.status in states:
                t.status = "pending"
                self.repo.save_task(t)

    def _team_templates(self, p: Project) -> list[AgentTemplate]:
        out = []
        for inst in self.repo.list_instances(p.id):
            t = self.repo.get_template(inst.template_id) or builtin(inst.template_id)
            if t is not None:
                out.append(t)
        return out

    def _system_prompt(self, t: AgentTemplate, p: Project | None, workspace: str) -> str:
        parts = [t.persona_prompt.strip() or f"You are the {t.role}."]
        if p is not None:
            parts.append(f"## Project\nName: {p.name}\nBrief:\n{p.brief.strip()}")
        parts.append("The workspace root is the current directory for every tool call; use relative paths only.")
        return "\n\n".join(parts)

    def _load_contexts(self, p: Project) -> dict[str, AgentContext]:
        ctxs = self._contexts.setdefault(p.id, {})
        for inst in self.repo.list_instances(p.id):
            if inst.id in ctxs:
                continue
            t = self.repo.get_template(inst.template_id) or builtin(inst.template_id)
            if t is None:
                continue
            ctxs[inst.id] = AgentContext(
                agent_id=inst.id, template_id=t.id, name=inst.name, role=t.role,
                system_prompt=self._system_prompt(t, p, p.workspace), workspace=p.workspace,
                allowed_tools=list(t.allowed_tools), history=self.repo.get_history(inst.id),
                max_steps=t.max_steps, temperature=t.temperature, steps_used=inst.steps_used,
                tokens_used=inst.tokens_used, thinking=t.thinking,
            )
        return ctxs

    def _ctx_for(self, p: Project, template_id: str) -> AgentContext | None:
        for ctx in self._load_contexts(p).values():
            if ctx.template_id == template_id:
                return ctx
        return None

    def _ctx_of_kind(self, p: Project, kind: str) -> AgentContext | None:
        for t in self._team_templates(p):
            if role_kind(t) == kind:
                return self._ctx_for(p, t.id)
        return None

    def _owned_elsewhere(self, project_id: str, current: TaskNode | None) -> dict[str, str]:
        """Files owned by other tasks that are not finished yet: writing them now is role drift."""
        if current is None:
            return {}
        out: dict[str, str] = {}
        for t in self.repo.list_tasks(project_id):
            if t.id == current.id or t.status in TERMINAL_TASK_STATUSES:
                continue
            for f in t.files:
                if f not in current.files:
                    out.setdefault(f, f"task '{t.title}' ({t.assignee})")
        return out

    async def _turn(self, runner: _Runner, p: Project, ctx: AgentContext, prompt: str,
                    task: TaskNode | None = None) -> TurnResult:
        async def emit(type_: str, **data: Any) -> None:
            await self.bus.publish(p.id, type_, **data)

        async def checkpoint() -> None:
            if runner.stop_requested:
                raise ProjectStopped()
            if not runner.resume.is_set():
                self.repo.save_instance(ctx.agent_id, status="paused", steps_used=ctx.steps_used,
                                        tokens_used=ctx.tokens_used)
                await runner.resume.wait()
            if runner.stop_requested:
                raise ProjectStopped()

        await checkpoint()
        if ctx.steps_remaining <= 0:
            raise _BudgetExhausted(ctx.name)
        self.repo.save_instance(ctx.agent_id, status="working", steps_used=ctx.steps_used, tokens_used=ctx.tokens_used)
        ctx.owned_elsewhere = self._owned_elsewhere(p.id, task)
        fresh = self.repo.get_project(p.id)
        trusted = bool(fresh.trusted if fresh is not None else p.trusted)
        try:
            return await self.mux.run_turn(ctx, prompt, emit, cancel=runner.cancel, checkpoint=checkpoint,
                                           trusted=trusted)
        finally:
            status = "idle" if ctx.steps_remaining > 0 else "exhausted"
            self.repo.save_instance(ctx.agent_id, status=status, steps_used=ctx.steps_used,
                                    tokens_used=ctx.tokens_used, history=ctx.history)

    async def _set_task(self, t: TaskNode, status: str, result: str | None = None) -> None:
        t.status = status
        if result is not None:
            t.result = result
        self.repo.save_task(t)
        await self.bus.publish(t.project_id, "task_update", task=t.as_dict())

    async def _set_status(self, project_id: str, status: str, error: str | None = None) -> None:
        self.repo.set_project_status(project_id, status, error)
        data: dict[str, Any] = {"status": status}
        if error:
            data["error"] = error
        await self.bus.publish(project_id, "status", **data)

    # ------------------------------------------------------------ main loop
    async def _run_project(self, runner: _Runner) -> None:
        pid = runner.project_id
        try:
            self.gateway.plugins = getattr(self.container, "plugins", None)
            p = self._require(pid)
            await self._set_status(pid, "running")
            if not self.repo.list_tasks(pid):
                await self._plan(runner, p)
            while True:
                if runner.stop_requested:
                    raise ProjectStopped()
                if not runner.resume.is_set():
                    await runner.resume.wait()
                    continue
                tasks = self.repo.list_tasks(pid)
                by_id = {t.id: t for t in tasks}
                for t in tasks:
                    if t.status == "pending" and any(by_id.get(d) and by_id[d].status == "failed" for d in t.depends_on):
                        failed = [by_id[d].title for d in t.depends_on if by_id[d].status == "failed"]
                        await self._set_task(t, "failed", f"Blocked: dependency failed ({', '.join(failed)})")
                ready = [t for t in tasks if t.status == "pending"
                         and all(by_id.get(d) is None or by_id[d].status == "verified" for d in t.depends_on)]
                if not ready:
                    break
                await self._execute_task(runner, self._require(pid), ready[0], tasks)
            tasks = self.repo.list_tasks(pid)
            ok = bool(tasks) and all(t.status == "verified" for t in tasks)
            Workspace(p.workspace).commit("Project run complete")
            failed = [t.title for t in tasks if t.status != "verified"]
            await self._set_status(pid, "done" if ok else "failed",
                                   None if ok else f"{len(failed)} task(s) not verified: {', '.join(failed)[:300]}")
        except (ProjectStopped, asyncio.CancelledError):
            self._reset_unfinished(pid)
            final = "paused" if runner.shutdown else "stopped"
            try:
                await self._set_status(pid, final)
            except Exception:
                log.exception("failed to record stop status")
        except Exception as exc:  # survive any error: mark failed + event
            log.exception("agent project %s failed", pid)
            self._reset_unfinished(pid)
            await self._set_status(pid, "failed", f"{type(exc).__name__}: {exc}")
            await self.bus.publish(pid, "agent_message", agent="system", agent_id=None,
                                   content=f"Run failed: {type(exc).__name__}: {exc}")
        finally:
            for ctx in self._contexts.get(pid, {}).values():
                try:
                    self.repo.save_instance(ctx.agent_id, status="idle", steps_used=ctx.steps_used,
                                            tokens_used=ctx.tokens_used, history=ctx.history)
                except Exception:
                    pass
            if self._runners.get(pid) is runner:
                self._runners.pop(pid, None)

    async def _plan(self, runner: _Runner, p: Project) -> list[TaskNode]:
        team = self._team_templates(p)
        coord = self._ctx_of_kind(p, "coordinator")
        tasks: list[TaskNode] | None = None
        if coord is not None:
            roster = "\n".join(f"- {t.id}: {t.name} ({t.role})" for t in team if role_kind(t) != "coordinator")
            prompt = (f"Product brief:\n{p.brief}\n\nTeam (use these assignee ids):\n{roster}\n\n"
                      "Give every implementation task a \"files\" list of the paths it owns (tests included).\n"
                      "Return the JSON task plan now.")
            try:
                turn = await self._turn(runner, p, coord, prompt)
                tasks = parse_plan(turn.content, p.id, team) or parse_plan(turn.raw, p.id, team)
            except _BudgetExhausted:
                tasks = None
        if not tasks:
            tasks = default_plan(p.id, p.brief, team)
            await self.bus.publish(p.id, "agent_message", agent="system", agent_id=None,
                                   content="Coordinator plan could not be parsed; using the default plan "
                                           "(Architect -> Backend/Frontend -> Reviewer -> QA).")
        self.repo.replace_tasks(p.id, tasks)
        for t in tasks:
            await self.bus.publish(p.id, "task_update", task=t.as_dict())
        return tasks

    # ------------------------------------------------------------ task execution
    def _files_summary(self, p: Project, limit: int = 80) -> str:
        files = [e["path"] for e in Workspace(p.workspace).tree() if e["type"] == "file"]
        more = f"\n... (+{len(files) - limit} more)" if len(files) > limit else ""
        return "\n".join(files[:limit]) + more if files else "(empty)"

    def _task_prompt(self, p: Project, t: TaskNode, tasks: list[TaskNode]) -> str:
        def owns(x: TaskNode) -> str:
            return f" owns: {', '.join(x.files)}" if x.files else ""

        board = "\n".join(f"- [{x.status}] {x.title} ({x.assignee}){owns(x)}" for x in tasks)
        mine = (f"Files you own: {', '.join(t.files)}. Write only these (plus new helpers no other task owns).\n"
                if t.files else "")
        others = [x for x in tasks if x.id != t.id and x.files and x.status not in TERMINAL_TASK_STATUSES]
        rule = ("Files owned by other unfinished tasks are read-only for you; writes to them are refused.\n"
                if others else "")
        return (f"## Your task: {t.title}\n{t.description}\n\nAcceptance criteria: {t.acceptance or 'n/a'}\n\n"
                f"{mine}{rule}\n## Task board\n{board}\n\n## Current files\n{self._files_summary(p)}\n\n"
                "Do the work now using your tools, then reply with a short summary.")

    async def _execute_task(self, runner: _Runner, p: Project, t: TaskNode, tasks: list[TaskNode]) -> None:
        team = self._team_templates(p)
        ctx = self._ctx_for(p, t.assignee) or self._ctx_of_kind(p, "engineer")
        if ctx is None:
            await self._set_task(t, "failed", f"No agent available for assignee '{t.assignee}'")
            return
        kind = _kind_of(team, ctx.template_id)
        t.attempts += 1
        await self._set_task(t, "in_progress")
        try:
            work = await self._turn(runner, p, ctx, self._task_prompt(p, t, tasks), task=t)
            if kind in ("reviewer", "qa"):
                await self._gate_own_task(runner, p, t, ctx, kind, work, team, tasks)
            else:
                await self._gate_engineering_task(runner, p, t, ctx, work)
        except _BudgetExhausted as exc:
            await self._set_task(t, "failed", f"Agent '{exc}' exhausted its step budget.")
        if t.status == "verified":
            Workspace(p.workspace).commit(f"Task verified: {t.title}")

    def _review_prompt(self, p: Project, t: TaskNode, work: TurnResult) -> str:
        diff = Workspace(p.workspace).diff("head")
        if len(diff) > 6000:
            diff = diff[:6000] + "\n...[diff truncated; read files for more]..."
        return (f"Review the work for task: {t.title}\nAcceptance criteria: {t.acceptance or 'n/a'}\n\n"
                f"Engineer summary:\n{work.content or '(none)'}\n\nChanged files: {', '.join(work.files_changed) or 'none'}"
                f"\n\nDiff:\n{diff or '(no diff)'}\n\nEnd with the VERDICT line.")

    def _qa_prompt(self, p: Project, t: TaskNode) -> str:
        return (f"Verify task: {t.title}\nAcceptance criteria: {t.acceptance or 'n/a'}\n\n"
                f"## Current files\n{self._files_summary(p)}\n\n"
                "Run the commands needed to verify (e.g. the tests), then end with the VERDICT line.")

    @staticmethod
    def _fix_prompt(t: TaskNode, who: str, feedback: str) -> str:
        return (f"The {who} found problems with your task '{t.title}':\n{feedback.strip() or '(no details)'}\n\n"
                "Fix them now using your tools, then reply with a short summary.")

    async def _gate_engineering_task(self, runner: _Runner, p: Project, t: TaskNode, ctx: AgentContext,
                                     work: TurnResult) -> None:
        await self._set_task(t, "review", work.content[:4000])
        reviewer = self._ctx_of_kind(p, "reviewer")
        if reviewer is not None and reviewer.agent_id != ctx.agent_id:
            for rnd in range(self.max_review_rounds + 1):
                review = await self._turn(runner, p, reviewer, self._review_prompt(p, t, work), task=t)
                if review_verdict(review.content) is not False:
                    break
                if rnd == self.max_review_rounds:
                    await self._set_task(t, "failed", f"Reviewer requested changes:\n{review.content[:3000]}")
                    return
                await self._set_task(t, "in_progress")
                work = await self._turn(runner, p, ctx, self._fix_prompt(t, "Code Reviewer", review.content),
                                       task=t)
                await self._set_task(t, "review", work.content[:4000])
        qa = self._ctx_of_kind(p, "qa")
        if qa is None or qa.agent_id == ctx.agent_id:
            await self._set_task(t, "verified", work.content[:4000] or "Done.")
            return
        for rnd in range(self.max_qa_rounds + 1):
            check = await self._turn(runner, p, qa, self._qa_prompt(p, t), task=t)
            evidence = _evidence(check)
            summary = f"{check.content[:2000]}\n\nEvidence:\n{evidence}" if evidence else check.content[:3000]
            if qa_verdict(check.content, check.terminal):
                await self._set_task(t, "verified", summary)
                return
            if rnd == self.max_qa_rounds:
                await self._set_task(t, "failed", summary)
                return
            await self._set_task(t, "in_progress")
            await self._turn(runner, p, ctx, self._fix_prompt(t, "QA verifier", summary), task=t)
            await self._set_task(t, "review")

    async def _gate_own_task(self, runner: _Runner, p: Project, t: TaskNode, ctx: AgentContext, kind: str,
                             work: TurnResult, team: list[AgentTemplate], tasks: list[TaskNode]) -> None:
        """Reviewer/QA-owned task: their verdict decides; on rejection the owning engineers fix (bounded)."""
        rounds = self.max_review_rounds if kind == "reviewer" else self.max_qa_rounds
        for rnd in range(rounds + 1):
            if kind == "reviewer":
                ok = review_verdict(work.content) is not False
                summary = work.content[:3000]
            else:
                ok = qa_verdict(work.content, work.terminal)
                ev = _evidence(work)
                summary = f"{work.content[:2000]}\n\nEvidence:\n{ev}" if ev else work.content[:3000]
            if ok:
                await self._set_task(t, "verified", summary)
                return
            if rnd == rounds:
                await self._set_task(t, "failed", summary)
                return
            await self._set_task(t, "review", summary)
            for fixer in self._fixers(p, t, tasks, team):
                await self._turn(runner, p, fixer, self._fix_prompt(t, ctx.name, summary))
            await self._set_task(t, "in_progress")
            prompt = self._task_prompt(p, t, self.repo.list_tasks(p.id)) + "\n\nThe engineers applied fixes; re-check."
            work = await self._turn(runner, p, ctx, prompt, task=t)

    def _fixers(self, p: Project, t: TaskNode, tasks: list[TaskNode], team: list[AgentTemplate]) -> list[AgentContext]:
        by_id = {x.id: x for x in tasks}
        seen, stack, owners = set(), list(t.depends_on), []
        while stack:  # walk dependencies transitively to find the engineers who own the work
            d = stack.pop()
            if d in seen or d not in by_id:
                continue
            seen.add(d)
            dep = by_id[d]
            if _kind_of(team, dep.assignee) == "engineer" and dep.assignee not in owners:
                owners.append(dep.assignee)
            stack.extend(dep.depends_on)
        if not owners:
            owners = [x.id for x in team if role_kind(x) == "engineer"][:1]
        return [c for c in (self._ctx_for(p, o) for o in owners) if c is not None]


class _BudgetExhausted(Exception):
    pass


__all__ = ["AgentOrchestrator", "ProjectStateError", "ProjectStopped", "PathEscapeError", "parse_plan",
           "default_plan", "extract_json", "review_verdict", "qa_verdict", "role_kind"]
