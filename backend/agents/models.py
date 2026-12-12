"""Sub-agent domain models (pure data, no I/O)."""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any

TASK_STATUSES = ("pending", "in_progress", "review", "verified", "failed")
PROJECT_STATUSES = ("idle", "running", "paused", "stopped", "done", "failed")
TERMINAL_TASK_STATUSES = ("verified", "failed")


def new_id() -> str:
    return uuid.uuid4().hex


def now() -> float:
    return time.time()


@dataclass
class AgentTemplate:
    id: str
    name: str
    role: str
    persona_prompt: str
    allowed_tools: list[str] = field(default_factory=list)
    max_steps: int = 30
    temperature: float = 0.2
    builtin: bool = False
    thinking: bool = False  # <think> reasoning off by default: agents spend their token budget on tool work

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentContext:
    """Isolated per-agent state multiplexed over the single shared engine slab."""

    agent_id: str
    template_id: str
    name: str
    role: str
    system_prompt: str
    workspace: str
    allowed_tools: list[str] = field(default_factory=list)
    history: list[dict[str, str]] = field(default_factory=list)  # [{role, content}] (system prompt excluded)
    max_steps: int = 30
    temperature: float = 0.2
    max_tokens: int = 2048
    steps_used: int = 0
    tokens_used: int = 0
    pending_guidance: list[str] = field(default_factory=list)
    thinking: bool | None = False
    # Files owned by OTHER unfinished tasks (normalized relative path -> owner label). Writes to them are refused.
    # An entry ending in "/" owns the whole directory.
    owned_elsewhere: dict[str, str] = field(default_factory=dict)

    @property
    def steps_remaining(self) -> int:
        return max(0, self.max_steps - self.steps_used)


@dataclass
class AgentInstance:
    id: str
    project_id: str
    template_id: str
    name: str
    status: str = "idle"  # idle | working | waiting | done | failed
    steps_used: int = 0
    tokens_used: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "template_id": self.template_id,
            "name": self.name,
            "status": self.status,
            "steps_used": self.steps_used,
            "tokens_used": self.tokens_used,
        }


@dataclass
class TaskNode:
    id: str
    project_id: str
    title: str
    description: str = ""
    assignee: str = "backend"  # template id
    status: str = "pending"
    depends_on: list[str] = field(default_factory=list)
    acceptance: str = ""
    result: str = ""
    ord: int = 0
    attempts: int = 0
    files: list[str] = field(default_factory=list)  # workspace paths this task owns ("dir/" = whole directory)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "description": self.description,
            "assignee": self.assignee,
            "status": self.status,
            "depends_on": list(self.depends_on),
            "acceptance": self.acceptance,
            "result": self.result,
            "order": self.ord,
            "attempts": self.attempts,
            "files": list(self.files),
        }


@dataclass
class Project:
    id: str
    name: str
    brief: str
    workspace: str
    team: list[str] = field(default_factory=list)
    status: str = "idle"
    trusted: bool = False  # workspace-scoped tools (filesystem/terminal/git) auto-allowed for this project's agents
    error: str | None = None
    created_at: float = field(default_factory=now)
    updated_at: float = field(default_factory=now)


@dataclass
class AgentEvent:
    project_id: str
    type: str
    data: dict[str, Any] = field(default_factory=dict)
    seq: int = 0
    ts: float = field(default_factory=now)

    def as_dict(self) -> dict[str, Any]:
        return {**self.data, "type": self.type, "seq": self.seq, "ts": self.ts, "project_id": self.project_id}


@dataclass
class TurnResult:
    content: str
    raw: str = ""
    steps: int = 0
    tokens: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)  # [{name, arguments, result}]
    terminal: list[dict[str, Any]] = field(default_factory=list)  # [{command, output, exit_code}]
    files_changed: list[str] = field(default_factory=list)
    budget_exhausted: bool = False
