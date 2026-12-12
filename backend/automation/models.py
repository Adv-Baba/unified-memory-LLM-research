"""Automation domain models: Workflow, TriggerSpec, Step, Run, StepRun (+ structural validation)."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

RUN_STATUSES = ("running", "success", "failed", "cancelled")
STEP_STATUSES = ("pending", "running", "success", "failed", "skipped", "cancelled")
STEP_ID_RE = re.compile(r"^[A-Za-z0-9_\-]{1,64}$")


class WorkflowValidationError(ValueError):
    pass


def new_id() -> str:
    return uuid.uuid4().hex


@dataclass
class TriggerSpec:
    kind: str = "manual"
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "config": dict(self.config)}

    @classmethod
    def from_dict(cls, data: Any) -> "TriggerSpec":
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise WorkflowValidationError("trigger must be an object")
        kind = data.get("kind") or "manual"
        config = data.get("config") or {}
        if not isinstance(kind, str) or not isinstance(config, dict):
            raise WorkflowValidationError("trigger.kind must be a string and trigger.config an object")
        return cls(kind=kind, config=dict(config))


@dataclass
class Step:
    id: str
    kind: str
    name: str = ""
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name or self.id, "kind": self.kind, "config": dict(self.config)}

    @classmethod
    def from_dict(cls, data: Any, index: int = 0) -> "Step":
        if not isinstance(data, dict):
            raise WorkflowValidationError(f"step #{index + 1} must be an object")
        sid = str(data.get("id") or f"step{index + 1}")
        if not STEP_ID_RE.match(sid):
            raise WorkflowValidationError(f"step id {sid!r} must match [A-Za-z0-9_-]{{1,64}}")
        kind = data.get("kind")
        if not isinstance(kind, str) or not kind:
            raise WorkflowValidationError(f"step {sid!r} needs a kind")
        config = data.get("config") or {}
        if not isinstance(config, dict):
            raise WorkflowValidationError(f"step {sid!r} config must be an object")
        return cls(id=sid, kind=kind, name=str(data.get("name") or sid), config=dict(config))


@dataclass
class Workflow:
    id: str
    name: str
    description: str = ""
    enabled: bool = True
    trigger: TriggerSpec = field(default_factory=TriggerSpec)
    steps: list[Step] = field(default_factory=list)
    workspace: str | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    next_run_at: float | None = None
    last_run_status: str | None = None
    last_run_at: float | None = None
    state: dict[str, Any] = field(default_factory=dict)  # trigger-private state (e.g. file mtimes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id, "name": self.name, "description": self.description, "enabled": self.enabled,
            "trigger": self.trigger.to_dict(), "steps": [s.to_dict() for s in self.steps],
            "workspace": self.workspace, "created_at": self.created_at, "updated_at": self.updated_at,
            "next_run_at": self.next_run_at, "last_run_status": self.last_run_status,
            "last_run_at": self.last_run_at,
        }

    def definition(self) -> dict[str, Any]:
        """Portable definition for export/import (no ids/timestamps/runtime state)."""
        return {"name": self.name, "description": self.description, "enabled": self.enabled,
                "trigger": self.trigger.to_dict(), "steps": [s.to_dict() for s in self.steps],
                **({"workspace": self.workspace} if self.workspace else {})}


def parse_workflow(data: Any, *, existing: Workflow | None = None) -> Workflow:
    """Structural validation of a workflow payload. Trigger/step semantic checks live in triggers/runner."""
    if not isinstance(data, dict):
        raise WorkflowValidationError("workflow must be an object")
    name = data.get("name", existing.name if existing else None)
    if not isinstance(name, str) or not name.strip():
        raise WorkflowValidationError("name is required")
    steps_raw = data.get("steps", [s.to_dict() for s in existing.steps] if existing else [])
    if not isinstance(steps_raw, list):
        raise WorkflowValidationError("steps must be a list")
    steps = [Step.from_dict(s, i) for i, s in enumerate(steps_raw)]
    ids = [s.id for s in steps]
    if len(ids) != len(set(ids)):
        raise WorkflowValidationError("step ids must be unique")
    trigger = TriggerSpec.from_dict(data["trigger"]) if "trigger" in data else (
        existing.trigger if existing else TriggerSpec())
    workspace = data.get("workspace", existing.workspace if existing else None)
    if workspace is not None and not isinstance(workspace, str):
        raise WorkflowValidationError("workspace must be a string")
    now = time.time()
    return Workflow(
        id=existing.id if existing else new_id(),
        name=name.strip(),
        description=str(data.get("description", existing.description if existing else "") or ""),
        enabled=bool(data.get("enabled", existing.enabled if existing else True)),
        trigger=trigger, steps=steps, workspace=workspace or None,
        created_at=existing.created_at if existing else now, updated_at=now,
        next_run_at=existing.next_run_at if existing else None,
        last_run_status=existing.last_run_status if existing else None,
        last_run_at=existing.last_run_at if existing else None,
        state=dict(existing.state) if existing else {},
    )


@dataclass
class StepRun:
    step_id: str
    name: str = ""
    kind: str = ""
    status: str = "pending"
    input: Any = None
    output: Any = None
    tokens: int = 0
    duration_ms: int = 0
    error: str | None = None
    started_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "StepRun":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Run:
    id: str
    workflow_id: str
    trigger: str
    payload: Any = None
    status: str = "running"
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None
    steps: list[StepRun] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "workflow_id": self.workflow_id, "trigger": self.trigger, "payload": self.payload,
                "status": self.status, "started_at": self.started_at, "finished_at": self.finished_at,
                "error": self.error, "steps": [s.to_dict() for s in self.steps],
                "total_tokens": sum(int(s.tokens or 0) for s in self.steps),
                "duration_ms": int(((self.finished_at or time.time()) - self.started_at) * 1000)}
