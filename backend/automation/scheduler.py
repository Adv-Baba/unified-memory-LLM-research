"""AutomationScheduler: persistent asyncio scheduler + file polling + webhook/manual dispatch.

A single loop task ticks every ``tick_seconds`` (1 s default): fires due time-based triggers (persisted
``next_run_at``), polls file triggers, and spawns each run as its own task. LLM work inside runs goes through
ChatService at ``Priority.AUTOMATION`` so interactive chat always wins the inference queue.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from .models import Run, Workflow, WorkflowValidationError, new_id, parse_workflow
from .repository import AutomationRepository
from .runner import STEP_ACTIONS, RunControl, WorkflowRunner
from .triggers import TriggerContext, get_trigger

log = logging.getLogger("tt.automation")


class AutomationScheduler:
    def __init__(self, container: Any, *, tick_seconds: float = 1.0, repo: AutomationRepository | None = None) -> None:
        self.container = container
        self.tick_seconds = tick_seconds
        self._repo = repo
        self._runner: WorkflowRunner | None = None
        self._loop_task: asyncio.Task | None = None
        self._runs: dict[str, tuple[asyncio.Task, RunControl, str]] = {}  # run_id -> (task, control, workflow_id)
        self._started = False

    # ------------------------------------------------------------------ wiring
    @property
    def repo(self) -> AutomationRepository:
        if self._repo is None:
            db = self.container.db
            if db is None and getattr(self.container, "repos", None) is not None:
                db = getattr(self.container.repos, "db", None)
            if db is None:
                raise RuntimeError("AutomationScheduler needs container.db")
            self._repo = AutomationRepository(db)
        return self._repo

    @property
    def runner(self) -> WorkflowRunner:
        if self._runner is None:
            self._runner = WorkflowRunner(self.container, self.repo)
        return self._runner

    def trigger_context(self) -> TriggerContext:
        s = self.container.settings
        roots = [Path(getattr(s, "workspace_root"))]
        for attr in ("data_dir", "repo_root"):
            if getattr(s, attr, None):
                roots.append(Path(getattr(s, attr)))
        return TriggerContext(roots)

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        stale = self.repo.fail_stale_runs()
        if stale:
            log.info("marked %d interrupted automation runs as failed", stale)
        now = time.time()
        for wf in self.repo.list_workflows():
            self._reschedule(wf, now, keep_future=True)
        self._loop_task = asyncio.create_task(self._loop(), name="automation-scheduler")

    async def stop(self) -> None:
        self._started = False
        if self._loop_task:
            self._loop_task.cancel()
            with contextlib.suppress(BaseException):
                await self._loop_task
            self._loop_task = None
        for run_id, (task, control, _) in list(self._runs.items()):
            control.request_cancel()
            task.cancel()
        tasks = [t for t, _, _ in self._runs.values()]
        if tasks:
            await asyncio.wait(tasks, timeout=5)
        self._runs.clear()

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                log.exception("automation scheduler tick failed")
            await asyncio.sleep(self.tick_seconds)

    async def tick(self, now: float | None = None) -> list[str]:
        """One scheduling pass; returns ids of runs started (public for tests)."""
        now = time.time() if now is None else now
        started: list[str] = []
        for wf in self.repo.list_workflows():
            if not wf.enabled:
                continue
            try:
                trig = get_trigger(wf.trigger.kind)
            except WorkflowValidationError:
                continue
            if trig.scheduled and wf.next_run_at is not None and wf.next_run_at <= now:
                if self._is_running(wf.id):  # never pile up overlapping scheduled runs
                    self._reschedule(wf, now)
                    continue
                run_id = self._start_run(wf, trigger=wf.trigger.kind, payload={"scheduled_at": wf.next_run_at})
                started.append(run_id)
                wf.last_run_at = now
                self._reschedule(wf, now, last_run=now)
            elif trig.polling:
                state = dict(wf.state)
                try:
                    payload = trig.poll(wf.trigger.config, state, self.trigger_context())
                except Exception as exc:  # noqa: BLE001
                    log.warning("trigger poll failed for %s: %s", wf.id, exc)
                    payload = None
                if state != wf.state:
                    self.repo.update_state(wf.id, state)
                if payload is not None and not self._is_running(wf.id):
                    started.append(self._start_run(wf, trigger=wf.trigger.kind, payload=payload))
        return started

    def _reschedule(self, wf: Workflow, now: float, *, last_run: float | None = None, keep_future: bool = False) -> None:
        try:
            trig = get_trigger(wf.trigger.kind)
        except WorkflowValidationError:
            self.repo.update_schedule(wf.id, None)
            return
        if not wf.enabled or not trig.scheduled:
            nxt = None
        elif keep_future and wf.next_run_at is not None and (wf.next_run_at > now or wf.trigger.kind == "once"):
            nxt = wf.next_run_at
        else:
            try:
                nxt = trig.next_run(wf.trigger.config, now, last_run if last_run is not None else wf.last_run_at)
            except Exception as exc:  # noqa: BLE001
                log.warning("cannot compute next run for %s: %s", wf.id, exc)
                nxt = None
        wf.next_run_at = nxt
        self.repo.update_schedule(wf.id, nxt)

    # ------------------------------------------------------------------ validation / CRUD
    def validate(self, wf: Workflow) -> None:
        trig = get_trigger(wf.trigger.kind)
        trig.validate(wf.trigger.config)
        if wf.trigger.kind == "file":
            self.trigger_context().check_path(wf.trigger.config["path"])
        for s in wf.steps:
            if s.kind not in STEP_ACTIONS:
                raise WorkflowValidationError(f"step {s.id!r}: unknown kind {s.kind!r}; expected {sorted(STEP_ACTIONS)}")
            if s.kind == "condition" and not isinstance(s.config.get("expression"), str):
                raise WorkflowValidationError(f"step {s.id!r}: condition needs an expression")
            if s.kind == "tool" and not s.config.get("tool"):
                raise WorkflowValidationError(f"step {s.id!r}: tool step needs 'tool'")
            if s.kind == "llm" and not s.config.get("prompt"):
                raise WorkflowValidationError(f"step {s.id!r}: llm step needs 'prompt'")

    def list_workflows(self) -> list[dict]:
        return [wf.to_dict() for wf in self.repo.list_workflows()]

    def get_workflow(self, workflow_id: str) -> Workflow:
        wf = self.repo.get_workflow(workflow_id)
        if wf is None:
            raise KeyError(f"workflow not found: {workflow_id}")
        return wf

    def create_workflow(self, data: dict) -> dict:
        wf = parse_workflow(data)
        self.validate(wf)
        self.repo.save_workflow(wf)
        self._reschedule(wf, time.time())
        return self.get_workflow(wf.id).to_dict()

    def update_workflow(self, workflow_id: str, data: dict) -> dict:
        existing = self.get_workflow(workflow_id)
        wf = parse_workflow(data, existing=existing)
        self.validate(wf)
        if wf.trigger.to_dict() != existing.trigger.to_dict():
            wf.state = {}
        self.repo.save_workflow(wf)
        self._reschedule(wf, time.time())
        return self.get_workflow(wf.id).to_dict()

    async def delete_workflow(self, workflow_id: str) -> bool:
        for run_id, (_, _, wid) in list(self._runs.items()):
            if wid == workflow_id:
                await self.cancel_run(run_id)
        return self.repo.delete_workflow(workflow_id)

    def pause(self, workflow_id: str) -> dict:
        wf = self.get_workflow(workflow_id)
        self.repo.set_enabled(wf.id, False)
        self.repo.update_schedule(wf.id, None)
        return self.get_workflow(wf.id).to_dict()

    def resume(self, workflow_id: str) -> dict:
        wf = self.get_workflow(workflow_id)
        self.repo.set_enabled(wf.id, True)
        wf.enabled = True
        self._reschedule(wf, time.time())
        return self.get_workflow(wf.id).to_dict()

    # ------------------------------------------------------------------ runs
    def _is_running(self, workflow_id: str) -> bool:
        return any(wid == workflow_id and not t.done() for t, _, wid in self._runs.values())

    def _start_run(self, wf: Workflow, trigger: str, payload: Any = None) -> str:
        run = Run(id=new_id(), workflow_id=wf.id, trigger=trigger, payload=payload)
        self.repo.save_run(run)
        control = RunControl()
        task = asyncio.create_task(self._execute(wf, run, control), name=f"automation-run-{run.id}")
        self._runs[run.id] = (task, control, wf.id)
        return run.id

    async def _execute(self, wf: Workflow, run: Run, control: RunControl) -> Run:
        try:
            result = await self.runner.execute(wf, run, control)
        except asyncio.CancelledError:
            run.status, run.error, run.finished_at = "cancelled", "cancelled", time.time()
            for s in run.steps:
                if s.status in ("pending", "running"):
                    s.status = "cancelled"
            self.repo.save_run(run)
            result = run
        except Exception as exc:  # noqa: BLE001
            run.status, run.error, run.finished_at = "failed", str(exc), time.time()
            self.repo.save_run(run)
            result = run
        finally:
            self._runs.pop(run.id, None)
        with contextlib.suppress(Exception):
            self.repo.update_last_run(wf.id, result.status, result.finished_at or time.time())
        log.info("automation %s run %s -> %s", wf.name, run.id, result.status)
        return result

    async def run_now(self, workflow_id: str, trigger: str = "manual", payload: Any = None) -> str:
        wf = self.get_workflow(workflow_id)
        return self._start_run(wf, trigger=trigger, payload=payload)

    async def fire_webhook(self, workflow_id: str, payload: Any, token: str | None = None) -> str:
        wf = self.get_workflow(workflow_id)
        if wf.trigger.kind != "webhook":
            raise WorkflowValidationError("workflow is not webhook-triggered")
        if not wf.enabled:
            raise WorkflowValidationError("workflow is paused")
        expected = wf.trigger.config.get("token")
        if expected and token != expected:
            raise PermissionError("invalid webhook token")
        return self._start_run(wf, trigger="webhook", payload=payload)

    async def retry(self, run_id: str) -> str:
        run = self.repo.get_run(run_id)
        if run is None:
            raise KeyError(f"run not found: {run_id}")
        wf = self.get_workflow(run.workflow_id)
        return self._start_run(wf, trigger=f"retry:{run.trigger}"[:64], payload=run.payload)

    async def cancel_run(self, run_id: str) -> bool:
        entry = self._runs.get(run_id)
        if entry is None:
            return False
        task, control, _ = entry
        control.request_cancel()
        task.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(asyncio.shield(task), 5)
        return True

    def pause_run(self, run_id: str) -> bool:
        entry = self._runs.get(run_id)
        if entry is None:
            return False
        entry[1].pause()
        return True

    def resume_run(self, run_id: str) -> bool:
        entry = self._runs.get(run_id)
        if entry is None:
            return False
        entry[1].unpause()
        return True

    def get_run(self, run_id: str) -> dict:
        run = self.repo.get_run(run_id)
        if run is None:
            raise KeyError(f"run not found: {run_id}")
        return run.to_dict()

    def list_runs(self, workflow_id: str, limit: int = 50) -> list[dict]:
        self.get_workflow(workflow_id)
        return [r.to_dict() for r in self.repo.list_runs(workflow_id, limit)]

    async def wait_run(self, run_id: str, timeout: float = 30.0) -> dict:
        entry = self._runs.get(run_id)
        if entry is not None:
            await asyncio.wait_for(asyncio.shield(entry[0]), timeout)
        return self.get_run(run_id)

    # ------------------------------------------------------------------ import / export
    def export_workflow(self, workflow_id: str, fmt: str = "json") -> str:
        definition = self.get_workflow(workflow_id).definition()
        if fmt == "yaml":
            return to_yaml(definition)
        if fmt != "json":
            raise ValueError("format must be json or yaml")
        return json.dumps(definition, indent=2, ensure_ascii=False)

    def import_workflow(self, content: str | dict) -> dict:
        if isinstance(content, dict):
            data = content
        else:
            text = (content or "").strip()
            try:
                data = json.loads(text)
            except ValueError:
                try:
                    data = from_yaml(text)
                except ValueError as exc:
                    raise WorkflowValidationError(f"content is neither valid JSON nor supported YAML: {exc}") from exc
        if not isinstance(data, dict):
            raise WorkflowValidationError("imported workflow must be an object")
        data = {k: v for k, v in data.items() if k not in ("id", "created_at", "updated_at", "next_run_at",
                                                            "last_run_status", "last_run_at")}
        return self.create_workflow(data)


# ====================================================================================== tiny YAML
def _yaml_scalar(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    return json.dumps(str(v), ensure_ascii=False)  # JSON strings are valid YAML double-quoted scalars


def to_yaml(obj: Any, indent: int = 0) -> str:
    pad = "  " * indent
    lines: list[str] = []
    if isinstance(obj, dict):
        if not obj:
            return pad + "{}\n"
        for k, v in obj.items():
            key = k if isinstance(k, str) and k.replace("_", "").replace("-", "").isalnum() else json.dumps(str(k))
            if isinstance(v, (dict, list)) and v:
                lines.append(f"{pad}{key}:\n{to_yaml(v, indent + 1)}")
            elif isinstance(v, dict):
                lines.append(f"{pad}{key}: {{}}\n")
            elif isinstance(v, list):
                lines.append(f"{pad}{key}: []\n")
            else:
                lines.append(f"{pad}{key}: {_yaml_scalar(v)}\n")
        return "".join(lines)
    if isinstance(obj, list):
        if not obj:
            return pad + "[]\n"
        for item in obj:
            if isinstance(item, (dict, list)) and item:
                body = to_yaml(item, indent + 1)
                lines.append(f"{pad}- {body.lstrip()}")
            else:
                lines.append(f"{pad}- {_yaml_scalar(item) if not isinstance(item, (dict, list)) else ('{}' if isinstance(item, dict) else '[]')}\n")
        return "".join(lines)
    return pad + _yaml_scalar(obj) + "\n"


def _parse_scalar(s: str) -> Any:
    s = s.strip()
    if s in ("null", "~", ""):
        return None
    if s == "true":
        return True
    if s == "false":
        return False
    if s == "{}":
        return {}
    if s == "[]":
        return []
    if s.startswith('"'):
        return json.loads(s)
    if s.startswith("'") and s.endswith("'"):
        return s[1:-1].replace("''", "'")
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def from_yaml(text: str) -> Any:
    """Parse the block-style YAML subset produced by :func:`to_yaml` (maps, lists, scalars)."""
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise ValueError("empty document")

    def indent_of(ln: str) -> int:
        return len(ln) - len(ln.lstrip(" "))

    def parse_block(i: int, ind: int) -> tuple[Any, int]:
        if lines[i].lstrip().startswith("- "):
            out_list: list[Any] = []
            while i < len(lines) and indent_of(lines[i]) == ind and lines[i].lstrip().startswith("-"):
                rest = lines[i].lstrip()[1:].strip()
                if not rest:
                    val, i = parse_block(i + 1, indent_of(lines[i + 1]))
                    out_list.append(val)
                    continue
                if _is_key(rest) or rest.startswith("- ") or rest == "-":
                    # inline first key of a mapping item: rewrite as an indented mapping
                    lines[i] = " " * (ind + 2) + rest
                    val, i = parse_block(i, ind + 2)
                    out_list.append(val)
                    continue
                out_list.append(_parse_scalar(rest))
                i += 1
            return out_list, i
        out: dict[str, Any] = {}
        while i < len(lines) and indent_of(lines[i]) == ind:
            ln = lines[i].strip()
            if not _is_key(ln):
                raise ValueError(f"expected 'key: value' at line: {ln!r}")
            key, _, rest = _split_key(ln)
            if rest.strip():
                out[key] = _parse_scalar(rest)
                i += 1
            elif i + 1 < len(lines) and indent_of(lines[i + 1]) > ind:
                out[key], i = parse_block(i + 1, indent_of(lines[i + 1]))
            elif i + 1 < len(lines) and indent_of(lines[i + 1]) == ind and lines[i + 1].lstrip().startswith("- "):
                out[key], i = parse_block(i + 1, ind)
            else:
                out[key] = None
                i += 1
        return out, i

    value, end = parse_block(0, indent_of(lines[0]))
    if end != len(lines):
        raise ValueError(f"unexpected content at line: {lines[end].strip()!r}")
    return value


def _split_key(ln: str) -> tuple[str, str, str]:
    if ln.startswith('"'):
        end = ln.index('":', 1) + 1
        return json.loads(ln[:end]), ":", ln[end + 1:]
    key, sep, rest = ln.partition(":")
    return key.strip(), sep, rest


def _is_key(s: str) -> bool:
    if s.startswith('"'):
        return '":' in s
    if s.startswith(("'", "[", "{")):
        return False
    key, sep, rest = s.partition(":")
    return bool(sep) and bool(key.strip()) and (rest == "" or rest.startswith(" ")) and " " not in key.strip()
