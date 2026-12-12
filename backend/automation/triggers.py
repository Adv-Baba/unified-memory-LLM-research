"""Trigger registry (OCP): cron, interval, once, file, webhook, manual.

Time-based triggers implement ``next_run(config, after, last_run)``; polling triggers implement
``poll(config, state, context)`` returning a payload (and mutating ``state``) when they fire.
Register new kinds with :func:`register_trigger`.
"""

from __future__ import annotations

import fnmatch
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core.interfaces import Trigger
from .cron import CronError, CronExpression
from .models import WorkflowValidationError

MAX_WATCHED_FILES = 5000


class BaseTrigger(Trigger):
    kind = ""
    scheduled = False  # has a next_run time
    polling = False    # needs poll() on each tick

    def describe(self, config: dict) -> str:
        return self.kind

    def validate(self, config: dict) -> None:
        return None

    def next_run(self, config: dict, after: float, last_run: float | None) -> float | None:
        return None

    def poll(self, config: dict, state: dict, context: "TriggerContext") -> Any | None:
        return None


class TriggerContext:
    """What triggers may know about the host: allowed roots for file watching."""

    def __init__(self, allowed_roots: list[Path]) -> None:
        self.allowed_roots = [Path(p).expanduser().resolve() for p in allowed_roots]

    def check_path(self, path: str) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            if not self.allowed_roots:
                raise WorkflowValidationError("relative watch path without an allowed root")
            p = self.allowed_roots[0] / p
        r = p.resolve()
        if not any(r == root or root in r.parents for root in self.allowed_roots):
            raise WorkflowValidationError(f"watch path {path!r} is outside the allowed folders")
        return r


class CronTrigger(BaseTrigger):
    kind = "cron"
    scheduled = True

    def validate(self, config: dict) -> None:
        try:
            CronExpression.parse(config.get("expression", ""))
        except CronError as exc:
            raise WorkflowValidationError(str(exc)) from exc

    def describe(self, config: dict) -> str:
        return f"cron {config.get('expression')}"

    def next_run(self, config: dict, after: float, last_run: float | None) -> float | None:
        expr = CronExpression.parse(config["expression"])
        return expr.next_fire(datetime.fromtimestamp(after)).timestamp()


def _interval_seconds(config: dict) -> float:
    total = 0.0
    for key, mult in (("seconds", 1), ("minutes", 60), ("hours", 3600), ("days", 86400)):
        if config.get(key) is not None:
            try:
                total += float(config[key]) * mult
            except (TypeError, ValueError) as exc:
                raise WorkflowValidationError(f"interval {key} must be a number") from exc
    return total


class IntervalTrigger(BaseTrigger):
    kind = "interval"
    scheduled = True
    MIN_SECONDS = 0.05

    def validate(self, config: dict) -> None:
        if _interval_seconds(config) < self.MIN_SECONDS:
            raise WorkflowValidationError("interval needs seconds/minutes/hours/days > 0")

    def describe(self, config: dict) -> str:
        return f"every {_interval_seconds(config):g}s"

    def next_run(self, config: dict, after: float, last_run: float | None) -> float | None:
        return after + _interval_seconds(config)


def _parse_at(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError as exc:
            raise WorkflowValidationError(f"invalid 'at' time {value!r}") from exc
    raise WorkflowValidationError("'at' must be a unix timestamp or ISO-8601 string")


class OnceTrigger(BaseTrigger):
    kind = "once"
    scheduled = True

    def validate(self, config: dict) -> None:
        _parse_at(config.get("at"))

    def describe(self, config: dict) -> str:
        return f"once at {config.get('at')}"

    def next_run(self, config: dict, after: float, last_run: float | None) -> float | None:
        at = _parse_at(config["at"])
        if last_run is not None and last_run >= at:
            return None
        return at


class FileTrigger(BaseTrigger):
    """Polls modification times under a watched folder; fires with the list of changed files."""

    kind = "file"
    polling = True

    def validate(self, config: dict) -> None:
        if not isinstance(config.get("path"), str) or not config["path"]:
            raise WorkflowValidationError("file trigger needs a 'path'")
        if config.get("pattern") is not None and not isinstance(config["pattern"], str):
            raise WorkflowValidationError("pattern must be a string")

    def describe(self, config: dict) -> str:
        return f"files changed in {config.get('path')}"

    @staticmethod
    def snapshot(root: Path, pattern: str | None, recursive: bool) -> dict[str, float]:
        snap: dict[str, float] = {}
        if not root.exists():
            return snap
        if root.is_file():
            return {str(root): root.stat().st_mtime}
        it = root.rglob("*") if recursive else root.iterdir()
        for p in it:
            try:
                if not p.is_file() or (pattern and not fnmatch.fnmatch(p.name, pattern)):
                    continue
                snap[str(p.relative_to(root))] = p.stat().st_mtime
            except OSError:
                continue
            if len(snap) >= MAX_WATCHED_FILES:
                break
        return snap

    def poll(self, config: dict, state: dict, context: TriggerContext) -> Any | None:
        raw = config.get("poll_seconds")
        interval = 2.0 if raw is None else max(float(raw), 0.0)
        now = time.time()
        if now - float(state.get("last_poll", 0)) < interval:
            return None
        state["last_poll"] = now
        root = context.check_path(config["path"])
        snap = self.snapshot(root, config.get("pattern"), bool(config.get("recursive", True)))
        previous = state.get("mtimes")
        state["mtimes"] = snap
        if previous is None:  # first poll establishes the baseline
            return None
        changed = sorted(k for k, v in snap.items() if previous.get(k) != v)
        deleted = sorted(k for k in previous if k not in snap)
        if not changed and not deleted:
            return None
        return {"path": str(root), "changed": changed, "deleted": deleted, "detected_at": now}


class WebhookTrigger(BaseTrigger):
    kind = "webhook"

    def validate(self, config: dict) -> None:
        tok = config.get("token")
        if tok is not None and not isinstance(tok, str):
            raise WorkflowValidationError("webhook token must be a string")

    def describe(self, config: dict) -> str:
        return "POST /api/webhooks/{workflow_id}"


class ManualTrigger(BaseTrigger):
    kind = "manual"

    def describe(self, config: dict) -> str:
        return "manual"


TRIGGERS: dict[str, BaseTrigger] = {}


def register_trigger(trigger: BaseTrigger) -> None:
    TRIGGERS[trigger.kind] = trigger


def get_trigger(kind: str) -> BaseTrigger:
    trig = TRIGGERS.get(kind)
    if trig is None:
        raise WorkflowValidationError(f"unknown trigger kind {kind!r}; expected one of {sorted(TRIGGERS)}")
    return trig


for _t in (CronTrigger(), IntervalTrigger(), OnceTrigger(), FileTrigger(), WebhookTrigger(), ManualTrigger()):
    register_trigger(_t)

