"""Workflow runner: sequential step executor with templating and a StepAction registry (OCP).

Templating (any string in a step config): ``{{steps.<id>.output}}`` (``.field`` paths allowed into JSON
outputs), ``{{steps.<id>.status}}``, ``{{trigger.payload}}`` (+ paths), ``{{trigger.kind}}``, ``{{now}}``,
``{{workflow.id}}``, ``{{workflow.name}}``, ``{{run.id}}``. Unknown placeholders (e.g. ``{{secret:X}}``) are left
untouched so plugins can resolve them.

Condition expressions are parsed by a tiny recursive-descent evaluator (never ``eval``):
``==  !=  >  <  >=  <=  contains``, ``and / or / not``, parentheses, quoted strings, numbers, true/false and
``{{...}}`` placeholders as operands.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from ..core.interfaces import ChatMessage, GenerationParams, StepAction, ToolContext
from .models import Run, StepRun, Workflow

log = logging.getLogger("tt.automation")

PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
_MISSING = object()


def automation_priority() -> Any:
    try:
        from ..core.inference_queue import Priority

        return Priority.AUTOMATION
    except Exception:  # noqa: BLE001 — core may not be importable in isolation
        return 3


class StepFailed(Exception):
    pass


# ============================================================================== templating
def _walk(value: Any, path: list[str]) -> Any:
    for key in path:
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                return _MISSING
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.lstrip("-").isdigit() and -len(value) <= int(key) < len(value):
            value = value[int(key)]
        else:
            return _MISSING
    return value


def resolve_ref(expr: str, state: dict) -> Any:
    expr = expr.strip()
    if expr == "now":
        return datetime.now().isoformat(timespec="seconds")
    if expr == "now.ts":
        return time.time()
    parts = expr.split(".")
    root = parts[0]
    if root == "steps" and len(parts) >= 3:
        step = state.get("steps", {}).get(parts[1])
        if step is None:
            return _MISSING
        return _walk(step, parts[2:])
    if root in ("trigger", "workflow", "run", "vars") and len(parts) >= 2:
        return _walk(state.get(root, {}), parts[1:])
    return _MISSING


def to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return json.dumps(value, default=str, ensure_ascii=False)


def render(template: Any, state: dict) -> Any:
    """Render placeholders in strings (recursively through dicts/lists)."""
    if isinstance(template, str):
        def repl(m: re.Match) -> str:
            val = resolve_ref(m.group(1), state)
            return m.group(0) if val is _MISSING else to_text(val)

        return PLACEHOLDER.sub(repl, template)
    if isinstance(template, dict):
        return {k: render(v, state) for k, v in template.items()}
    if isinstance(template, list):
        return [render(v, state) for v in template]
    return template


# ============================================================================== condition evaluator
_TOKEN = re.compile(r"""\s*(?:(\{\{.*?\}\})|("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|(==|!=|>=|<=|>|<|\(|\))|([^\s()<>=!]+|!))""")
_KEYWORDS = {"and", "or", "not", "contains"}
_COMPARATORS = {"==", "!=", ">", "<", ">=", "<=", "contains"}


class ConditionError(ValueError):
    pass


def _tokenize(expr: str) -> list[tuple[str, Any]]:
    tokens: list[tuple[str, Any]] = []
    pos = 0
    expr = expr.strip()
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m or m.end() == pos:
            raise ConditionError(f"cannot parse condition near {expr[pos:pos + 20]!r}")
        pos = m.end()
        ph, quoted, op, word = m.groups()
        if ph is not None:
            tokens.append(("val", ("ref", ph[2:-2])))
        elif quoted is not None:
            body = quoted[1:-1]
            tokens.append(("val", ("lit", re.sub(r"\\(.)", r"\1", body))))
        elif op is not None:
            tokens.append(("op", op))
        elif word is not None:
            low = word.lower()
            if low in _KEYWORDS:
                tokens.append(("op", low))
            elif word == "!":
                raise ConditionError("use 'not' instead of '!'")
            elif low in ("true", "false"):
                tokens.append(("val", ("lit", low == "true")))
            elif low in ("null", "none"):
                tokens.append(("val", ("lit", None)))
            else:
                try:
                    tokens.append(("val", ("lit", float(word) if any(c in word for c in ".eE") else int(word))))
                except ValueError:
                    tokens.append(("val", ("lit", word)))
    return tokens


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        try:
            return float(v.strip())
        except ValueError:
            return None
    return None


def _truthy(v: Any) -> bool:
    if isinstance(v, str):
        return v.strip().lower() not in ("", "false", "0", "no", "null", "none")
    return bool(v)


def _compare(a: Any, op: str, b: Any) -> bool:
    if op == "contains":
        if isinstance(a, dict):
            return to_text(b) in a
        if isinstance(a, list):
            return any(to_text(x) == to_text(b) for x in a)
        return to_text(b) in to_text(a)
    na, nb = _num(a), _num(b)
    if op in ("==", "!="):
        if na is not None and nb is not None:
            eq = na == nb
        elif isinstance(a, bool) or isinstance(b, bool):
            eq = to_text(a).strip().lower() == to_text(b).strip().lower()
        else:
            eq = to_text(a).strip() == to_text(b).strip()
        return eq if op == "==" else not eq
    if na is not None and nb is not None:
        x, y = na, nb
    else:
        x, y = to_text(a), to_text(b)  # type: ignore[assignment]
    return {">": x > y, "<": x < y, ">=": x >= y, "<=": x <= y}[op]


class _Parser:
    def __init__(self, tokens: list[tuple[str, Any]], state: dict) -> None:
        self.t = tokens
        self.i = 0
        self.state = state

    def peek(self) -> tuple[str, Any] | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self) -> tuple[str, Any]:
        tok = self.peek()
        if tok is None:
            raise ConditionError("unexpected end of condition")
        self.i += 1
        return tok

    def parse(self) -> bool:
        if not self.t:
            raise ConditionError("empty condition")
        val = self.or_expr()
        if self.peek() is not None:
            raise ConditionError(f"unexpected token {self.peek()[1]!r}")
        return _truthy(val)

    def or_expr(self) -> Any:
        left = self.and_expr()
        while self.peek() == ("op", "or"):
            self.take()
            right = self.and_expr()
            left = _truthy(left) or _truthy(right)
        return left

    def and_expr(self) -> Any:
        left = self.not_expr()
        while self.peek() == ("op", "and"):
            self.take()
            right = self.not_expr()
            left = _truthy(left) and _truthy(right)
        return left

    def not_expr(self) -> Any:
        if self.peek() == ("op", "not"):
            self.take()
            return not _truthy(self.not_expr())
        return self.comparison()

    def comparison(self) -> Any:
        left = self.atom()
        tok = self.peek()
        if tok and tok[0] == "op" and tok[1] in _COMPARATORS:
            self.take()
            right = self.atom()
            return _compare(left, tok[1], right)
        return left

    def atom(self) -> Any:
        kind, val = self.take()
        if kind == "op" and val == "(":
            inner = self.or_expr()
            if self.take() != ("op", ")"):
                raise ConditionError("missing ')'")
            return inner
        if kind != "val":
            raise ConditionError(f"unexpected operator {val!r}")
        tag, payload = val
        if tag == "ref":
            res = resolve_ref(payload, self.state)
            return None if res is _MISSING else res
        return payload


def evaluate_condition(expression: str, state: dict) -> bool:
    if not isinstance(expression, str):
        raise ConditionError("expression must be a string")
    return _Parser(_tokenize(expression), state).parse()


# ============================================================================== step actions
@dataclass
class StepOutcome:
    output: Any = None
    input: Any = None
    tokens: int = 0
    control: str | None = None  # None | "stop" | "skip_next"


@dataclass
class RunDeps:
    container: Any
    workflow: Workflow
    run: Run
    workspace: Path
    cancel: asyncio.Event


def _extract_json(text: str) -> Any:
    s = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", s, re.DOTALL)
    if fence:
        s = fence.group(1).strip()
    try:
        return json.loads(s)
    except ValueError:
        start = min([i for i in (s.find("{"), s.find("[")) if i >= 0], default=-1)
        if start >= 0:
            end = max(s.rfind("}"), s.rfind("]"))
            if end > start:
                try:
                    return json.loads(s[start:end + 1])
                except ValueError:
                    pass
    raise StepFailed("model output is not valid JSON")


class LlmAction(StepAction):
    kind = "llm"

    async def run(self, step: dict, state: dict, deps: RunDeps) -> StepOutcome:
        cfg = render(step.get("config") or {}, state)
        chat = getattr(deps.container, "chat_service", None)
        if chat is None:
            raise StepFailed("chat service unavailable (is a model loaded?)")
        prompt = to_text(cfg.get("prompt"))
        if not prompt:
            raise StepFailed("llm step needs a prompt")
        system = to_text(cfg.get("system") or "")
        schema = cfg.get("json_schema")
        if schema:
            schema_text = schema if isinstance(schema, str) else json.dumps(schema)
            system = (system + "\n\n" if system else "") + (
                "Respond ONLY with a single JSON value (no prose, no code fences) matching this JSON schema:\n"
                + schema_text)
        messages = ([ChatMessage(role="system", content=system)] if system else []) + [
            ChatMessage(role="user", content=prompt)]
        params = GenerationParams(max_tokens=int(cfg.get("max_tokens") or 1024),
                                  temperature=float(cfg.get("temperature") or 0.0),
                                  top_p=float(cfg.get("top_p") or 1.0),
                                  # Background steps answer directly by default: a reasoning model can
                                  # otherwise spend the whole token budget inside <think> and output nothing.
                                  thinking=bool(cfg.get("thinking", False)))
        result = await chat.complete(messages, params, automation_priority(), tools=None, cancel=deps.cancel)
        content = getattr(result, "content", None)
        if content is None:
            content = getattr(result, "text", "") or ""
        metrics = getattr(result, "metrics", None)
        tokens = int(getattr(metrics, "tokens_generated", 0) or 0) + int(getattr(metrics, "prompt_tokens", 0) or 0)
        output: Any = content.strip()
        if schema:
            output = _extract_json(content)
        return StepOutcome(output=output, input={"system": system or None, "prompt": prompt}, tokens=tokens)


class ToolAction(StepAction):
    kind = "tool"

    async def run(self, step: dict, state: dict, deps: RunDeps) -> StepOutcome:
        cfg = step.get("config") or {}
        tool = render(cfg.get("tool"), state)
        args = render(cfg.get("arguments") or {}, state)
        if not tool:
            raise StepFailed("tool step needs a tool name")
        if not isinstance(args, dict):
            raise StepFailed("tool arguments must be an object")
        plugins = getattr(deps.container, "plugins", None)
        if plugins is None:
            raise StepFailed("plugin registry unavailable")
        ctx = ToolContext(workspace=str(deps.workspace), caller="automation")
        result = await plugins.execute(tool, args, ctx, on_event=None,
                                       approval_timeout=float(cfg.get("approval_timeout") or 300.0))
        if not result.ok:
            raise StepFailed(f"tool {tool} failed: {result.error}")
        return StepOutcome(output=result.output, input={"tool": tool, "arguments": args})


class ConditionAction(StepAction):
    kind = "condition"

    async def run(self, step: dict, state: dict, deps: RunDeps) -> StepOutcome:
        cfg = step.get("config") or {}
        expr = cfg.get("expression")
        on_false = cfg.get("on_false") or "stop"
        if on_false not in ("stop", "skip_next"):
            raise StepFailed("on_false must be 'stop' or 'skip_next'")
        try:
            ok = evaluate_condition(expr, state)
        except ConditionError as exc:
            raise StepFailed(f"invalid condition: {exc}") from exc
        return StepOutcome(output=ok, input={"expression": expr, "rendered": render(expr, state)},
                           control=None if ok else on_false)


class AgentAction(StepAction):
    kind = "agent"

    async def run(self, step: dict, state: dict, deps: RunDeps) -> StepOutcome:
        cfg = render(step.get("config") or {}, state)
        agents = getattr(deps.container, "agents", None)
        if agents is None or not hasattr(agents, "run_single"):
            raise StepFailed("sub-agent orchestrator unavailable")
        template_id = cfg.get("template_id")
        if not template_id:
            raise StepFailed("agent step needs template_id")
        out = await agents.run_single(template_id, to_text(cfg.get("prompt")), str(deps.workspace))
        return StepOutcome(output=out, input={"template_id": template_id, "prompt": cfg.get("prompt")})


def _notifications_disabled() -> bool:
    return (sys.platform != "darwin" or "PYTEST_CURRENT_TEST" in os.environ
            or os.environ.get("TT_DISABLE_NOTIFICATIONS") == "1")


def _applescript_str(s: str) -> str:
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


class OutputAction(StepAction):
    kind = "output"

    async def run(self, step: dict, state: dict, deps: RunDeps) -> StepOutcome:
        cfg = render(step.get("config") or {}, state)
        action = cfg.get("action")
        content = to_text(cfg.get("content"))
        handler = getattr(self, f"_out_{action}", None)
        if handler is None:
            raise StepFailed(f"unknown output action {action!r} (file|webhook|notify|session)")
        output = await handler(cfg, content, deps)
        return StepOutcome(output=output, input={k: v for k, v in cfg.items() if k != "content"} | {
            "content_preview": content[:500]})

    async def _out_file(self, cfg: dict, content: str, deps: RunDeps) -> Any:
        path = cfg.get("path")
        if not path:
            raise StepFailed("file output needs a path")
        root = Path(getattr(deps.container.settings, "workspace_root")).expanduser().resolve()
        raw = Path(path).expanduser()
        target = (raw if raw.is_absolute() else deps.workspace / raw).resolve()
        if target != root and root not in target.parents:
            raise StepFailed(f"output path escapes workspace_root: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if cfg.get("mode") == "append" else "w"
        with target.open(mode, encoding="utf-8") as fh:
            fh.write(content + ("\n" if mode == "a" and not content.endswith("\n") else ""))
        return {"path": str(target), "bytes": len(content.encode("utf-8")), "mode": mode}

    async def _out_webhook(self, cfg: dict, content: str, deps: RunDeps) -> Any:
        url = cfg.get("url")
        if not url or not str(url).startswith(("http://", "https://")):
            raise StepFailed("webhook output needs an http(s) url")
        body = json.dumps({"workflow_id": deps.workflow.id, "workflow": deps.workflow.name, "run_id": deps.run.id,
                           "content": content}).encode("utf-8")

        def _post() -> dict:
            req = urllib.request.Request(str(url), data=body, method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "User-Agent": "tt-aistudio-automation/1.0"})
            try:
                with urllib.request.urlopen(req, timeout=float(cfg.get("timeout") or 30)) as resp:
                    return {"status": resp.status, "body": resp.read(4000).decode("utf-8", "replace")}
            except urllib.error.HTTPError as exc:
                raise StepFailed(f"webhook returned HTTP {exc.code}") from exc
            except urllib.error.URLError as exc:
                raise StepFailed(f"webhook failed: {exc.reason}") from exc

        return await asyncio.to_thread(_post)

    async def _out_notify(self, cfg: dict, content: str, deps: RunDeps) -> Any:
        title = to_text(cfg.get("title") or f"Tt aiStudio: {deps.workflow.name}")
        if _notifications_disabled():
            return {"skipped": True, "title": title, "message": content[:200]}
        script = f"display notification {_applescript_str(content[:250])} with title {_applescript_str(title[:100])}"
        try:
            proc = await asyncio.create_subprocess_exec("osascript", "-e", script,
                                                        stdout=asyncio.subprocess.DEVNULL,
                                                        stderr=asyncio.subprocess.DEVNULL)
            await asyncio.wait_for(proc.wait(), 10)
            return {"notified": proc.returncode == 0, "title": title}
        except Exception as exc:  # noqa: BLE001 — best effort
            return {"notified": False, "error": str(exc)}

    async def _out_session(self, cfg: dict, content: str, deps: RunDeps) -> Any:
        session_id = cfg.get("session_id")
        repos = getattr(deps.container, "repos", None)
        if not session_id:
            raise StepFailed("session output needs session_id")
        if repos is None or not hasattr(repos, "messages") or not hasattr(repos.messages, "add"):
            raise StepFailed("chat session storage unavailable")
        if hasattr(repos, "sessions") and hasattr(repos.sessions, "get") and repos.sessions.get(session_id) is None:
            raise StepFailed(f"chat session not found: {session_id}")
        msg = repos.messages.add(session_id, "assistant", content)
        return {"session_id": session_id, "message_id": (msg or {}).get("id") if isinstance(msg, dict) else None}


STEP_ACTIONS: dict[str, StepAction] = {}


def register_step_action(action: StepAction) -> None:
    STEP_ACTIONS[action.kind] = action


for _a in (LlmAction(), ToolAction(), ConditionAction(), AgentAction(), OutputAction()):
    register_step_action(_a)


# ============================================================================== runner
class RunControl:
    def __init__(self) -> None:
        self.cancel = asyncio.Event()
        self.resume = asyncio.Event()
        self.resume.set()

    def pause(self) -> None:
        self.resume.clear()

    def unpause(self) -> None:
        self.resume.set()

    def request_cancel(self) -> None:
        self.cancel.set()
        self.resume.set()


class WorkflowRunner:
    def __init__(self, container: Any, repo: Any) -> None:
        self.container = container
        self.repo = repo

    def workspace_for(self, wf: Workflow) -> Path:
        root = Path(getattr(self.container.settings, "workspace_root")).expanduser()
        if wf.workspace:
            p = Path(wf.workspace).expanduser()
            ws = (p if p.is_absolute() else root / p).resolve()
            rr = root.resolve()
            if ws != rr and rr not in ws.parents:
                raise StepFailed(f"workflow workspace must be inside {rr}")
        else:
            ws = (root / "automations" / wf.id).resolve()
        ws.mkdir(parents=True, exist_ok=True)
        return ws

    def _save(self, run: Run) -> None:
        try:
            self.repo.save_run(run)
        except Exception:  # noqa: BLE001
            log.exception("failed to persist run %s", run.id)

    async def execute(self, wf: Workflow, run: Run, control: RunControl | None = None) -> Run:
        control = control or RunControl()
        run.steps = [StepRun(step_id=s.id, name=s.name, kind=s.kind) for s in wf.steps]
        run.status = "running"
        self._save(run)
        state: dict[str, Any] = {
            "steps": {}, "trigger": {"kind": run.trigger, "payload": run.payload},
            "workflow": {"id": wf.id, "name": wf.name}, "run": {"id": run.id},
        }
        try:
            workspace = self.workspace_for(wf)
            deps = RunDeps(container=self.container, workflow=wf, run=run, workspace=workspace,
                           cancel=control.cancel)
            stop = skip_next = False
            for step, sr in zip(wf.steps, run.steps):
                await control.resume.wait()
                if control.cancel.is_set():
                    raise asyncio.CancelledError()
                if stop or skip_next:
                    sr.status = "skipped"
                    skip_next = False
                    continue
                action = STEP_ACTIONS.get(step.kind)
                sr.status, sr.started_at = "running", time.time()
                self._save(run)
                t0 = time.monotonic()
                try:
                    if action is None:
                        raise StepFailed(f"unknown step kind {step.kind!r}")
                    outcome = await action.run(step.to_dict(), state, deps)
                    if not isinstance(outcome, StepOutcome):
                        outcome = StepOutcome(output=outcome)
                except asyncio.CancelledError:
                    sr.status, sr.duration_ms = "cancelled", int((time.monotonic() - t0) * 1000)
                    raise
                except Exception as exc:  # noqa: BLE001
                    sr.status, sr.error = "failed", str(exc) or type(exc).__name__
                    sr.duration_ms = int((time.monotonic() - t0) * 1000)
                    run.status, run.error = "failed", f"step {step.id}: {sr.error}"
                    for rest in run.steps:
                        if rest.status == "pending":
                            rest.status = "skipped"
                    break
                sr.status, sr.output, sr.input = "success", outcome.output, outcome.input
                sr.tokens, sr.duration_ms = int(outcome.tokens or 0), int((time.monotonic() - t0) * 1000)
                state["steps"][step.id] = {"output": outcome.output, "status": "success"}
                if outcome.control == "stop":
                    stop = True
                elif outcome.control == "skip_next":
                    skip_next = True
                self._save(run)
            else:
                run.status = "success"
        except asyncio.CancelledError:
            run.status, run.error = "cancelled", "cancelled by user"
            for rest in run.steps:
                if rest.status in ("pending", "running"):
                    rest.status = "cancelled"
        except Exception as exc:  # noqa: BLE001 — e.g. invalid workspace
            run.status, run.error = "failed", str(exc)
        run.finished_at = time.time()
        self._save(run)
        return run
