"""Single-Slab Multi-Agent Multiplexer.

Many sub-agents share ONE warm engine (zero extra model RAM). Each agent owns an isolated `AgentContext`
(system prompt, history, tool allowlist, step budget). LLM calls are serialized through `chat_service`
at `Priority.AGENT`; when the active agent changes, transient engine state is reset (never a reload).
"""

from __future__ import annotations

import asyncio
import json
import logging
import posixpath
from typing import Any, Awaitable, Callable

from ..core.interfaces import ChatMessage, GenerationParams, ToolContext, ToolResult, ToolSpec
from .models import AgentContext, TurnResult
from .workspace import FallbackToolset, Workspace

log = logging.getLogger(__name__)

Emit = Callable[..., Awaitable[Any]]          # await emit(type, **data)
Checkpoint = Callable[[], Awaitable[None]]    # await checkpoint()  (pause gate / raises on stop)

MAX_ROUNDS_PER_TURN = 10
MAX_HISTORY_CHARS = 60_000  # ~15K tokens; keeps each agent well inside the 32K context
MAX_TOOL_RESULT_CHARS = 8_000


def agent_priority() -> Any:
    try:
        from ..core.inference_queue import Priority  # lazy: core may not exist in isolated tests

        return Priority.AGENT
    except Exception:  # pragma: no cover - fallback when core is absent
        return 2


def _truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit // 2] + "\n...[truncated]...\n" + text[-limit // 2:]


# Plugins whose tools act only inside the project workspace (paths are confined, commands run in the
# workspace sandbox). A trusted project auto-allows these; network/database/MCP tools keep their policy.
WORKSPACE_PLUGINS = frozenset({"filesystem", "terminal", "git", "agent-fallback"})
WRITE_TOOLS = frozenset({"write_file", "edit_file"})


def normalize_path(path: str) -> str:
    """Workspace-relative POSIX form used for ownership checks ('' for the root or paths that escape it)."""
    p = str(path or "").strip().replace("\\", "/")
    trailing = p.endswith("/")
    p = posixpath.normpath(p.lstrip("/")) if p else ""
    if p in (".", "") or p.startswith(".."):
        return ""
    return p + "/" if trailing else p


def owner_of(path: str, owned: dict[str, str]) -> str | None:
    """Owner label when `path` is owned by another task (exact file, or inside an owned 'dir/')."""
    p = normalize_path(path).rstrip("/")
    if not p or not owned:
        return None
    for key, label in owned.items():
        k = normalize_path(key)
        if not k:
            continue
        if k.endswith("/") and (p + "/").startswith(k):
            return label
        if p == k:
            return label
    return None


def is_command_tool(name: str, arguments: dict[str, Any]) -> bool:
    lname = name.lower()
    return "command" in (arguments or {}) and any(k in lname for k in ("run", "exec", "shell", "terminal", "command"))


def extract_terminal(result: ToolResult) -> tuple[str, int]:
    out = result.output
    if isinstance(out, dict):
        text = out.get("output")
        if text is None:
            text = (out.get("stdout") or "") + (out.get("stderr") or "")
        code = out.get("exit_code", out.get("returncode", 0 if result.ok else 1))
        try:
            code = int(code)
        except (TypeError, ValueError):
            code = 0 if result.ok else 1
        return str(text or result.error or ""), code
    return str(out if out is not None else (result.error or "")), 0 if result.ok else 1


class ToolGateway:
    """Adapter: PluginRegistry when wired (policy/approvals enforced there), else the confined fallback toolset."""

    def __init__(self, plugins: Any | None, fallback: FallbackToolset | None = None) -> None:
        self.plugins = plugins
        self.fallback = fallback or FallbackToolset()

    def list_tools(self, allowed: list[str]) -> list[ToolSpec]:
        if not allowed:
            return []
        if self.plugins is not None:
            try:
                return list(self.plugins.list_tools(allowed))
            except Exception:
                log.exception("plugins.list_tools failed")
                return []
        return self.fallback.list_tools(allowed)

    def plugin_of(self, name: str) -> str | None:
        if self.plugins is None:
            return "agent-fallback"
        resolve = getattr(self.plugins, "resolve_tool", None)
        ref = resolve(name) if callable(resolve) else None
        return getattr(ref, "plugin_id", None)

    async def execute(self, name: str, arguments: dict[str, Any], workspace: str,
                      on_event: Callable[[dict], Awaitable[None]] | None = None, *,
                      trusted: bool = False) -> ToolResult:
        if self.plugins is not None:
            ctx = ToolContext(workspace=workspace, caller="agent")
            kwargs: dict[str, Any] = {"on_event": on_event}
            if trusted and self.plugin_of(name) in WORKSPACE_PLUGINS:
                kwargs["pre_approved"] = True  # "disabled" still wins inside the registry
            try:
                return await self.plugins.execute(name, arguments, ctx, **kwargs)
            except Exception as exc:
                return ToolResult(False, None, f"{type(exc).__name__}: {exc}")
        return await self.fallback.execute(name, arguments, workspace)


class Multiplexer:
    def __init__(self, container: Any, gateway: ToolGateway, max_rounds_per_turn: int = MAX_ROUNDS_PER_TURN) -> None:
        self.container = container
        self.gateway = gateway
        self.max_rounds_per_turn = max_rounds_per_turn
        self._lock = asyncio.Lock()
        self._active_agent: str | None = None
        self.switches = 0

    # ------------------------------------------------------------ engine slab
    async def _activate(self, ctx: AgentContext) -> None:
        """Called with the lock held. Resets transient engine state when switching agents (never reloads)."""
        if self._active_agent == ctx.agent_id:
            return
        if self._active_agent is not None:
            self.switches += 1
            await self._reset_transient()
        self._active_agent = ctx.agent_id

    async def _reset_transient(self) -> None:
        em = getattr(self.container, "engine_manager", None)
        try:
            provider = em.current() if em is not None and hasattr(em, "current") else None
        except Exception:
            provider = None
        if provider is None:
            return
        fn = getattr(provider, "reset_transient", None) or getattr(provider, "reset_context_warmth", None)
        if not callable(fn):
            return
        queue = getattr(self.container, "queue", None)
        try:
            if queue is not None and hasattr(queue, "run"):
                await queue.run(agent_priority(), fn)  # keep Metal work on the single inference worker
            else:
                fn()
        except Exception:
            log.warning("transient reset failed", exc_info=True)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _trimmed(history: list[dict[str, str]]) -> list[dict[str, str]]:
        total, out = 0, []
        for msg in reversed(history):
            total += len(msg.get("content", ""))
            if total > MAX_HISTORY_CHARS and out:
                break
            out.append(msg)
        out.reverse()
        while out and out[0]["role"] == "tool":  # never start with an orphaned tool result
            out.pop(0)
        if len(out) < len(history):
            out.insert(0, {"role": "user", "content": "[Earlier conversation truncated to fit the context window.]"})
        return out

    def build_messages(self, ctx: AgentContext) -> list[ChatMessage]:
        msgs = [ChatMessage(role="system", content=ctx.system_prompt)]
        msgs += [ChatMessage(role=m["role"], content=m["content"]) for m in self._trimmed(ctx.history)]
        return msgs

    @staticmethod
    def drain_guidance(ctx: AgentContext) -> list[str]:
        items, ctx.pending_guidance = list(ctx.pending_guidance), []
        for g in items:
            ctx.history.append({"role": "user", "content": f"[Guidance from the human operator]\n{g}"})
        return items

    async def _complete(self, ctx: AgentContext, tools: list[ToolSpec], cancel: asyncio.Event | None) -> Any:
        chat = getattr(self.container, "chat_service", None)
        if chat is None:
            raise RuntimeError("chat_service is not available (no model loaded?)")
        params = GenerationParams(max_tokens=ctx.max_tokens, temperature=ctx.temperature, thinking=ctx.thinking)
        async with self._lock:
            await self._activate(ctx)
            kwargs: dict[str, Any] = {"tools": tools or None}
            if cancel is not None:
                kwargs["cancel"] = cancel
            return await chat.complete(self.build_messages(ctx), params, agent_priority(), **kwargs)

    # ------------------------------------------------------------ turn
    @staticmethod
    def ownership_violation(ctx: AgentContext, name: str, args: dict[str, Any]) -> ToolResult | None:
        if name not in WRITE_TOOLS or not ctx.owned_elsewhere:
            return None
        path = str(args.get("path") or "")
        owner = owner_of(path, ctx.owned_elsewhere)
        if owner is None:
            return None
        return ToolResult(False, None, f"'{normalize_path(path)}' is owned by {owner}. Do not write it; "
                                       "finish your own task's files and mention what that task needs instead.")

    async def run_turn(self, ctx: AgentContext, user_message: str, emit: Emit | None = None, *,
                       cancel: asyncio.Event | None = None, checkpoint: Checkpoint | None = None,
                       trusted: bool = False) -> TurnResult:
        async def _emit(type_: str, **data: Any) -> None:
            if emit is not None:
                await emit(type_, **data)

        self.drain_guidance(ctx)
        ctx.history.append({"role": "user", "content": user_message})
        tools = self.gateway.list_tools(ctx.allowed_tools)
        result = TurnResult(content="")
        rounds = min(self.max_rounds_per_turn, ctx.steps_remaining)
        if rounds <= 0:
            result.budget_exhausted = True
            result.content = "Step budget exhausted."
            return result
        ws = Workspace(ctx.workspace)

        for round_idx in range(rounds):
            if checkpoint is not None:
                await checkpoint()
            if self.drain_guidance(ctx):
                pass  # guidance injected mid-turn lands before the next LLM call
            comp = await self._complete(ctx, tools, cancel)
            ctx.steps_used += 1
            result.steps += 1
            metrics = getattr(comp, "metrics", None)
            toks = int(getattr(metrics, "tokens_generated", 0) or 0) + int(getattr(metrics, "prompt_tokens", 0) or 0)
            ctx.tokens_used += toks
            result.tokens += toks
            content = (getattr(comp, "content", None) or "").strip()
            calls = list(getattr(comp, "tool_calls", None) or [])
            result.raw = getattr(comp, "text", "") or content
            result.content = content

            assistant_text = content
            for c in calls:
                assistant_text += ("\n" if assistant_text else "") + "<tool_call>\n" + json.dumps(
                    {"name": c.name, "arguments": c.arguments if isinstance(c.arguments, dict) else {}},
                    ensure_ascii=False) + "\n</tool_call>"
            ctx.history.append({"role": "assistant", "content": assistant_text})
            if content:
                await _emit("agent_message", agent=ctx.name, agent_id=ctx.agent_id, content=content)
            if not calls:
                return result
            if not tools:
                ctx.history.append({"role": "user", "content": "You have no tools available. Answer directly."})
                continue

            for call in calls:
                args = call.arguments if isinstance(call.arguments, dict) else {}
                await _emit("tool_call", agent=ctx.name, agent_id=ctx.agent_id, name=call.name, arguments=args,
                            call_id=getattr(call, "id", ""))

                async def _on_event(ev: dict, _name: str = call.name) -> None:
                    if ev.get("type") == "approval_required":
                        data = {k: v for k, v in ev.items() if k != "type"}
                        data.setdefault("name", _name)
                        await _emit("approval_required", agent=ctx.name, agent_id=ctx.agent_id, **data)

                before = ws.snapshot()
                tr = self.ownership_violation(ctx, call.name, args) or await self.gateway.execute(
                    call.name, args, ctx.workspace, on_event=_on_event, trusted=trusted)
                changed = Workspace.changed(before, ws.snapshot())
                tr_dict = tr.as_dict()
                result.tool_calls.append({"name": call.name, "arguments": args, "result": tr_dict})
                await _emit("tool_result", agent=ctx.name, agent_id=ctx.agent_id, name=call.name, result=tr_dict,
                            call_id=getattr(call, "id", ""))
                if is_command_tool(call.name, args):
                    output, code = extract_terminal(tr)
                    term = {"command": str(args.get("command")), "output": output, "exit_code": code}
                    result.terminal.append(term)
                    await _emit("terminal", agent=ctx.name, agent_id=ctx.agent_id, **term)
                for path in changed:
                    if path not in result.files_changed:
                        result.files_changed.append(path)
                    await _emit("file_changed", agent=ctx.name, agent_id=ctx.agent_id, path=path)
                ctx.history.append({"role": "tool", "content": _truncate(
                    json.dumps(tr_dict, ensure_ascii=False, default=str), MAX_TOOL_RESULT_CHARS)})

            if round_idx == rounds - 1:
                result.budget_exhausted = ctx.steps_remaining <= 0
        return result
