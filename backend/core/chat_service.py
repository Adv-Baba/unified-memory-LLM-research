"""ChatService: the ONE LLM entry point for chat, APIs, automations and agents.

All generation flows through the InferenceQueue (single Metal worker) using the EngineManager's provider.
`ToolLoopRunner` adds the multi-round plugin/MCP tool loop on top (used by Chat Studio and Custom APIs).
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Sequence

from .inference_queue import Priority
from .interfaces import ChatMessage, GenerationMetrics, GenerationParams, ToolContext, ToolResult, ToolSpec
from .tool_calls import DisplayFilter, ToolCall, parse_output

log = logging.getLogger("tt.chat")

__all__ = ["ChatService", "CompletionResult", "ToolCall", "RichMessage", "ToolLoopRunner", "Priority"]


@dataclass
class RichMessage(ChatMessage):
    """ChatMessage carrying OpenAI-style tool metadata (rendered natively by the model's chat template)."""

    tool_calls: list[dict] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def as_template_dict(self) -> dict:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        if self.name:
            d["name"] = self.name
        return d


def template_tool_calls(calls: Sequence[ToolCall]) -> list[dict]:
    return [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in calls]


@dataclass
class CompletionResult:
    text: str
    content: str
    reasoning: str | None
    tool_calls: list[ToolCall]
    metrics: GenerationMetrics


def _tool_schemas(tools: Sequence[Any] | None) -> list[dict] | None:
    if not tools:
        return None
    out = []
    for t in tools:
        if isinstance(t, ToolSpec) or hasattr(t, "openai_schema"):
            out.append(t.openai_schema())
        elif isinstance(t, dict):
            out.append(t if "function" in t else {"type": "function", "function": t})
    return out or None


class ChatService:
    def __init__(self, container: Any):
        self.c = container
        self._last_metrics = GenerationMetrics()

    # ----------------------------------------------------------------- helpers
    def provider(self):
        return self.c.engine_manager.require()

    def count_tokens(self, text: str) -> int:
        p = self.c.engine_manager.current() if self.c.engine_manager else None
        if p is not None:
            try:
                return int(p.count_tokens(text))
            except Exception:  # noqa: BLE001
                pass
        return (len(text) + 3) // 4 if text else 0

    def context_max(self) -> int:
        p = self.c.engine_manager.current() if self.c.engine_manager else None
        return int(getattr(p, "context_length", 0) or self.c.settings.default_context_length)

    def count_messages(self, messages: Sequence[ChatMessage]) -> int:
        return sum(self.count_tokens(m.content or "") + 4 for m in messages)

    def last_metrics(self) -> GenerationMetrics:
        return self._last_metrics

    # ----------------------------------------------------------------- generation
    async def stream(self, messages: Sequence[ChatMessage], params: GenerationParams, priority: Priority,
                     tools: Sequence[Any] | None = None, cancel: asyncio.Event | None = None,
                     _holder: dict | None = None) -> AsyncIterator[str]:
        """Raw text chunks from the loaded model (scheduled on the inference queue)."""
        provider = self.provider()
        schemas = _tool_schemas(tools)
        holder = _holder if _holder is not None else {}
        msgs = list(messages)

        def run():
            gen = provider.stream_chat(msgs, params, schemas)
            try:
                yield from gen
            finally:
                gen.close()
                holder["metrics"] = provider.last_metrics()

        try:
            async for chunk in self.c.queue.stream(priority, run, cancel=cancel):
                yield chunk
        finally:
            m = holder.get("metrics")
            if m is None:
                m = GenerationMetrics(finish_reason="cancelled")
                holder["metrics"] = m
            self._last_metrics = m
            if self.c.resources is not None:
                self.c.resources.record(m)

    async def stream_completion(self, prompt: str, params: GenerationParams, priority: Priority,
                                cancel: asyncio.Event | None = None,
                                _holder: dict | None = None) -> AsyncIterator[str]:
        """Raw prompt completion (no chat template). Falls back to a single user turn if unsupported."""
        provider = self.provider()
        holder = _holder if _holder is not None else {}
        if not hasattr(provider, "stream_completion"):
            async for chunk in self.stream([ChatMessage(role="user", content=prompt)], params, priority,
                                           cancel=cancel, _holder=holder):
                yield chunk
            return

        def run():
            gen = provider.stream_completion(prompt, params)
            try:
                yield from gen
            finally:
                gen.close()
                holder["metrics"] = provider.last_metrics()

        try:
            async for chunk in self.c.queue.stream(priority, run, cancel=cancel):
                yield chunk
        finally:
            m = holder.setdefault("metrics", GenerationMetrics(finish_reason="cancelled"))
            self._last_metrics = m
            if self.c.resources is not None:
                self.c.resources.record(m)

    async def complete(self, messages: Sequence[ChatMessage], params: GenerationParams, priority: Priority,
                       tools: Sequence[Any] | None = None, cancel: asyncio.Event | None = None) -> CompletionResult:
        holder: dict = {}
        parts: list[str] = []
        async for chunk in self.stream(messages, params, priority, tools=tools, cancel=cancel, _holder=holder):
            parts.append(chunk)
        text = "".join(parts)
        content, reasoning, calls = parse_output(text)
        metrics = holder.get("metrics") or GenerationMetrics()
        if cancel is not None and cancel.is_set():
            metrics.finish_reason = "cancelled"
        elif calls:
            metrics.finish_reason = "tool_calls"
        return CompletionResult(text=text, content=content, reasoning=reasoning, tool_calls=calls,
                                metrics=metrics)


class ToolLoopRunner:
    """Generate → parse `<tool_call>` → execute via PluginRegistry (with approval events) → feed back. ≤ N rounds."""

    def __init__(self, chat_service: ChatService, plugins: Any, max_rounds: int = 5):
        self.chat = chat_service
        self.plugins = plugins
        self.max_rounds = max_rounds

    async def _execute(self, call: ToolCall, context: ToolContext) -> AsyncIterator[dict]:
        """Yields approval events while the tool runs, then a final {"type": "_result", "result": ToolResult}."""
        if self.plugins is None:
            yield {"type": "_result", "result": ToolResult(ok=False, output=None, error="plugins unavailable")}
            return
        events: asyncio.Queue = asyncio.Queue()

        async def on_event(ev: dict) -> None:
            await events.put(ev)

        task = asyncio.create_task(self.plugins.execute(call.name, call.arguments, context, on_event=on_event))
        try:
            while True:
                getter = asyncio.create_task(events.get())
                done, _ = await asyncio.wait({task, getter}, return_when=asyncio.FIRST_COMPLETED)
                if getter in done:
                    yield getter.result()
                    continue
                getter.cancel()
                while not events.empty():
                    yield events.get_nowait()
                break
            try:
                result = task.result()
            except Exception as e:  # noqa: BLE001
                result = ToolResult(ok=False, output=None, error=str(e))
            if not isinstance(result, ToolResult):
                result = ToolResult(ok=True, output=result)
            yield {"type": "_result", "result": result}
        finally:
            if not task.done():
                task.cancel()

    async def run(self, messages: list[ChatMessage], params: GenerationParams, priority: Priority,
                  tools: list[ToolSpec] | None, context: ToolContext,
                  cancel: asyncio.Event | None = None) -> AsyncIterator[dict]:
        msgs = list(messages)
        executed: list[dict] = []
        reasoning_parts: list[str] = []
        total_generated = 0
        metrics = GenerationMetrics()
        content = ""
        raw_all: list[str] = []
        for round_idx in range(self.max_rounds + 1):
            allow_tools = bool(tools) and round_idx < self.max_rounds
            holder: dict = {}
            display = DisplayFilter()
            parts: list[str] = []
            async for chunk in self.chat.stream(msgs, params, priority, tools=tools if allow_tools else None,
                                                cancel=cancel, _holder=holder):
                parts.append(chunk)
                shown = display.feed(chunk)
                if shown:
                    yield {"type": "token", "text": shown}
            tail = display.flush()
            if tail:
                yield {"type": "token", "text": tail}
            text = "".join(parts)
            raw_all.append(text)
            content, reasoning, calls = parse_output(text)
            if reasoning:
                reasoning_parts.append(reasoning)
            metrics = holder.get("metrics") or GenerationMetrics()
            total_generated += metrics.tokens_generated
            if cancel is not None and cancel.is_set():
                metrics.finish_reason = "cancelled"
                break
            if not calls or not allow_tools:
                break
            msgs.append(RichMessage(role="assistant", content=content, tool_calls=template_tool_calls(calls)))
            for call in calls:
                yield {"type": "tool_call", "call_id": call.id, "name": call.name, "arguments": call.arguments}
                result = ToolResult(ok=False, output=None, error="not executed")
                async for ev in self._execute(call, context):
                    if ev.get("type") == "_result":
                        result = ev["result"]
                    else:
                        yield ev
                rd = result.as_dict()
                yield {"type": "tool_result", "call_id": call.id, "name": call.name, "result": rd}
                executed.append({**call.as_dict(), "result": rd})
                msgs.append(RichMessage(role="tool", content=json.dumps(rd, ensure_ascii=False, default=str),
                                        tool_call_id=call.id, name=call.name))
                if cancel is not None and cancel.is_set():
                    break
        metrics.tokens_generated = total_generated
        yield {"type": "final", "content": content, "reasoning": "\n\n".join(reasoning_parts) or None,
               "tool_calls": executed, "metrics": metrics, "text": "".join(raw_all)}
