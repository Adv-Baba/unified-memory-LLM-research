"""Parsing of model output: `<think>` reasoning, Qwen `<tool_call>` blocks (JSON or XML-parameter form).

Supported tool-call bodies (malformed JSON is tolerated):
    <tool_call>\n{"name": "x", "arguments": {...}}\n</tool_call>
    <tool_call>\n<function=x>\n<parameter=a>\nvalue\n</parameter>\n</function>\n</tool_call>
"""

from __future__ import annotations

import ast
import json
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"

_TOOL_BLOCK_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FUNC_RE = re.compile(r"<function=([^>\s]+)\s*>(.*?)(?:</function>|$)", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>\n?(.*?)\n?(?:</parameter>|(?=<parameter=)|$)", re.S)
_NAME_RE = re.compile(r"""["']name["']\s*:\s*["']([^"']+)["']""")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}

    def openai(self) -> dict[str, Any]:
        return {"id": self.id, "type": "function",
                "function": {"name": self.name, "arguments": json.dumps(self.arguments, ensure_ascii=False)}}


def new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]


# --------------------------------------------------------------------------- tolerant JSON
def _loose_json(text: str) -> Any:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidate = text[start:end + 1]
        for attempt in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
            try:
                return json.loads(attempt)
            except (ValueError, TypeError):
                pass
        try:  # python-literal style ({'a': True})
            return ast.literal_eval(candidate.replace("true", "True").replace("false", "False").replace("null", "None"))
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            pass
    raise ValueError("not json")


def _coerce_value(raw: str) -> Any:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return raw


def _parse_block(body: str) -> ToolCall | None:
    body = body.strip()
    if not body:
        return None
    fm = _FUNC_RE.search(body)
    if fm:
        args = {m.group(1): _coerce_value(m.group(2)) for m in _PARAM_RE.finditer(fm.group(2))}
        return ToolCall(id=new_call_id(), name=fm.group(1).strip(), arguments=args)
    try:
        obj = _loose_json(body)
    except ValueError:
        nm = _NAME_RE.search(body)
        if not nm:
            return None
        return ToolCall(id=new_call_id(), name=nm.group(1), arguments={"_raw": body})
    if not isinstance(obj, dict):
        return None
    if "function" in obj and isinstance(obj["function"], dict):  # openai-ish nesting
        obj = obj["function"]
    name = obj.get("name") or obj.get("tool") or ""
    args = obj.get("arguments", obj.get("parameters", obj.get("args", {})))
    if isinstance(args, str):
        try:
            args = _loose_json(args)
        except ValueError:
            args = {"_raw": args}
    if not isinstance(args, dict):
        args = {"value": args}
    if not name:
        return None
    return ToolCall(id=new_call_id(), name=str(name), arguments=args)


def parse_tool_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    for m in _TOOL_BLOCK_RE.finditer(text or ""):
        tc = _parse_block(m.group(1))
        if tc:
            calls.append(tc)
    return calls


def split_reasoning(text: str) -> tuple[str | None, str]:
    """Return (reasoning, rest). Handles a missing opening tag (template opened `<think>`) and unclosed think."""
    text = text or ""
    if THINK_CLOSE in text:
        head, rest = text.split(THINK_CLOSE, 1)
        if THINK_OPEN in head:
            pre, reasoning = head.split(THINK_OPEN, 1)
            rest = pre + rest
        else:
            reasoning = head
        return reasoning.strip(), rest.lstrip("\n")
    if THINK_OPEN in text:  # unterminated (e.g. stopped mid-thought)
        pre, reasoning = text.split(THINK_OPEN, 1)
        return reasoning.strip(), pre
    return None, text


def strip_tool_calls(text: str) -> str:
    return _TOOL_BLOCK_RE.sub("", text or "")


def parse_output(text: str) -> tuple[str, str | None, list[ToolCall]]:
    """Return (content, reasoning, tool_calls) for a complete raw model output."""
    reasoning, rest = split_reasoning(text)
    calls = parse_tool_calls(rest)
    content = strip_tool_calls(rest).strip()
    return content, reasoning, calls


# --------------------------------------------------------------------------- streaming
class StreamSplitter:
    """Incrementally classifies streamed text into ("reasoning" | "content" | "tool", text) segments.

    Tags may be split across chunks; a possible partial tag at the end of the buffer is held back.
    """

    _TAGS = {"content": (THINK_OPEN, TOOL_OPEN), "reasoning": (THINK_CLOSE,), "tool": (TOOL_CLOSE,)}

    def __init__(self) -> None:
        self.mode = "content"
        self._buf = ""
        self.tool_text: list[str] = []

    def _holdback(self, buf: str) -> int:
        longest = 0
        for tag in self._TAGS[self.mode]:
            for n in range(min(len(tag) - 1, len(buf)), 0, -1):
                if buf.endswith(tag[:n]):
                    longest = max(longest, n)
                    break
        return longest

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        self._buf += chunk
        while True:
            hits = [(self._buf.find(t), t) for t in self._TAGS[self.mode]]
            hits = [(i, t) for i, t in hits if i != -1]
            if not hits:
                break
            idx, tag = min(hits)
            if idx > 0:
                out.append((self.mode, self._buf[:idx]))
            self._buf = self._buf[idx + len(tag):]
            self.mode = {THINK_OPEN: "reasoning", TOOL_OPEN: "tool"}.get(tag, "content")
            out.append(("tag", tag))
        hold = self._holdback(self._buf)
        emit = self._buf[: len(self._buf) - hold] if hold else self._buf
        self._buf = self._buf[len(emit):]
        if emit:
            out.append((self.mode, emit))
        for kind, text in out:
            if kind == "tool":
                self.tool_text.append(text)
        return out

    def flush(self) -> list[tuple[str, str]]:
        out = [(self.mode, self._buf)] if self._buf else []
        self._buf = ""
        return out


class DisplayFilter:
    """Raw-text view for chat UIs: passes `<think>` through, hides `<tool_call>` blocks."""

    def __init__(self) -> None:
        self._split = StreamSplitter()

    def _render(self, parts: list[tuple[str, str]]) -> str:
        out = []
        for kind, text in parts:
            if kind == "tag":
                if text in (THINK_OPEN, THINK_CLOSE):
                    out.append(text)
            elif kind in ("content", "reasoning"):
                out.append(text)
        return "".join(out)

    def feed(self, chunk: str) -> str:
        return self._render(self._split.feed(chunk))

    def flush(self) -> str:
        return self._render(self._split.flush()) if self._split.mode != "tool" else ""
