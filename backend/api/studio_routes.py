"""Chat Studio + Model Hub + Resource Manager REST/SSE routes (CORE)."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ..container import Container
from ..core.chat_service import RichMessage, ToolLoopRunner, template_tool_calls
from ..core.engine_manager import EngineNotLoaded
from ..core.inference_queue import Priority
from ..core.interfaces import ChatMessage, GenerationMetrics, GenerationParams, ToolContext
from ..core.tool_calls import ToolCall, parse_output
from .deps import get_container

log = logging.getLogger("tt.studio")
router = APIRouter()

MAX_TOOL_ROUNDS = 5
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff", ".heic"}


# =============================================================================== SSE helpers (shared)
def sse(data: dict) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


async def with_heartbeat(agen: AsyncIterator[str], interval: float = 15.0) -> AsyncIterator[str]:
    """Interleave `: ping` comments every `interval` s of silence (long prefill / approvals)."""
    nxt: asyncio.Future | None = None
    try:
        while True:
            if nxt is None:
                nxt = asyncio.ensure_future(agen.__anext__())
            done, _ = await asyncio.wait({nxt}, timeout=interval)
            if not done:
                yield ": ping\n\n"
                continue
            fut, nxt = nxt, None
            try:
                item = fut.result()
            except StopAsyncIteration:
                break
            yield item
    finally:
        if nxt is not None and not nxt.done():
            nxt.cancel()
            try:
                await nxt
            except BaseException:  # noqa: BLE001
                pass
        try:
            await agen.aclose()  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001
            pass


def sse_response(agen: AsyncIterator[str], heartbeat: float = 15.0) -> StreamingResponse:
    return StreamingResponse(with_heartbeat(agen, heartbeat), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def params_from(d: dict | None, default_max: int = 2048) -> GenerationParams:
    d = d or {}
    return GenerationParams(
        max_tokens=int(d.get("max_tokens") or default_max),
        temperature=float(d.get("temperature") if d.get("temperature") is not None else 0.0),
        top_p=float(d.get("top_p") if d.get("top_p") is not None else 1.0),
        stop=d.get("stop") or None,
        thinking=_thinking(d),
    )


def _thinking(d: dict) -> bool | None:
    """`thinking` / `enable_thinking` / OpenAI-style `chat_template_kwargs.enable_thinking`."""
    for v in (d.get("thinking"), d.get("enable_thinking"), (d.get("chat_template_kwargs") or {}).get("enable_thinking")):
        if v is not None:
            return bool(v)
    return None


def _active(c: Container) -> dict[str, asyncio.Event]:
    reg = getattr(c, "_active_generations", None)
    if reg is None:
        reg = {}
        setattr(c, "_active_generations", reg)
    return reg


def _require_session(c: Container, session_id: str) -> dict:
    s = c.repos.sessions.get(session_id)
    if not s:
        raise HTTPException(404, "Session not found")
    return s


# =============================================================================== history / context
def render_user_content(msg: dict) -> str:
    content = msg.get("content") or ""
    for att in msg.get("attachments") or []:
        name = att.get("name") or "file"
        body = att.get("content") or ""
        content += f"\n\n[Attached file: {name}]\n```\n{body}\n```"
    return content


def build_history(c: Container, session: dict, messages: list[dict]) -> list[ChatMessage]:
    system_parts = [session.get("system_prompt") or ""] + [m["content"] for m in messages if m["role"] == "system"]
    system = "\n\n".join(p for p in system_parts if p.strip())
    out: list[ChatMessage] = [ChatMessage(role="system", content=system)] if system else []
    for m in messages:
        role = m["role"]
        if role == "user":
            paths = []
            for uid in m.get("images") or []:
                up = c.repos.uploads.get(uid)
                if up and Path(up["path"]).exists():
                    paths.append(up["path"])
            out.append(ChatMessage(role="user", content=render_user_content(m), images=paths))
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            if calls:
                tcs = [ToolCall(id=t.get("id") or uuid.uuid4().hex, name=t.get("name", ""),
                                arguments=t.get("arguments") or {}) for t in calls]
                out.append(RichMessage(role="assistant", content="", tool_calls=template_tool_calls(tcs)))
                for t, tc in zip(calls, tcs):
                    out.append(RichMessage(role="tool", content=json.dumps(t.get("result"), default=str),
                                           tool_call_id=tc.id, name=tc.name))
            out.append(ChatMessage(role="assistant", content=m.get("content") or ""))
        elif role == "tool":
            out.append(RichMessage(role="tool", content=m.get("content") or ""))
    return out


def context_info(c: Container, history: list[ChatMessage]) -> dict:
    return {"used": c.chat_service.count_messages(history) if history else 0, "max": c.chat_service.context_max()}


def session_detail(c: Container, session_id: str) -> dict:
    s = _require_session(c, session_id)
    msgs = c.repos.messages.list(session_id)
    history = build_history(c, s, msgs)
    keys = ("id", "role", "content", "reasoning", "tool_calls", "images", "attachments", "metrics", "created_at",
            "parent_id")
    return {**s, "messages": [{k: m.get(k) for k in keys} for m in msgs], "context": context_info(c, history)}


# =============================================================================== sessions
class SessionCreate(BaseModel):
    title: str | None = None
    folder: str | None = None
    system_prompt: str | None = None
    tags: list[str] | None = None


class SessionPatch(BaseModel):
    title: str | None = None
    folder: str | None = None
    pinned: bool | None = None
    tags: list[str] | None = None
    system_prompt: str | None = None


class ForkBody(BaseModel):
    message_id: str


@router.get("/api/sessions")
def list_sessions(q: str | None = None, c: Container = Depends(get_container)) -> list[dict]:
    return c.repos.sessions.list(q)


@router.post("/api/sessions")
async def create_session(body: SessionCreate | None = None, c: Container = Depends(get_container)) -> dict:
    body = body or SessionCreate()
    s = c.repos.sessions.create(title=body.title, folder=body.folder, system_prompt=body.system_prompt or "",
                                tags=body.tags)
    # New Chat = Fresh Context: reset warmth on the hot slab — NEVER reload the model.
    try:
        await c.engine_manager.areset_context_warmth()
    except Exception:  # noqa: BLE001
        log.exception("reset_context_warmth failed")
    if c.resources is not None:
        c.resources.reset_context(c.chat_service.context_max())
    return {**s, "system_prompt": s.get("system_prompt", ""), "messages": [],
            "context": {"used": 0, "max": c.chat_service.context_max()}}


@router.get("/api/sessions/{session_id}")
def get_session(session_id: str, c: Container = Depends(get_container)) -> dict:
    return session_detail(c, session_id)


@router.patch("/api/sessions/{session_id}")
def patch_session(session_id: str, body: SessionPatch, c: Container = Depends(get_container)) -> dict:
    _require_session(c, session_id)
    c.repos.sessions.update(session_id, **body.model_dump(exclude_unset=True))
    return session_detail(c, session_id)


@router.delete("/api/sessions/{session_id}")
def delete_session(session_id: str, c: Container = Depends(get_container)) -> dict:
    if not c.repos.sessions.delete(session_id):
        raise HTTPException(404, "Session not found")
    ev = _active(c).pop(session_id, None)
    if ev:
        ev.set()
    return {"ok": True}


@router.post("/api/sessions/{session_id}/fork")
def fork_session(session_id: str, body: ForkBody, c: Container = Depends(get_container)) -> dict:
    s = _require_session(c, session_id)
    msgs = c.repos.messages.list(session_id)
    idx = next((i for i, m in enumerate(msgs) if m["id"] == body.message_id), None)
    if idx is None:
        raise HTTPException(404, "Message not found in session")
    new = c.repos.sessions.create(title=f"Fork of {s['title']}", folder=s.get("folder"),
                                  system_prompt=s.get("system_prompt") or "", tags=s.get("tags"))
    id_map: dict[str, str] = {}
    for m in msgs[: idx + 1]:
        rec = c.repos.messages.add(
            new["id"], m["role"], m["content"], reasoning=m.get("reasoning"), tool_calls=m.get("tool_calls"),
            images=m.get("images"), attachments=m.get("attachments"), metrics=m.get("metrics"),
            parent_id=id_map.get(m.get("parent_id") or "", None), created_at=m.get("created_at"))
        id_map[m["id"]] = rec["id"]
    return session_detail(c, new["id"])


@router.get("/api/sessions/{session_id}/export")
def export_session(session_id: str, format: str = Query("markdown", pattern="^(markdown|md|json)$"),
                   c: Container = Depends(get_container)) -> Response:
    d = session_detail(c, session_id)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", d["title"]).strip("-")[:60] or "chat"
    if format == "json":
        return Response(json.dumps(d, indent=2, ensure_ascii=False, default=str), media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{slug}.json"'})
    lines = [f"# {d['title']}", ""]
    if d.get("system_prompt"):
        lines += ["> **System:** " + d["system_prompt"].replace("\n", "\n> "), ""]
    for m in d["messages"]:
        lines.append(f"## {m['role'].capitalize()}")
        if m.get("reasoning"):
            lines += ["<details><summary>Reasoning</summary>", "", m["reasoning"], "", "</details>", ""]
        lines += [m.get("content") or "", ""]
        for t in m.get("tool_calls") or []:
            lines += [f"**Tool call** `{t.get('name')}`", "```json", json.dumps(t.get("arguments"), indent=2),
                      "```", "**Result**", "```json", json.dumps(t.get("result"), indent=2, default=str), "```", ""]
        for a in m.get("attachments") or []:
            lines.append(f"_Attachment: {a.get('name')}_")
    return Response("\n".join(lines), media_type="text/markdown",
                    headers={"Content-Disposition": f'attachment; filename="{slug}.md"'})


@router.post("/api/sessions/{session_id}/compact")
async def compact_session(session_id: str, c: Container = Depends(get_container)) -> dict:
    s = _require_session(c, session_id)
    msgs = c.repos.messages.list(session_id)
    if not msgs:
        return session_detail(c, session_id)
    history = build_history(c, s, msgs)
    history.append(ChatMessage(role="user", content=(
        "Summarize the conversation above into a compact note that preserves all key facts, decisions, code, "
        "file names and open questions. Reply with the summary only.")))
    try:
        res = await c.chat_service.complete(history, GenerationParams(max_tokens=1024, temperature=0.0),
                                            Priority.INTERACTIVE)
    except EngineNotLoaded as e:
        raise HTTPException(409, str(e)) from e
    c.repos.messages.clear(session_id)
    c.repos.messages.add(session_id, "system", "Summary of the earlier conversation:\n" + res.content.strip(),
                         metrics=res.metrics.as_dict())
    await c.engine_manager.areset_context_warmth()
    return session_detail(c, session_id)


@router.delete("/api/sessions/{session_id}/messages/{message_id}")
def delete_from_message(session_id: str, message_id: str, c: Container = Depends(get_container)) -> dict:
    _require_session(c, session_id)
    n = c.repos.messages.delete_from(session_id, message_id)
    if n == 0:
        raise HTTPException(404, "Message not found")
    return {"ok": True, "deleted": n, **{"session": session_detail(c, session_id)}}


# =============================================================================== chat streaming
class Attachment(BaseModel):
    name: str
    content: str = ""


class ChatStreamBody(BaseModel):
    session_id: str
    content: str = ""
    attachments: list[Attachment] = Field(default_factory=list)
    images: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    tools_enabled: bool = False
    regenerate: bool = False


class StopBody(BaseModel):
    session_id: str


@router.post("/api/chat/stream")
async def chat_stream(body: ChatStreamBody, c: Container = Depends(get_container)) -> StreamingResponse:
    session = _require_session(c, body.session_id)
    if c.engine_manager.current() is None:
        raise HTTPException(409, "No model is loaded. Load a model from the Model Hub first.")
    msgs = c.repos.messages.list(body.session_id)

    if body.regenerate:
        last_user = next((m for m in reversed(msgs) if m["role"] == "user"), None)
        if last_user is None:
            raise HTTPException(400, "Nothing to regenerate")
        c.repos.messages.delete_after(body.session_id, last_user["id"])
        user_msg = last_user
    else:
        if not body.content.strip() and not body.images and not body.attachments:
            raise HTTPException(400, "Empty message")
        for uid in body.images:
            if not c.repos.uploads.get(uid):
                raise HTTPException(400, f"Unknown upload id: {uid}")
        user_msg = c.repos.messages.add(
            body.session_id, "user", body.content, images=body.images,
            attachments=[a.model_dump() for a in body.attachments], parent_id=msgs[-1]["id"] if msgs else None)
        if session["title"] in ("New Chat", "") and not msgs:
            title = (body.content.strip().splitlines() or ["New Chat"])[0][:60] or "New Chat"
            c.repos.sessions.update(body.session_id, title=title)

    history = build_history(c, session, c.repos.messages.list(body.session_id))
    params = params_from(body.params)
    tools = None
    if body.tools_enabled and c.plugins is not None:
        try:
            tools = c.plugins.list_tools() or None
        except Exception:  # noqa: BLE001
            log.exception("list_tools failed")
    workspace = Path(c.settings.workspace_root) / "chat"
    workspace.mkdir(parents=True, exist_ok=True)
    tool_ctx = ToolContext(workspace=str(workspace), caller="chat")
    runner = ToolLoopRunner(c.chat_service, c.plugins if tools else None, max_rounds=MAX_TOOL_ROUNDS)

    active = _active(c)
    prev = active.get(body.session_id)
    if prev is not None:
        prev.set()  # one generation per session
    cancel = asyncio.Event()
    active[body.session_id] = cancel
    assistant_id = uuid.uuid4().hex

    async def events() -> AsyncIterator[str]:
        saved = False
        shown: list[str] = []
        try:
            yield sse({"type": "start", "user_message_id": user_msg["id"], "message_id": assistant_id})
            final: dict | None = None
            async for ev in runner.run(history, params, Priority.INTERACTIVE, tools, tool_ctx, cancel):
                if ev["type"] == "final":
                    final = ev
                    continue
                if ev["type"] == "token":
                    shown.append(ev["text"])
                yield sse(ev)
            final = final or {"content": "", "reasoning": None, "tool_calls": [], "metrics": GenerationMetrics()}
            metrics: GenerationMetrics = final["metrics"]
            c.repos.messages.add(body.session_id, "assistant", final["content"], reasoning=final["reasoning"],
                                 tool_calls=final["tool_calls"], metrics=metrics.as_dict(),
                                 parent_id=user_msg["id"], message_id=assistant_id)
            saved = True
            new_hist = build_history(c, session, c.repos.messages.list(body.session_id))
            ctx = context_info(c, new_hist)
            if c.resources is not None:
                c.resources.record(None, ctx["used"], ctx["max"])
            yield sse({"type": "done", "message_id": assistant_id, "metrics": metrics.as_dict(), "context": ctx})
        except EngineNotLoaded as e:
            yield sse({"type": "error", "message": str(e)})
        except Exception as e:  # noqa: BLE001
            log.exception("chat stream failed")
            yield sse({"type": "error", "message": str(e) or type(e).__name__})
        finally:
            cancel.set()  # disconnect / stop → cancels the queued or running generation
            if active.get(body.session_id) is cancel:
                active.pop(body.session_id, None)
            if not saved and shown:
                content, reasoning, _ = parse_output("".join(shown))
                try:
                    c.repos.messages.add(body.session_id, "assistant", content, reasoning=reasoning,
                                         metrics=GenerationMetrics(finish_reason="cancelled").as_dict(),
                                         parent_id=user_msg["id"], message_id=assistant_id)
                except Exception:  # noqa: BLE001
                    log.exception("saving partial reply failed")

    return sse_response(events())


@router.post("/api/chat/stop")
def chat_stop(body: StopBody, c: Container = Depends(get_container)) -> dict:
    ev = _active(c).get(body.session_id)
    if ev is None:
        return {"ok": True, "stopped": False}
    ev.set()
    return {"ok": True, "stopped": True}


# =============================================================================== uploads / tokens
@router.post("/api/uploads")
async def upload(file: UploadFile = File(...), c: Container = Depends(get_container)) -> dict:
    up_dir = Path(c.settings.data_dir) / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex
    name = Path(file.filename or "upload").name
    ext = Path(name).suffix.lower()
    path = up_dir / f"{uid}{ext}"
    data = await file.read()
    path.write_bytes(data)
    is_image = (file.content_type or "").startswith("image/") or ext in IMAGE_EXT
    kind = "image" if is_image else "text"
    rec = c.repos.uploads.add(name, str(path), kind, len(data), upload_id=uid)
    out = {"id": rec["id"], "name": name, "path": str(path), "kind": kind, "size": len(data)}
    if kind == "text":
        text = data.decode("utf-8", errors="replace")
        out["content"] = text
        out["tokens"] = c.chat_service.count_tokens(text)
    return out


@router.get("/api/uploads/{upload_id}")
def get_upload(upload_id: str, c: Container = Depends(get_container)) -> FileResponse:
    rec = c.repos.uploads.get(upload_id)
    if not rec or not Path(rec["path"]).exists():
        raise HTTPException(404, "Upload not found")
    return FileResponse(rec["path"], filename=rec["name"])


class TokenCountBody(BaseModel):
    text: str = ""


@router.post("/api/tokens/count")
def count_tokens(body: TokenCountBody, c: Container = Depends(get_container)) -> dict:
    return {"tokens": c.chat_service.count_tokens(body.text)}


# =============================================================================== models / engine
class LoadBody(BaseModel):
    model_id: str
    options: dict[str, Any] = Field(default_factory=dict)


@router.get("/api/models")
def list_models(c: Container = Depends(get_container)) -> list[dict]:
    loaded = c.engine_manager.model_id
    return [{**m, "loaded": m["id"] == loaded} for m in c.model_repository.list()]


@router.post("/api/models/load")
async def load_model(body: LoadBody, c: Container = Depends(get_container)) -> dict:
    if c.model_repository.get(body.model_id) is None:
        raise HTTPException(404, f"Model '{body.model_id}' not found in {c.settings.models_root}")
    try:
        status = await c.engine_manager.load(body.model_id, body.options)
    except FileNotFoundError as e:
        raise HTTPException(404, str(e)) from e
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("model load failed")
        raise HTTPException(500, f"Model load failed: {e}") from e
    if c.resources is not None:
        c.resources.reset_context(c.chat_service.context_max())
    return status


@router.post("/api/models/unload")
async def unload_model(c: Container = Depends(get_container)) -> dict:
    return await c.engine_manager.unload()


@router.delete("/api/models/{model_id}")
def delete_model(model_id: str, c: Container = Depends(get_container)) -> dict:
    if c.engine_manager.model_id == model_id:
        raise HTTPException(409, "Model is loaded; unload it first")
    info = c.model_repository.get(model_id)
    if not info or not info.get("path"):
        raise HTTPException(404, "Model not found")
    try:
        c.model_repository.delete(model_id)
    except PermissionError as e:
        raise HTTPException(403, str(e)) from e
    return {"ok": True}


@router.get("/api/engine/status")
def engine_status(c: Container = Depends(get_container)) -> dict:
    return c.engine_manager.status()


@router.post("/api/engine/reset-warmth")
async def engine_reset_warmth(c: Container = Depends(get_container)) -> dict:
    ok = await c.engine_manager.areset_context_warmth()
    return {"ok": True, "reset": ok}


@router.post("/api/engine/flush-cache")
async def engine_flush(c: Container = Depends(get_container)) -> dict:
    ok = await c.engine_manager.aflush_cache()
    return {"ok": True, "flushed": ok}


# =============================================================================== converter
class ConvertBody(BaseModel):
    repo: str | None = None
    gguf: str | None = None
    gguf_pattern: str | None = None
    hf_config_repo: str | None = None
    bits: str = "4p1"
    delete_shards: bool = False
    out_dir: str | None = None


@router.post("/api/convert")
async def start_convert(body: ConvertBody, c: Container = Depends(get_container)) -> dict:
    try:
        return await c.converter.start(body.model_dump())
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.get("/api/convert/jobs")
def convert_jobs(c: Container = Depends(get_container)) -> list[dict]:
    return c.converter.list()


@router.get("/api/convert/jobs/{job_id}/logs")
def convert_logs(job_id: str, c: Container = Depends(get_container)) -> StreamingResponse:
    if c.converter.get(job_id) is None:
        raise HTTPException(404, "Job not found")

    async def gen() -> AsyncIterator[str]:
        async for ev in c.converter.logs(job_id):
            yield sse(ev)

    return sse_response(gen())


@router.delete("/api/convert/jobs/{job_id}")
async def cancel_convert(job_id: str, c: Container = Depends(get_container)) -> dict:
    if not await c.converter.cancel(job_id):
        raise HTTPException(404, "Job not found")
    return {"ok": True}


# =============================================================================== resources
@router.get("/api/resources")
def resources(c: Container = Depends(get_container)) -> dict:
    return c.resources.snapshot()


@router.get("/api/resources/stream")
async def resources_stream(request: Request, interval: float = 1.0,
                           c: Container = Depends(get_container)) -> StreamingResponse:
    interval = max(0.25, min(float(interval), 10.0))

    async def gen() -> AsyncIterator[str]:
        while True:
            if await request.is_disconnected():
                break
            snap = await asyncio.to_thread(c.resources.snapshot)
            yield sse({"type": "resources", **snap})
            await asyncio.sleep(interval)

    return sse_response(gen())


__all__ = ["router", "sse", "sse_response", "with_heartbeat", "params_from", "build_history"]
