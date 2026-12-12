"""OpenAI-compatible endpoints + API Studio management (server toggle, API keys, request inspector).

`openai_router` (/health, /stats, /v1/*) is mounted on BOTH the studio app and the toggleable API server.
`management_router` (/api/server, /api/keys, /api/requests) is studio-only. `router` includes both.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import socket
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from ..container import Container
from ..core.chat_service import RichMessage
from ..core.engine_manager import EngineNotLoaded
from ..core.inference_queue import Priority
from ..core.interfaces import ChatMessage, GenerationMetrics
from ..core.tool_calls import TOOL_CLOSE, TOOL_OPEN, StreamSplitter, parse_output, split_reasoning
from .deps import get_container
from .studio_routes import params_from, sse, sse_response

log = logging.getLogger("tt.openai")

LOGGED_PREFIXES = ("/v1/", "/custom/", "/health", "/stats")


# =============================================================================== request inspector
class RequestInspector:
    """Persists request logs and fans them out to live SSE subscribers (in-memory pub/sub)."""

    def __init__(self, repo: Any):
        self.repo = repo
        self._subs: set[asyncio.Queue] = set()

    def publish(self, entry: dict) -> None:
        try:
            e = self.repo.add(entry) if self.repo is not None else entry
        except Exception:  # noqa: BLE001
            log.exception("request log write failed")
            e = entry
        for q in list(self._subs):
            try:
                q.put_nowait(e)
            except asyncio.QueueFull:
                pass

    async def subscribe(self) -> AsyncIterator[dict]:
        q: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._subs.add(q)
        try:
            while True:
                yield await q.get()
        finally:
            self._subs.discard(q)


class RequestLogMiddleware:
    """Pure ASGI middleware: logs API traffic (latency, status, tokens, tok/s, key prefix) to the inspector."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        path = scope.get("path", "")
        if scope.get("type") != "http" or not path.startswith(LOGGED_PREFIXES):
            await self.app(scope, receive, send)
            return
        t0 = time.perf_counter()
        status = {"code": 500, "logged": False}

        def _log() -> None:
            if status["logged"]:
                return
            status["logged"] = True
            try:
                container = scope["app"].state.container
                inspector = getattr(container.api_server, "inspector", None)
                if inspector is None:
                    return
                st = scope.get("state") or {}
                usage = st.get("tt_usage") or {}
                inspector.publish({
                    "id": uuid.uuid4().hex, "ts": time.time(), "method": scope.get("method", ""), "path": path,
                    "status": status["code"], "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                    "tps": usage.get("tps"), "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"), "key_prefix": st.get("tt_key_prefix"),
                })
            except Exception:  # noqa: BLE001
                log.exception("request logging failed")

        async def _send(msg: dict) -> None:
            if msg["type"] == "http.response.start":
                status["code"] = msg["status"]
            await send(msg)
            if msg["type"] == "http.response.body" and not msg.get("more_body"):
                _log()

        try:
            await self.app(scope, receive, _send)
        finally:
            _log()


def set_usage(request: Request, metrics: GenerationMetrics) -> None:
    request.state.tt_usage = {"prompt_tokens": metrics.prompt_tokens, "completion_tokens": metrics.tokens_generated,
                              "tps": round(metrics.tokens_per_second, 2)}


# =============================================================================== rate limit / auth
class RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque] = defaultdict(deque)

    def allow(self, key_id: str, per_min: int) -> bool:
        if not per_min or per_min <= 0:
            return True
        now = time.monotonic()
        q = self._hits[key_id]
        while q and now - q[0] > 60.0:
            q.popleft()
        if len(q) >= per_min:
            return False
        q.append(now)
        return True


def api_auth(request: Request, c: Container = Depends(get_container)) -> dict | None:
    """Bearer `tt-...` auth. Enforced on the API server app when `require_api_key` is on; any presented key is
    validated and rate-limited on either app."""
    ctrl = c.api_server
    header = request.headers.get("authorization", "")
    token = header[7:].strip() if header.lower().startswith("bearer ") else ""
    on_api_server = bool(getattr(request.app.state, "tt_api_server", False))
    required = bool(ctrl and ctrl.cfg.get("require_api_key") and on_api_server)
    if not token:
        if required:
            raise HTTPException(401, "Missing API key (Authorization: Bearer tt-...)")
        return None
    rec = c.repos.api_keys.verify(token)
    if rec is None:
        if required or token.startswith("tt-"):
            raise HTTPException(401, "Invalid or revoked API key")
        return None  # foreign token (e.g. 'sk-dummy' from an OpenAI client) when keys are not required
    request.state.tt_key_prefix = rec["prefix"]
    if ctrl is not None and not ctrl.rate.allow(rec["id"], int(rec.get("rate_limit_per_min") or 0)):
        raise HTTPException(429, "Rate limit exceeded for this API key")
    return rec


# =============================================================================== OpenAI message conversion
def _save_data_url(c: Container, url: str) -> str:
    if not url.startswith("data:"):
        raise HTTPException(400, "Only base64 data: image URLs are supported (remote URLs are not fetched)")
    try:
        header, b64 = url.split(",", 1)
        mime = header[5:].split(";")[0] or "image/png"
        data = base64.b64decode(b64)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"Invalid data URL: {e}") from e
    ext = "." + (mime.split("/")[-1] or "png").replace("jpeg", "jpg")
    up_dir = Path(c.settings.data_dir) / "uploads"
    up_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex
    path = up_dir / f"{uid}{ext}"
    path.write_bytes(data)
    c.repos.uploads.add(f"api-image{ext}", str(path), "image", len(data), upload_id=uid)
    return str(path)


def convert_messages(c: Container, raw: list[dict]) -> list[ChatMessage]:
    systems: list[str] = []
    out: list[ChatMessage] = []
    for m in raw:
        role = m.get("role", "user")
        if role == "developer":
            role = "system"
        content = m.get("content")
        images: list[str] = []
        if isinstance(content, list):
            texts = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                kind = part.get("type")
                if kind in ("text", "input_text"):
                    texts.append(part.get("text") or "")
                elif kind in ("image_url", "input_image"):
                    iu = part.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else (iu or "")
                    images.append(_save_data_url(c, url))
            content = "\n".join(texts)
        content = content or ""
        if role == "system":
            systems.append(content)
            continue
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except ValueError:
                        args = {"_raw": args}
                calls.append({"id": tc.get("id"), "type": "function",
                              "function": {"name": fn.get("name", ""), "arguments": args or {}}})
            out.append(RichMessage(role="assistant", content=content, tool_calls=calls))
        elif role == "tool":
            out.append(RichMessage(role="tool", content=content if isinstance(content, str) else json.dumps(content),
                                   tool_call_id=m.get("tool_call_id"), name=m.get("name")))
        else:
            out.append(ChatMessage(role=role, content=content, images=images))
    if systems:
        out.insert(0, ChatMessage(role="system", content="\n\n".join(s for s in systems if s)))
    return out


# =============================================================================== OpenAI routes
openai_router = APIRouter()


class ChatCompletionBody(BaseModel):
    model_config = {"extra": "allow"}
    model: str | None = None
    messages: list[dict]
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stop: str | list[str] | None = None
    tools: list[dict] | None = None
    tool_choice: Any = None
    stream_options: dict | None = None


class CompletionBody(BaseModel):
    model_config = {"extra": "allow"}
    model: str | None = None
    prompt: str | list[str] = ""
    stream: bool = False
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    stop: str | list[str] | None = None
    stream_options: dict | None = None


def _gen_params(body: Any, default_max: int = 1024):
    stop = body.stop
    if isinstance(stop, str):
        stop = [stop]
    return params_from({"max_tokens": getattr(body, "max_completion_tokens", None) or body.max_tokens,
                        "temperature": body.temperature, "top_p": body.top_p, "stop": stop,
                        "enable_thinking": getattr(body, "enable_thinking", None),
                        "chat_template_kwargs": getattr(body, "chat_template_kwargs", None)}, default_max)


def _usage(m: GenerationMetrics) -> dict:
    return {"prompt_tokens": m.prompt_tokens, "completion_tokens": m.tokens_generated,
            "total_tokens": m.prompt_tokens + m.tokens_generated}


def _finish(m: GenerationMetrics, has_tools: bool) -> str:
    if has_tools:
        return "tool_calls"
    return "length" if m.finish_reason == "length" else "stop"


def _require_model(c: Container) -> str:
    p = c.engine_manager.current()
    if p is None:
        raise HTTPException(409, "No model is loaded")
    return p.model_id


@openai_router.get("/health")
def health(c: Container = Depends(get_container)) -> dict:
    p = c.engine_manager.current()
    return {"status": "ok", "model_loaded": p is not None, "model": getattr(p, "model_id", None),
            "mock": bool(c.settings.mock_engine)}


@openai_router.get("/stats")
def stats(c: Container = Depends(get_container), _key: Any = Depends(api_auth)) -> dict:
    p = c.engine_manager.current()
    engine_stats: dict = {}
    if p is not None:
        try:
            engine_stats = p.stats()
        except Exception:  # noqa: BLE001
            engine_stats = {}
    return {"engine": c.engine_manager.status(), "stats": engine_stats, "resources": c.resources.snapshot(),
            "last_metrics": c.chat_service.last_metrics().as_dict()}


@openai_router.get("/v1/models")
def v1_models(c: Container = Depends(get_container), _key: Any = Depends(api_auth)) -> dict:
    loaded = c.engine_manager.model_id
    data = [{"id": m["id"], "object": "model", "created": 0, "owned_by": "tt-aistudio",
             "loaded": m["id"] == loaded} for m in c.model_repository.list()]
    if loaded and not any(d["id"] == loaded for d in data):
        data.insert(0, {"id": loaded, "object": "model", "created": 0, "owned_by": "tt-aistudio", "loaded": True})
    return {"object": "list", "data": data}


@openai_router.post("/v1/chat/completions")
async def chat_completions(body: ChatCompletionBody, request: Request, c: Container = Depends(get_container),
                           _key: Any = Depends(api_auth)):
    model_id = _require_model(c)
    messages = convert_messages(c, body.messages)
    params = _gen_params(body)
    tools = body.tools if body.tools and body.tool_choice != "none" else None
    cid = "chatcmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())

    if not body.stream:
        try:
            res = await c.chat_service.complete(messages, params, Priority.API, tools=tools)
        except EngineNotLoaded as e:
            raise HTTPException(409, str(e)) from e
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        set_usage(request, res.metrics)
        calls = res.tool_calls if tools else []
        content = res.content if tools else split_reasoning(res.text)[1].strip()
        msg: dict[str, Any] = {"role": "assistant", "content": content or (None if calls else "")}
        if res.reasoning:
            msg["reasoning_content"] = res.reasoning
        if calls:
            msg["tool_calls"] = [tc.openai() for tc in calls]
        return {"id": cid, "object": "chat.completion", "created": created, "model": model_id,
                "choices": [{"index": 0, "message": msg, "finish_reason": _finish(res.metrics, bool(calls))}],
                "usage": _usage(res.metrics)}

    cancel = asyncio.Event()
    include_usage = bool((body.stream_options or {}).get("include_usage"))

    def chunk(delta: dict, finish: str | None = None) -> str:
        return sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    async def gen() -> AsyncIterator[str]:
        holder: dict = {}
        splitter = StreamSplitter()
        raw: list[str] = []
        try:
            yield chunk({"role": "assistant", "content": ""})

            def render(parts: list[tuple[str, str]]) -> list[str]:
                out = []
                for kind, text in parts:
                    if kind == "reasoning" and text:
                        out.append(chunk({"reasoning_content": text}))
                    elif kind == "content" and text:
                        out.append(chunk({"content": text}))
                    elif kind == "tool" and text and not tools:
                        out.append(chunk({"content": text}))
                    elif kind == "tag" and not tools and text in (TOOL_OPEN, TOOL_CLOSE):
                        out.append(chunk({"content": text}))
                return out

            async for piece in c.chat_service.stream(messages, params, Priority.API, tools=tools, cancel=cancel,
                                                     _holder=holder):
                raw.append(piece)
                for ev in render(splitter.feed(piece)):
                    yield ev
            for ev in render(splitter.flush()):
                yield ev
            metrics = holder.get("metrics") or GenerationMetrics()
            calls = parse_output("".join(raw))[2] if tools else []
            for i, tc in enumerate(calls):
                yield chunk({"tool_calls": [{"index": i, **tc.openai()}]})
            yield chunk({}, _finish(metrics, bool(calls)))
            set_usage(request, metrics)
            if include_usage:
                yield sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_id,
                           "choices": [], "usage": _usage(metrics)})
            yield "data: [DONE]\n\n"
        except Exception as e:  # noqa: BLE001
            log.exception("v1 stream failed")
            yield sse({"error": {"message": str(e), "type": type(e).__name__}})
            yield "data: [DONE]\n\n"
        finally:
            cancel.set()

    return sse_response(gen())


@openai_router.post("/v1/completions")
async def completions(body: CompletionBody, request: Request, c: Container = Depends(get_container),
                      _key: Any = Depends(api_auth)):
    model_id = _require_model(c)
    prompt = body.prompt if isinstance(body.prompt, str) else "".join(body.prompt)
    params = _gen_params(body)
    cid = "cmpl-" + uuid.uuid4().hex[:24]
    created = int(time.time())

    if not body.stream:
        holder: dict = {}
        parts = [p async for p in c.chat_service.stream_completion(prompt, params, Priority.API, _holder=holder)]
        m = holder.get("metrics") or GenerationMetrics()
        set_usage(request, m)
        return {"id": cid, "object": "text_completion", "created": created, "model": model_id,
                "choices": [{"index": 0, "text": "".join(parts), "logprobs": None, "finish_reason": _finish(m, False)}],
                "usage": _usage(m)}

    cancel = asyncio.Event()
    include_usage = bool((body.stream_options or {}).get("include_usage"))

    async def gen() -> AsyncIterator[str]:
        holder: dict = {}
        try:
            async for piece in c.chat_service.stream_completion(prompt, params, Priority.API, cancel=cancel,
                                                                _holder=holder):
                yield sse({"id": cid, "object": "text_completion", "created": created, "model": model_id,
                           "choices": [{"index": 0, "text": piece, "logprobs": None, "finish_reason": None}]})
            m = holder.get("metrics") or GenerationMetrics()
            yield sse({"id": cid, "object": "text_completion", "created": created, "model": model_id,
                       "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": _finish(m, False)}]})
            set_usage(request, m)
            if include_usage:
                yield sse({"id": cid, "object": "text_completion", "created": created, "model": model_id,
                           "choices": [], "usage": _usage(m)})
            yield "data: [DONE]\n\n"
        except Exception as e:  # noqa: BLE001
            yield sse({"error": {"message": str(e), "type": type(e).__name__}})
            yield "data: [DONE]\n\n"
        finally:
            cancel.set()

    return sse_response(gen())


# =============================================================================== API server controller
class _EmbeddedServer:
    """uvicorn.Server that does not hijack the host process' signal handlers."""

    @staticmethod
    def create(config: Any) -> Any:
        import uvicorn  # noqa: PLC0415

        class Server(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self):  # type: ignore[override]
                yield

        return Server(config)


def build_api_app(container: Container, cors_origins: list[str] | None = None) -> FastAPI:
    """Standalone app for the toggleable OpenAI server: openai + custom public routes only, same container."""
    from .custom_api_routes import public_router  # noqa: PLC0415

    app = FastAPI(title="Tt aiStudio API", version="1.0")
    app.state.container = container
    app.state.tt_api_server = True
    app.include_router(openai_router)
    app.include_router(public_router)
    app.add_middleware(RequestLogMiddleware)
    if cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=cors_origins, allow_credentials=False,
                           allow_methods=["*"], allow_headers=["*"])
    return app


class ApiServerController:
    SETTINGS_KEY = "api_server"

    def __init__(self, container: Container):
        self.c = container
        self.inspector = RequestInspector(container.repos.request_logs if container.repos else None)
        self.rate = RateLimiter()
        saved = (container.repos.settings.get(self.SETTINGS_KEY, {}) if container.repos else {}) or {}
        self.cfg: dict = {
            "enabled": False, "host": container.settings.api_host, "port": int(container.settings.api_port),
            "require_api_key": False, "cors_origins": [],
        }
        self.cfg.update({k: v for k, v in saved.items() if k in self.cfg})
        self._server: Any = None
        self._task: asyncio.Task | None = None
        self.error: str | None = None

    @property
    def running(self) -> bool:
        return bool(self._server is not None and self._task is not None and not self._task.done())

    def public(self) -> dict:
        return {**self.cfg, "enabled": bool(self.cfg["enabled"]), "running": self.running,
                "url": f"http://{self.cfg['host']}:{self.cfg['port']}", "error": self.error}

    def _persist(self) -> None:
        if self.c.repos:
            self.c.repos.settings.set(self.SETTINGS_KEY, self.cfg)

    async def apply(self, patch: dict) -> dict:
        before = dict(self.cfg)
        for k in ("enabled", "host", "port", "require_api_key", "cors_origins"):
            if k in patch and patch[k] is not None:
                self.cfg[k] = patch[k]
        self.cfg["port"] = int(self.cfg["port"])
        self.cfg["cors_origins"] = [str(o) for o in (self.cfg.get("cors_origins") or [])]
        restart_needed = any(before[k] != self.cfg[k] for k in ("host", "port", "cors_origins"))
        if not self.cfg["enabled"]:
            await self.stop()
        elif not self.running or restart_needed:
            await self.stop()
            try:
                await self.start()
            except Exception:
                self.cfg["enabled"] = False
                self._persist()
                raise
        self._persist()
        return self.public()

    @staticmethod
    def _port_free(host: str, port: int) -> bool:
        with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return True
            except OSError:
                return False

    async def start(self) -> None:
        import uvicorn  # noqa: PLC0415

        if self.running:
            return
        host, port = self.cfg["host"], int(self.cfg["port"])
        if not self._port_free(host, port):
            self.error = f"Port {host}:{port} is already in use"
            raise RuntimeError(self.error)
        app = build_api_app(self.c, self.cfg.get("cors_origins") or None)
        # log_config/log_level=None: never reconfigure the host process' (studio server's) logging
        config = uvicorn.Config(app, host=host, port=port, log_config=None, log_level=None, lifespan="off")
        self._server = _EmbeddedServer.create(config)

        async def _serve() -> None:
            try:
                await self._server.serve()
            except (SystemExit, Exception) as e:  # uvicorn calls sys.exit on bind failure
                self.error = f"API server stopped: {e!r}"
                log.error(self.error)

        self._task = asyncio.create_task(_serve())
        for _ in range(100):
            if self._server.started or self._task.done():
                break
            await asyncio.sleep(0.05)
        if not self._server.started:
            await self.stop()
            raise RuntimeError(self.error or "API server failed to start")
        self.error = None
        log.info("OpenAI-compatible API server listening on http://%s:%s", host, port)

    async def stop(self) -> None:
        srv, task = self._server, self._task
        self._server, self._task = None, None
        if srv is None:
            return
        srv.should_exit = True
        if task is not None:
            try:
                await asyncio.wait_for(task, 5.0)
            except (asyncio.TimeoutError, Exception):  # noqa: BLE001
                srv.force_exit = True
                task.cancel()

    async def startup(self) -> None:
        """Called from the studio lifespan: restore a previously enabled server."""
        if self.cfg.get("enabled"):
            try:
                await self.start()
            except Exception as e:  # noqa: BLE001
                log.warning("Could not restore API server: %s", e)


# =============================================================================== management routes
management_router = APIRouter()


class ServerBody(BaseModel):
    enabled: bool | None = None
    host: str | None = None
    port: int | None = None
    require_api_key: bool | None = None
    cors_origins: list[str] | None = None


class KeyBody(BaseModel):
    name: str = "API key"
    rate_limit_per_min: int = Field(60, ge=0)


@management_router.get("/api/server")
def get_server(c: Container = Depends(get_container)) -> dict:
    return c.api_server.public()


@management_router.post("/api/server")
async def set_server(body: ServerBody, c: Container = Depends(get_container)) -> dict:
    try:
        return await c.api_server.apply(body.model_dump(exclude_unset=True))
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e


@management_router.get("/api/keys")
def list_keys(c: Container = Depends(get_container)) -> list[dict]:
    return c.repos.api_keys.list()


@management_router.post("/api/keys")
def create_key(body: KeyBody, c: Container = Depends(get_container)) -> dict:
    return c.repos.api_keys.create(body.name, body.rate_limit_per_min)


@management_router.delete("/api/keys/{key_id}")
def revoke_key(key_id: str, c: Container = Depends(get_container)) -> dict:
    if not c.repos.api_keys.revoke(key_id):
        raise HTTPException(404, "Key not found")
    return {"ok": True}


@management_router.get("/api/requests")
def list_requests(limit: int = 100, c: Container = Depends(get_container)) -> list[dict]:
    return c.repos.request_logs.list(max(1, min(limit, 1000)))


@management_router.get("/api/requests/stream")
async def stream_requests(c: Container = Depends(get_container)):
    async def gen() -> AsyncIterator[str]:
        async for entry in c.api_server.inspector.subscribe():
            yield sse({"type": "request", **entry})

    return sse_response(gen())


router = APIRouter()
router.include_router(openai_router)
router.include_router(management_router)
