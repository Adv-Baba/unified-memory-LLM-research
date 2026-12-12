"""http_client plugin: REST / GraphQL requests with `{{secret:NAME}}` header substitution."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlparse

from ...core.interfaces import ToolContext, ToolResult
from ..secrets import SECRET_REF
from . import BuiltinPlugin, ToolError, tool_def

MAX_BODY = 256_000
METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}


class _NoRedirectToOtherHost(urllib.request.HTTPRedirectHandler):
    """Follow redirects only to the same host so secret headers never leak to a third party."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        if urlparse(newurl).netloc != urlparse(req.full_url).netloc:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class HttpClientPlugin(BuiltinPlugin):
    plugin_id = "http_client"
    name = "HTTP Client"
    description = "Make HTTP REST/GraphQL requests; headers may reference {{secret:NAME}}."
    permissions = ["network.http"]
    TOOLS = [
        tool_def("http_request", "Send an HTTP request. For GraphQL POST {query, variables} as `json`.",
                 {"method": {"type": "string", "default": "GET"}, "url": {"type": "string"},
                  "headers": {"type": "object", "additionalProperties": {"type": "string"}},
                  "body": {"type": "string"}, "json": {"description": "JSON body (object/array)"},
                  "timeout": {"type": "number", "default": 30}},
                 ["url"], destructive=True, policy="ask"),
    ]

    def __init__(self, secrets: Any = None) -> None:
        self.secrets = secrets

    def _substitute(self, text: str, ctx: ToolContext) -> str:
        extra = dict(ctx.secrets or {})

        def lookup(name: str) -> str:
            if name in extra:
                return extra[name]
            val = self.secrets.get(name) if self.secrets is not None else None
            if val is None:
                raise ToolError(f"unknown secret: {name}")
            return val

        return SECRET_REF.sub(lambda m: lookup(m.group(1)), text)

    async def tool_http_request(self, args: dict, ctx: ToolContext) -> Any:
        method = str(args.get("method") or "GET").upper()
        if method not in METHODS:
            raise ToolError(f"unsupported method: {method}")
        url = str(args["url"])
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ToolError("url must be an absolute http(s) URL")
        headers = {str(k): self._substitute(str(v), ctx) for k, v in (args.get("headers") or {}).items()}
        data: bytes | None = None
        if args.get("json") is not None:
            data = json.dumps(args["json"]).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")
        elif args.get("body") is not None:
            data = str(args["body"]).encode("utf-8")
        headers.setdefault("User-Agent", "tt-aistudio-http-client/1.0")
        timeout = min(max(float(args.get("timeout") or 30), 1.0), 300.0)
        return await self.to_thread(self._send, method, url, headers, data, timeout)

    @staticmethod
    def _send(method: str, url: str, headers: dict, data: bytes | None, timeout: float) -> Any:
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        opener = urllib.request.build_opener(_NoRedirectToOtherHost())
        try:
            resp = opener.open(req, timeout=timeout)
            status, resp_headers, raw = resp.status, dict(resp.headers), resp.read(MAX_BODY + 1)
        except urllib.error.HTTPError as exc:
            status, resp_headers, raw = exc.code, dict(exc.headers or {}), exc.read(MAX_BODY + 1)
        except urllib.error.URLError as exc:
            raise ToolError(f"request failed: {exc.reason}") from exc
        truncated = len(raw) > MAX_BODY
        text = raw[:MAX_BODY].decode("utf-8", errors="replace")
        out: dict[str, Any] = {"status": status, "headers": resp_headers, "body": text, "truncated": truncated}
        try:
            out["json"] = json.loads(text) if text and not truncated else None
        except ValueError:
            out["json"] = None
        if status >= 400:
            return ToolResult(ok=False, output=out, error=f"HTTP {status}")
        return out
