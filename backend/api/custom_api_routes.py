"""Custom API builder: prompt template + system prompt + params (+ plugins, JSON schema) → `POST /custom/{slug}`."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from ..container import Container
from ..core.chat_service import ToolLoopRunner
from ..core.engine_manager import EngineNotLoaded
from ..core.inference_queue import Priority
from ..core.interfaces import ChatMessage, GenerationMetrics, ToolContext
from ..core.tool_calls import _loose_json
from .deps import get_container
from .openai_routes import api_auth, set_usage
from .studio_routes import params_from, sse, sse_response

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
VAR_RE = re.compile(r"\{\{\s*([A-Za-z_][\w.]*)\s*\}\}")


# =============================================================================== helpers
def render_template(template: str, input_text: str | None, variables: dict | None) -> str:
    variables = dict(variables or {})
    if input_text is not None:
        variables.setdefault("input", input_text)

    def sub(m: re.Match) -> str:
        v = variables.get(m.group(1), "")
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)

    return VAR_RE.sub(sub, template or "{{input}}")


def schema_instruction(schema: dict) -> str:
    return ("Respond ONLY with a single JSON value that conforms to this JSON Schema (no prose, no code fences):\n"
            + json.dumps(schema, ensure_ascii=False))


def parse_json_output(text: str, schema: dict | None) -> tuple[Any, str | None]:
    try:
        parsed = _loose_json(text)
    except ValueError:
        return None, "Model output was not valid JSON"
    if isinstance(schema, dict) and schema.get("type") == "object":
        if not isinstance(parsed, dict):
            return parsed, "Expected a JSON object"
        missing = [k for k in schema.get("required", []) if k not in parsed]
        if missing:
            return parsed, f"Missing required keys: {', '.join(missing)}"
    return parsed, None


def make_snippets(api: dict, base_url: str) -> dict:
    slug = api["slug"]
    url = f"{base_url}/custom/{slug}"
    example_vars = {v: f"<{v}>" for v in sorted(set(VAR_RE.findall(api.get("prompt_template") or ""))) if v != "input"}
    body: dict[str, Any] = {"input": "Hello"}
    if example_vars:
        body["variables"] = example_vars
    body_json = json.dumps(body)
    params = api.get("params") or {}
    system = api.get("system_prompt") or ""
    curl = (f"curl -s {url} \\\n  -H 'Content-Type: application/json' \\\n"
            f"  -H 'Authorization: Bearer $TT_API_KEY' \\\n  -d '{body_json}'")
    python_requests = (
        "import os, requests\n\n"
        f"resp = requests.post(\n    \"{url}\",\n"
        "    headers={\"Authorization\": f\"Bearer {os.environ.get('TT_API_KEY', '')}\"},\n"
        f"    json={json.dumps(body)},\n    timeout=600,\n)\nresp.raise_for_status()\n"
        "data = resp.json()\nprint(data[\"output\"])\n" + ("print(data.get(\"parsed\"))\n" if api.get("output_schema") else "")
    )
    python_openai = (
        "# Equivalent call through the OpenAI-compatible endpoint (same shared model slab)\n"
        "import os\nfrom openai import OpenAI\n\n"
        f"client = OpenAI(base_url=\"{base_url}/v1\", api_key=os.environ.get(\"TT_API_KEY\", \"tt-local\"))\n"
        f"prompt = {json.dumps(api.get('prompt_template') or '{{input}}')}.replace(\"{{{{input}}}}\", \"Hello\")\n"
        "resp = client.chat.completions.create(\n    model=\"local\",\n    messages=[\n"
        + (f"        {{\"role\": \"system\", \"content\": {json.dumps(system)}}},\n" if system else "")
        + "        {\"role\": \"user\", \"content\": prompt},\n    ],\n"
        f"    temperature={params.get('temperature', 0.0)},\n    max_tokens={params.get('max_tokens', 1024)},\n)\n"
        "print(resp.choices[0].message.content)\n"
    )
    typescript = (
        f"const res = await fetch(\"{url}\", {{\n  method: \"POST\",\n"
        "  headers: {\n    \"Content-Type\": \"application/json\",\n"
        "    Authorization: `Bearer ${process.env.TT_API_KEY ?? \"\"}`,\n  },\n"
        f"  body: JSON.stringify({body_json}),\n}});\n"
        "if (!res.ok) throw new Error(`HTTP ${res.status}`);\n"
        "const data: { output: string; parsed?: unknown; usage: Record<string, number> } = await res.json();\n"
        "console.log(data.output);\n"
    )
    return {"curl": curl, "python_openai": python_openai, "python_requests": python_requests, "typescript": typescript}


# =============================================================================== management CRUD
management_router = APIRouter()


class CustomApiBody(BaseModel):
    slug: str | None = None
    name: str | None = None
    description: str | None = None
    system_prompt: str | None = None
    prompt_template: str | None = None
    params: dict[str, Any] | None = None
    allowed_plugins: list[str] | None = None
    output_schema: dict[str, Any] | None = None
    enabled: bool | None = None


def _validate_slug(slug: str | None) -> str:
    if not slug or not SLUG_RE.match(slug):
        raise HTTPException(400, "slug must match ^[a-z0-9][a-z0-9-]{0,63}$")
    return slug


@management_router.get("/api/custom-apis")
def list_apis(c: Container = Depends(get_container)) -> list[dict]:
    return c.repos.custom_apis.list()


@management_router.post("/api/custom-apis")
def create_api(body: CustomApiBody, c: Container = Depends(get_container)) -> dict:
    data = body.model_dump(exclude_unset=True)
    if not data.get("slug") and data.get("name"):
        data["slug"] = re.sub(r"[^a-z0-9]+", "-", data["name"].lower()).strip("-")[:64]
    _validate_slug(data.get("slug"))
    try:
        return c.repos.custom_apis.create(data)
    except sqlite3.IntegrityError as e:
        raise HTTPException(409, f"slug '{data['slug']}' already exists") from e


@management_router.get("/api/custom-apis/{api_id}")
def get_api(api_id: str, c: Container = Depends(get_container)) -> dict:
    api = c.repos.custom_apis.get(api_id)
    if not api:
        raise HTTPException(404, "Custom API not found")
    return api


@management_router.put("/api/custom-apis/{api_id}")
def update_api(api_id: str, body: CustomApiBody, c: Container = Depends(get_container)) -> dict:
    data = body.model_dump(exclude_unset=True)
    if "slug" in data:
        _validate_slug(data["slug"])
    try:
        api = c.repos.custom_apis.update(api_id, data)
    except sqlite3.IntegrityError as e:
        raise HTTPException(409, "slug already exists") from e
    if not api:
        raise HTTPException(404, "Custom API not found")
    return api


@management_router.delete("/api/custom-apis/{api_id}")
def delete_api(api_id: str, c: Container = Depends(get_container)) -> dict:
    if not c.repos.custom_apis.delete(api_id):
        raise HTTPException(404, "Custom API not found")
    return {"ok": True}


@management_router.get("/api/custom-apis/{api_id}/snippets")
def snippets(api_id: str, c: Container = Depends(get_container)) -> dict:
    api = c.repos.custom_apis.get(api_id)
    if not api:
        raise HTTPException(404, "Custom API not found")
    base = c.api_server.public()["url"] if c.api_server else f"http://{c.settings.host}:{c.settings.port}"
    return make_snippets(api, base)


# =============================================================================== public endpoint
public_router = APIRouter()


class InvokeBody(BaseModel):
    input: str | None = None
    variables: dict[str, Any] = Field(default_factory=dict)
    stream: bool = False


@public_router.post("/custom/{slug}")
async def invoke(slug: str, body: InvokeBody, request: Request, c: Container = Depends(get_container),
                 _key: Any = Depends(api_auth)):
    api = c.repos.custom_apis.get_by_slug(slug)
    if not api or not api.get("enabled"):
        raise HTTPException(404, f"Custom API '{slug}' not found")
    if c.engine_manager.current() is None:
        raise HTTPException(409, "No model is loaded")
    schema = api.get("output_schema")
    system = api.get("system_prompt") or ""
    if schema:
        system = (system + "\n\n" if system else "") + schema_instruction(schema)
    messages: list[ChatMessage] = []
    if system:
        messages.append(ChatMessage(role="system", content=system))
    messages.append(ChatMessage(role="user", content=render_template(api.get("prompt_template"), body.input,
                                                                      body.variables)))
    params = params_from(api.get("params"), default_max=1024)
    tools = None
    if api.get("allowed_plugins") and c.plugins is not None:
        tools = c.plugins.list_tools(allowed=api["allowed_plugins"]) or None
    workspace = Path(c.settings.workspace_root) / "custom-apis" / slug
    workspace.mkdir(parents=True, exist_ok=True)
    runner = ToolLoopRunner(c.chat_service, c.plugins if tools else None)
    ctx = ToolContext(workspace=str(workspace), caller="api")
    cancel = asyncio.Event()

    def result_payload(final: dict) -> dict:
        m: GenerationMetrics = final["metrics"]
        out: dict[str, Any] = {"output": final["content"],
                               "usage": {"prompt_tokens": m.prompt_tokens, "completion_tokens": m.tokens_generated,
                                         "total_tokens": m.prompt_tokens + m.tokens_generated},
                               "metrics": m.as_dict(), "version": api["version"]}
        if final.get("reasoning"):
            out["reasoning"] = final["reasoning"]
        if final.get("tool_calls"):
            out["tool_calls"] = final["tool_calls"]
        if schema:
            parsed, err = parse_json_output(final["content"], schema)
            out["parsed"] = parsed
            if err:
                out["parse_error"] = err
        return out

    if not body.stream:
        final: dict | None = None
        try:
            async for ev in runner.run(messages, params, Priority.API, tools, ctx, cancel):
                if ev["type"] == "final":
                    final = ev
        except EngineNotLoaded as e:
            raise HTTPException(409, str(e)) from e
        finally:
            cancel.set()
        assert final is not None
        set_usage(request, final["metrics"])
        return result_payload(final)

    async def gen() -> AsyncIterator[str]:
        try:
            async for ev in runner.run(messages, params, Priority.API, tools, ctx, cancel):
                if ev["type"] == "final":
                    set_usage(request, ev["metrics"])
                    yield sse({"type": "done", **result_payload(ev)})
                else:
                    yield sse(ev)
        except Exception as e:  # noqa: BLE001
            yield sse({"type": "error", "message": str(e)})
        finally:
            cancel.set()

    return sse_response(gen())


router = APIRouter()
router.include_router(management_router)
router.include_router(public_router)
