"""Plugins, tools, approvals, MCP servers and secrets REST API (see CONTRACT.md "Plugins & MCP")."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ..container import Container
from ..core.interfaces import ToolContext
from .deps import get_container

router = APIRouter()


class PolicyBody(BaseModel):
    policy: str
    tool: str | None = None


class ToolTestBody(BaseModel):
    arguments: dict[str, Any] = Field(default_factory=dict)
    workspace: str | None = None


class McpBody(BaseModel):
    name: str
    transport: str
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)


class ApproveBody(BaseModel):
    approval_id: str
    approved: bool


class SecretBody(BaseModel):
    value: str


def _registry(c: Container) -> Any:
    if c.plugins is None:
        raise HTTPException(503, "plugin registry not available")
    return c.plugins


def _broker(c: Container) -> Any:
    broker = c.approvals or getattr(c.plugins, "approvals", None)
    if broker is None:
        raise HTTPException(503, "approval broker not available")
    return broker


# ------------------------------------------------------------------------------------------- plugins
@router.get("/api/plugins")
async def list_plugins(c: Container = Depends(get_container)) -> list[dict]:
    return _registry(c).list_plugins()


@router.post("/api/plugins/reload")
async def reload_plugins(c: Container = Depends(get_container)) -> dict:
    reg = _registry(c)
    await reg.reload()
    return {"plugins": reg.list_plugins(), "errors": reg.load_errors}


@router.post("/api/plugins/{plugin_id}/enable")
async def enable_plugin(plugin_id: str, c: Container = Depends(get_container)) -> dict:
    try:
        return _registry(c).set_enabled(plugin_id, True)
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip("'\"")) from exc


@router.post("/api/plugins/{plugin_id}/disable")
async def disable_plugin(plugin_id: str, c: Container = Depends(get_container)) -> dict:
    try:
        return _registry(c).set_enabled(plugin_id, False)
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip("'\"")) from exc


@router.put("/api/plugins/{plugin_id}/policy")
async def set_policy(plugin_id: str, body: PolicyBody, c: Container = Depends(get_container)) -> dict:
    try:
        return _registry(c).set_policy(plugin_id, body.policy, body.tool)
    except KeyError as exc:
        raise HTTPException(404, str(exc).strip("'\"")) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


# ------------------------------------------------------------------------------------------- tools
@router.get("/api/tools")
async def list_tools(c: Container = Depends(get_container)) -> list[dict]:
    return [t.openai_schema() | {"plugin_id": t.plugin_id, "destructive": t.destructive}
            for t in _registry(c).list_tools()]


@router.get("/api/tools/approvals")
async def list_approvals(c: Container = Depends(get_container)) -> list[dict]:
    return _broker(c).list_pending()


@router.post("/api/tools/approve")
async def approve(body: ApproveBody, c: Container = Depends(get_container)) -> dict:
    if not _broker(c).resolve(body.approval_id, body.approved):
        raise HTTPException(404, "approval not found or already resolved")
    return {"ok": True, "approval_id": body.approval_id, "approved": body.approved}


@router.get("/api/tools/approvals/stream")
async def approvals_stream(c: Container = Depends(get_container)) -> StreamingResponse:
    broker = _broker(c)

    async def gen():
        sub = broker.open_subscription()
        try:
            for pending in broker.list_pending():
                yield f"data: {json.dumps({'type': 'approval_required', **pending}, default=str)}\n\n"
            while True:
                try:
                    event = await asyncio.wait_for(sub.get(), 15.0)
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                    continue
                yield f"data: {json.dumps(event, default=str)}\n\n"
        finally:
            sub.close()

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@router.post("/api/tools/{name}/test")
async def test_tool(name: str, body: ToolTestBody, c: Container = Depends(get_container)) -> dict:
    """Manual test from the Plugin Hub: the user's click is the approval, but `disabled` is still enforced."""
    reg = _registry(c)
    if reg.resolve_tool(name) is None:
        raise HTTPException(404, f"unknown tool: {name}")
    ctx = ToolContext(workspace=body.workspace or "", caller="chat")
    result = await reg.execute(name, body.arguments, ctx, pre_approved=True)
    return result.as_dict()


# ------------------------------------------------------------------------------------------- MCP
@router.get("/api/mcp")
async def list_mcp(c: Container = Depends(get_container)) -> list[dict]:
    return _registry(c).list_mcp()


@router.post("/api/mcp")
async def add_mcp(body: McpBody, c: Container = Depends(get_container)) -> dict:
    try:
        return await _registry(c).add_mcp(body.model_dump())
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.delete("/api/mcp/{server_id}")
async def delete_mcp(server_id: str, c: Container = Depends(get_container)) -> dict:
    if not await _registry(c).remove_mcp(server_id):
        raise HTTPException(404, "MCP server not found")
    return {"ok": True}


@router.post("/api/mcp/{server_id}/connect")
async def connect_mcp(server_id: str, c: Container = Depends(get_container)) -> dict:
    try:
        return await _registry(c).connect_mcp(server_id)
    except KeyError as exc:
        raise HTTPException(404, "MCP server not found") from exc


# ------------------------------------------------------------------------------------------- secrets
@router.get("/api/secrets")
async def list_secrets(c: Container = Depends(get_container)) -> list[dict]:
    return _registry(c).secrets.list_names()


@router.put("/api/secrets/{name}")
async def put_secret(name: str, body: SecretBody, c: Container = Depends(get_container)) -> dict:
    try:
        _registry(c).secrets.set(name, body.value)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"ok": True, "name": name}


@router.delete("/api/secrets/{name}")
async def delete_secret(name: str, c: Container = Depends(get_container)) -> dict:
    if not _registry(c).secrets.delete(name):
        raise HTTPException(404, "secret not found")
    return {"ok": True}
