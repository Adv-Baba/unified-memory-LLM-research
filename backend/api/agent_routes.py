"""Sub-Agent Studio REST + SSE routes (/api/agents/*, /api/projects/*)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from ..container import Container
from .deps import get_container

router = APIRouter()

HEARTBEAT_SECONDS = 15.0


class TemplateIn(BaseModel):
    id: str | None = None
    name: str | None = None
    role: str | None = None
    persona_prompt: str | None = None
    allowed_tools: list[str] | None = None
    max_steps: int | None = Field(default=None, ge=1, le=1000)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    thinking: bool | None = None
    copy_from: str | None = None


class ProjectIn(BaseModel):
    name: str
    brief: str = ""
    team: list[str] = Field(default_factory=list)
    trusted: bool = False


class ProjectPatch(BaseModel):
    trusted: bool | None = None


class GuidanceIn(BaseModel):
    message: str
    agent_id: str | None = None


def _orch(container: Container = Depends(get_container)) -> Any:
    orch = getattr(container, "agents", None)
    if orch is None:
        raise HTTPException(status_code=503, detail="sub-agent orchestrator is not available")
    return orch


def _state_error() -> type:
    from ..agents.orchestrator import ProjectStateError

    return ProjectStateError


async def _call(fn, *args, **kwargs) -> Any:
    ProjectStateError = _state_error()
    try:
        res = fn(*args, **kwargs)
        if asyncio.iscoroutine(res):
            res = await res
        return res
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"not found: {exc.args[0] if exc.args else ''}") from exc
    except ProjectStateError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ------------------------------------------------------------------ templates
@router.get("/api/agents/templates")
async def list_templates(orch: Any = Depends(_orch)) -> list[dict]:
    return orch.list_templates()


@router.get("/api/agents/templates/{template_id}")
async def get_template(template_id: str, orch: Any = Depends(_orch)) -> dict:
    t = orch.get_template(template_id)
    if t is None:
        raise HTTPException(status_code=404, detail="template not found")
    return t


@router.post("/api/agents/templates", status_code=201)
async def create_template(body: TemplateIn, orch: Any = Depends(_orch)) -> dict:
    data = body.model_dump(exclude_none=True)
    if not data.get("copy_from") and not data.get("name"):
        raise HTTPException(status_code=400, detail="name is required")
    return await _call(orch.create_template, data)


@router.put("/api/agents/templates/{template_id}")
async def update_template(template_id: str, body: TemplateIn, orch: Any = Depends(_orch)) -> dict:
    data = body.model_dump(exclude_none=True)
    data.pop("id", None)
    data.pop("copy_from", None)
    t = await _call(orch.update_template, template_id, data)
    if t is None:
        raise HTTPException(status_code=404, detail="template not found")
    return t


@router.delete("/api/agents/templates/{template_id}")
async def delete_template(template_id: str, orch: Any = Depends(_orch)) -> dict:
    if not await _call(orch.delete_template, template_id):
        raise HTTPException(status_code=404, detail="template not found")
    return {"ok": True}


# ------------------------------------------------------------------ projects
@router.get("/api/projects")
async def list_projects(orch: Any = Depends(_orch)) -> list[dict]:
    return orch.list_projects()


@router.post("/api/projects", status_code=201)
async def create_project(body: ProjectIn, orch: Any = Depends(_orch)) -> dict:
    return await _call(orch.create_project, body.name, body.brief, body.team, body.trusted)


@router.patch("/api/projects/{project_id}")
async def update_project(project_id: str, body: ProjectPatch, orch: Any = Depends(_orch)) -> dict:
    return await _call(orch.update_project, project_id, trusted=body.trusted)


@router.get("/api/projects/{project_id}")
async def get_project(project_id: str, orch: Any = Depends(_orch)) -> dict:
    p = orch.get_project(project_id)
    if p is None:
        raise HTTPException(status_code=404, detail="project not found")
    return p


@router.post("/api/projects/{project_id}/start")
async def start_project(project_id: str, orch: Any = Depends(_orch)) -> dict:
    return await _call(orch.start_project, project_id)


@router.post("/api/projects/{project_id}/pause")
async def pause_project(project_id: str, orch: Any = Depends(_orch)) -> dict:
    return await _call(orch.pause_project, project_id)


@router.post("/api/projects/{project_id}/resume")
async def resume_project(project_id: str, orch: Any = Depends(_orch)) -> dict:
    return await _call(orch.resume_project, project_id)


@router.post("/api/projects/{project_id}/stop")
async def stop_project(project_id: str, orch: Any = Depends(_orch)) -> dict:
    return await _call(orch.stop_project, project_id)


@router.post("/api/projects/{project_id}/guidance")
async def project_guidance(project_id: str, body: GuidanceIn, orch: Any = Depends(_orch)) -> dict:
    return await _call(orch.add_guidance, project_id, body.message, body.agent_id)


@router.delete("/api/projects/{project_id}")
async def delete_project(project_id: str, delete_files: bool = False, orch: Any = Depends(_orch)) -> dict:
    await _call(orch.delete_project, project_id, delete_files)
    return {"ok": True}


# ------------------------------------------------------------------ events
@router.get("/api/projects/{project_id}/events")
async def project_events(project_id: str, since: int = 0, orch: Any = Depends(_orch)) -> list[dict]:
    return await _call(orch.events, project_id, since)


@router.get("/api/projects/{project_id}/events/stream")
async def project_events_stream(project_id: str, request: Request, since: int | None = None,
                                orch: Any = Depends(_orch)) -> StreamingResponse:
    if orch.get_project(project_id) is None:
        raise HTTPException(status_code=404, detail="project not found")

    async def gen():
        agen = orch.bus.subscribe(project_id, since=since, heartbeat=HEARTBEAT_SECONDS)
        try:
            yield ": connected\n\n"
            async for ev in agen:
                if await request.is_disconnected():
                    break
                if ev is None:
                    yield ": ping\n\n"
                else:
                    yield f"data: {json.dumps(ev, default=str)}\n\n"
        finally:
            await agen.aclose()

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------ workspace
@router.get("/api/projects/{project_id}/files")
async def project_files(project_id: str, orch: Any = Depends(_orch)) -> list[dict]:
    return await _call(orch.files, project_id)


@router.get("/api/projects/{project_id}/file")
async def project_file(project_id: str, path: str, orch: Any = Depends(_orch)) -> dict:
    from ..agents.workspace import PathEscapeError

    try:
        return orch.read_file(project_id, path)
    except PathEscapeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"file not found: {path}") from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="project not found") from exc


@router.get("/api/projects/{project_id}/diff")
async def project_diff(project_id: str, format: str = "json", against: str = "initial",
                       orch: Any = Depends(_orch)) -> Any:
    if against not in ("initial", "head"):
        raise HTTPException(status_code=400, detail="against must be 'initial' or 'head'")
    diff = await _call(lambda: asyncio.to_thread(orch.diff, project_id, against))
    if format == "text":
        return PlainTextResponse(diff)
    return {"diff": diff}
