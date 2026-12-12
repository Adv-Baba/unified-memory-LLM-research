"""Automation Studio REST API (see CONTRACT.md "Automations")."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, Body, Depends, HTTPException, Request
from fastapi.responses import Response
from pydantic import BaseModel

from ..automation.models import WorkflowValidationError
from ..container import Container
from .deps import get_container

router = APIRouter()


class ImportBody(BaseModel):
    content: str | dict


class RunBody(BaseModel):
    payload: Any = None


def _sched(c: Container) -> Any:
    if c.automation is None:
        raise HTTPException(503, "automation scheduler not available")
    return c.automation


def _not_found(exc: KeyError) -> HTTPException:
    return HTTPException(404, str(exc).strip("'\""))


@router.get("/api/automations")
async def list_workflows(c: Container = Depends(get_container)) -> list[dict]:
    return _sched(c).list_workflows()


@router.post("/api/automations")
async def create_workflow(data: dict = Body(...), c: Container = Depends(get_container)) -> dict:
    try:
        return _sched(c).create_workflow(data)
    except (WorkflowValidationError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/api/automations/import")
async def import_workflow(body: ImportBody, c: Container = Depends(get_container)) -> dict:
    try:
        return _sched(c).import_workflow(body.content)
    except (WorkflowValidationError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/api/automations/{workflow_id}")
async def get_workflow(workflow_id: str, c: Container = Depends(get_container)) -> dict:
    try:
        return _sched(c).get_workflow(workflow_id).to_dict()
    except KeyError as exc:
        raise _not_found(exc) from exc


@router.put("/api/automations/{workflow_id}")
async def update_workflow(workflow_id: str, data: dict = Body(...), c: Container = Depends(get_container)) -> dict:
    try:
        return _sched(c).update_workflow(workflow_id, data)
    except KeyError as exc:
        raise _not_found(exc) from exc
    except (WorkflowValidationError, ValueError) as exc:
        raise HTTPException(400, str(exc)) from exc


@router.delete("/api/automations/{workflow_id}")
async def delete_workflow(workflow_id: str, c: Container = Depends(get_container)) -> dict:
    if not await _sched(c).delete_workflow(workflow_id):
        raise HTTPException(404, "workflow not found")
    return {"ok": True}


@router.post("/api/automations/{workflow_id}/run")
async def run_workflow(workflow_id: str, body: RunBody | None = None, c: Container = Depends(get_container)) -> dict:
    try:
        run_id = await _sched(c).run_now(workflow_id, "manual", body.payload if body else None)
    except KeyError as exc:
        raise _not_found(exc) from exc
    return {"run_id": run_id, "id": run_id}


@router.post("/api/automations/{workflow_id}/pause")
async def pause_workflow(workflow_id: str, c: Container = Depends(get_container)) -> dict:
    try:
        return _sched(c).pause(workflow_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@router.post("/api/automations/{workflow_id}/resume")
async def resume_workflow(workflow_id: str, c: Container = Depends(get_container)) -> dict:
    try:
        return _sched(c).resume(workflow_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@router.get("/api/automations/{workflow_id}/runs")
async def list_runs(workflow_id: str, limit: int = 50, c: Container = Depends(get_container)) -> list[dict]:
    try:
        return _sched(c).list_runs(workflow_id, limit)
    except KeyError as exc:
        raise _not_found(exc) from exc


@router.get("/api/automations/{workflow_id}/export")
async def export_workflow(workflow_id: str, format: str = "json", c: Container = Depends(get_container)) -> Response:
    if format not in ("json", "yaml"):
        raise HTTPException(400, "format must be json or yaml")
    try:
        sched = _sched(c)
        text = sched.export_workflow(workflow_id, format)
        name = sched.get_workflow(workflow_id).name
    except KeyError as exc:
        raise _not_found(exc) from exc
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in name).strip("-") or "workflow"
    media = "application/json" if format == "json" else "application/yaml"
    return Response(text, media_type=media,
                    headers={"Content-Disposition": f'attachment; filename="{safe}.{format}"'})


@router.get("/api/runs/{run_id}")
async def get_run(run_id: str, c: Container = Depends(get_container)) -> dict:
    try:
        return _sched(c).get_run(run_id)
    except KeyError as exc:
        raise _not_found(exc) from exc


@router.post("/api/runs/{run_id}/retry")
async def retry_run(run_id: str, c: Container = Depends(get_container)) -> dict:
    try:
        new_id = await _sched(c).retry(run_id)
    except KeyError as exc:
        raise _not_found(exc) from exc
    return {"run_id": new_id, "id": new_id}


@router.post("/api/runs/{run_id}/cancel")
async def cancel_run(run_id: str, c: Container = Depends(get_container)) -> dict:
    sched = _sched(c)
    try:
        sched.get_run(run_id)
    except KeyError as exc:
        raise _not_found(exc) from exc
    cancelled = await sched.cancel_run(run_id)
    return {"ok": True, "cancelled": cancelled, "run": sched.get_run(run_id)}


@router.post("/api/webhooks/{workflow_id}")
async def webhook(workflow_id: str, request: Request, c: Container = Depends(get_container)) -> dict:
    raw = await request.body()
    payload: Any
    if not raw:
        payload = None
    else:
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = raw.decode("utf-8", "replace")
    token = request.headers.get("x-webhook-token") or request.query_params.get("token")
    try:
        run_id = await _sched(c).fire_webhook(workflow_id, payload, token)
    except KeyError as exc:
        raise _not_found(exc) from exc
    except PermissionError as exc:
        raise HTTPException(401, str(exc)) from exc
    except WorkflowValidationError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"run_id": run_id, "id": run_id}
