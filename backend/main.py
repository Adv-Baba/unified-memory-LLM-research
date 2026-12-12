"""Tt aiStudio sidecar bootstrap: builds the DI container, wires routers, serves the SPA, graceful Metal cleanup.

Run from the folder that contains `backend/`: `python -m backend.main`
"""

from __future__ import annotations

import importlib
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .config import AppSettings
from .container import Container
from .core.chat_service import ChatService
from .core.converter_service import ConverterService
from .core.engine_manager import EngineManager, clear_metal_cache
from .core.inference_queue import InferenceQueue
from .core.model_repository import ModelRepository
from .core.resource_monitor import ResourceMonitor
from .storage.database import Database
from .storage.repositories import Repositories

log = logging.getLogger("tt.main")

RESERVED_PREFIXES = ("api/", "v1/", "custom/")
RESERVED_EXACT = {"api", "v1", "custom", "health", "stats", "docs", "redoc", "openapi.json"}
DEV_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173", "http://127.0.0.1:7860", "http://localhost:7860",
               "tauri://localhost", "http://tauri.localhost"]


def _optional(module: str, attr: str) -> Any | None:
    """Import an optional sibling subsystem (plugins/automation/agents) without breaking CORE if it's missing."""
    try:
        mod = importlib.import_module(f"{__package__}.{module}")
        return getattr(mod, attr)
    except Exception as e:  # noqa: BLE001 - ImportError or a half-built module
        log.warning("Optional component %s.%s unavailable: %s", module, attr, e)
        return None


def _construct(name: str, factory: Any, *args: Any) -> Any | None:
    if factory is None:
        return None
    try:
        return factory(*args)
    except Exception as e:  # noqa: BLE001
        log.warning("Could not construct %s: %s", name, e)
        return None


async def _call(obj: Any, method: str) -> None:
    fn = getattr(obj, method, None) if obj is not None else None
    if fn is None:
        return
    try:
        res = fn()
        if hasattr(res, "__await__"):
            await res
    except Exception as e:  # noqa: BLE001
        log.warning("%s.%s() failed: %s", type(obj).__name__, method, e)


def build_container(settings: AppSettings, optional_subsystems: bool = True) -> Container:
    settings.ensure_dirs()
    c = Container(settings=settings)
    c.db = Database(settings.db_path)
    c.db.migrate()
    c.repos = Repositories(c.db)
    c.queue = InferenceQueue()
    c.model_repository = ModelRepository(settings.models_root, include_mock=bool(settings.mock_engine))
    c.engine_manager = EngineManager(settings, queue=c.queue, model_repository=c.model_repository)
    c.converter = ConverterService(settings)
    c.resources = ResourceMonitor(c.engine_manager, c.queue)
    c.chat_service = ChatService(c)

    from .api.openai_routes import ApiServerController  # noqa: PLC0415

    c.api_server = ApiServerController(c)

    if optional_subsystems:
        broker_cls = _optional("plugins.approvals", "ApprovalBroker")
        c.approvals = _construct("ApprovalBroker", broker_cls)
        registry_cls = _optional("plugins.registry", "PluginRegistry")
        c.plugins = _construct("PluginRegistry", registry_cls, settings, c.repos, c.approvals)
        c.automation = _construct("AutomationScheduler", _optional("automation.scheduler", "AutomationScheduler"), c)
        c.agents = _construct("AgentOrchestrator", _optional("agents.orchestrator", "AgentOrchestrator"), c)
    return c


def _mount_spa(app: FastAPI, dist: Path) -> None:
    index = dist / "index.html"

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str):  # noqa: ANN202
        if full_path in RESERVED_EXACT or full_path.startswith(RESERVED_PREFIXES):
            raise HTTPException(404, "Not Found")
        if not index.exists():
            raise HTTPException(404, "Frontend not built (run `npm run build` in frontend/)")
        if full_path:
            candidate = (dist / full_path).resolve()
            if dist.resolve() in candidate.parents and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index)


def create_app(settings: AppSettings | None = None, *, optional_subsystems: bool = True) -> FastAPI:
    settings = settings or AppSettings()
    container = build_container(settings, optional_subsystems=optional_subsystems)

    from .core.remote_access import BonjourAdvertiser, remote_enabled  # noqa: PLC0415

    @asynccontextmanager
    async def lifespan(app: FastAPI):  # noqa: ANN202
        container.queue.start()
        for comp in (container.plugins, container.automation, container.agents):
            await _call(comp, "start")
        await container.api_server.startup()
        bonjour = None
        if remote_enabled(settings.host):
            bonjour = BonjourAdvertiser(settings.port)
            bonjour.start()
            log.info("Remote access ON — pair iOS devices with token from GET /api/remote (on this Mac)")
        log.info("Tt aiStudio ready on http://%s:%s (mock_engine=%s)", settings.host, settings.port,
                 settings.mock_engine)
        try:
            yield
        finally:
            if bonjour:
                bonjour.stop()
            await _call(container.api_server, "stop")
            for comp in (container.agents, container.automation, container.plugins):
                await _call(comp, "stop")
            await _call(container.converter, "shutdown")
            await _call(container.engine_manager, "shutdown")  # engine.close() + mx.clear_cache()
            await container.queue.stop()
            clear_metal_cache()
            container.db.close()

    app = FastAPI(title="Tt aiStudio", version="1.0", lifespan=lifespan)
    app.state.container = container
    app.state.tt_api_server = False

    from .api import custom_api_routes, openai_routes, remote_routes, studio_routes  # noqa: PLC0415
    from .core.remote_access import RemoteAccessMiddleware, StudioTokenStore  # noqa: PLC0415
    from .api.openai_routes import RequestLogMiddleware  # noqa: PLC0415

    app.include_router(studio_routes.router)
    app.include_router(openai_routes.router)
    app.include_router(custom_api_routes.router)
    if optional_subsystems:
        for mod in ("api.plugin_routes", "api.automation_routes", "api.agent_routes"):
            r = _optional(mod, "router")
            if r is not None:
                app.include_router(r)

    app.include_router(remote_routes.router)
    app.state.studio_tokens = StudioTokenStore(settings.data_dir)
    app.add_middleware(RequestLogMiddleware)
    app.add_middleware(RemoteAccessMiddleware, store=app.state.studio_tokens)
    extra = [o for o in os.environ.get("TT_CORS_ORIGINS", "").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=DEV_ORIGINS + extra, allow_credentials=True,
                       allow_methods=["*"], allow_headers=["*"])
    if Path(settings.frontend_dist).is_dir():
        _mount_spa(app, Path(settings.frontend_dist))
    return app


def main() -> None:
    import uvicorn  # noqa: PLC0415

    logging.basicConfig(level=os.environ.get("TT_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = AppSettings()
    app = create_app(settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info", timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
