"""Dependency-injection container (DIP). Built once in main.create_app(); routes get it via request.app.state.container.

Every attribute is typed against an abstraction where one exists. Sub-systems are wired in main.create_app():

    container = Container(settings=settings)
    container.db = Database(settings.db_path); container.db.migrate()
    container.repos = Repositories(container.db)
    container.engine_manager = EngineManager(settings, provider_factory)
    container.queue = InferenceQueue(); container.queue.start()
    container.model_repository = ModelRepository(settings.models_root)
    container.converter = ConverterService(settings)
    container.resources = ResourceMonitor(container.engine_manager)
    container.approvals = ApprovalBroker()
    container.plugins = PluginRegistry(settings, container.repos, container.approvals)
    container.automation = AutomationScheduler(container)   # runner uses container.chat_service
    container.agents = AgentOrchestrator(container)
    container.chat_service = ChatService(container)          # shared LLM entry point
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import AppSettings


@dataclass
class Container:
    settings: AppSettings
    db: Any = None                 # storage.database.Database
    repos: Any = None              # storage.repositories.Repositories
    engine_manager: Any = None     # core.engine_manager.EngineManager
    queue: Any = None              # core.inference_queue.InferenceQueue
    model_repository: Any = None   # core.model_repository.ModelRepository
    converter: Any = None          # core.converter_service.ConverterService
    resources: Any = None          # core.resource_monitor.ResourceMonitor
    chat_service: Any = None       # core.chat_service.ChatService
    approvals: Any = None          # plugins.approvals.ApprovalBroker
    plugins: Any = None            # plugins.registry.PluginRegistry
    automation: Any = None         # automation.scheduler.AutomationScheduler
    agents: Any = None             # agents.orchestrator.AgentOrchestrator
    api_server: Any = None         # api.openai_routes.ApiServerController
