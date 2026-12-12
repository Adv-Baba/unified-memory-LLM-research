"""EngineManager: singleton lifecycle of the ONE loaded InferenceProvider (Apple Silicon safety rule #1)."""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from typing import Any, Callable

from .inference_queue import InferenceQueue, Priority
from .interfaces import InferenceProvider
from .providers import default_provider_factory, metal_device_info

log = logging.getLogger("tt.engine")

ProviderFactory = Callable[[str, "dict | None", dict], InferenceProvider]


class EngineNotLoaded(RuntimeError):
    def __init__(self, msg: str = "No model is loaded. Load a model from the Model Hub first.") -> None:
        super().__init__(msg)


def clear_metal_cache() -> None:
    """mx.clear_cache() only if mlx was already imported by a real provider (never imports Metal itself)."""
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        try:
            mx.clear_cache()
        except Exception:  # noqa: BLE001
            pass


class EngineManager:
    def __init__(self, settings: Any, provider_factory: ProviderFactory | None = None,
                 queue: InferenceQueue | None = None, model_repository: Any = None):
        self.settings = settings
        self.provider_factory = provider_factory or default_provider_factory(settings)
        self.queue = queue
        self.model_repository = model_repository
        self._provider: InferenceProvider | None = None
        self._lock = asyncio.Lock()
        self._options: dict = {}
        self._model_info: dict | None = None
        self._loading: str | None = None
        self.load_count = 0
        self.last_error: str | None = None

    # ----------------------------------------------------------------- accessors
    def current(self) -> InferenceProvider | None:
        return self._provider

    def require(self) -> InferenceProvider:
        if self._provider is None:
            raise EngineNotLoaded()
        return self._provider

    @property
    def model_id(self) -> str | None:
        return getattr(self._provider, "model_id", None)

    async def _in_worker(self, fn: Callable[[], Any], priority: Priority = Priority.INTERACTIVE) -> Any:
        if self.queue is not None:
            return await self.queue.run(priority, fn)
        return await asyncio.to_thread(fn)

    # ----------------------------------------------------------------- lifecycle
    async def load(self, model_id: str, options: dict | None = None) -> dict:
        options = {k: v for k, v in (options or {}).items() if v is not None}
        async with self._lock:
            info = self.model_repository.get(model_id) if self.model_repository is not None else None
            if info is not None and info.get("supported") is False:
                raise ValueError(info.get("unsupported_reason") or f"Model '{model_id}' is not supported")
            self._loading = model_id
            try:
                if self._provider is not None:  # strict singleton: close + clear previous first
                    await self._close_current()
                t0 = time.perf_counter()
                provider = await self._in_worker(lambda: self.provider_factory(model_id, info, options))
                if not getattr(provider, "load_seconds", None):
                    try:
                        provider.load_seconds = time.perf_counter() - t0  # type: ignore[attr-defined]
                    except Exception:  # noqa: BLE001
                        pass
                self._provider = provider
                self._options = options
                self._model_info = info
                self.load_count += 1
                self.last_error = None
            except Exception as e:
                self.last_error = str(e)
                raise
            finally:
                self._loading = None
        return self.status()

    async def _close_current(self) -> None:
        prov, self._provider = self._provider, None
        self._model_info = None
        if prov is None:
            return

        def _close() -> None:
            try:
                prov.close()
            finally:
                clear_metal_cache()

        await self._in_worker(_close)

    async def unload(self) -> dict:
        async with self._lock:
            await self._close_current()
            self._options = {}
        return self.status()

    async def shutdown(self) -> None:
        try:
            await self.unload()
        finally:
            clear_metal_cache()

    # ----------------------------------------------------------------- hot-slab controls
    def reset_context_warmth(self) -> bool:
        """New Chat: reset context warmth on the warm slab. NEVER reloads the model."""
        p = self._provider
        if p is None:
            return False
        p.reset_context_warmth()
        return True

    async def areset_context_warmth(self) -> bool:
        if self._provider is None:
            return False
        return await self._in_worker(self.reset_context_warmth)

    def flush_cache(self) -> bool:
        p = self._provider
        if p is not None:
            p.flush_cache()
        clear_metal_cache()
        return p is not None

    async def aflush_cache(self) -> bool:
        return await self._in_worker(self.flush_cache)

    # ----------------------------------------------------------------- status
    _dev_cache: dict | None = None

    def _device_info(self) -> dict:
        if self._dev_cache is None:
            self._dev_cache = metal_device_info()
        return self._dev_cache

    def status(self) -> dict:
        p = self._provider
        dev = {} if getattr(self.settings, "mock_engine", False) else self._device_info()
        ws = dev.get("working_set_gb", 0.0)
        limit = getattr(p, "max_um_gb_limit", None)
        if limit is None and ws:
            limit = round(0.85 * ws, 2)
        return {
            "loaded": p is not None,
            "loading": self._loading,
            "model_id": getattr(p, "model_id", None),
            "bits": getattr(p, "bits", None),
            "options": dict(self._options),
            "load_seconds": round(float(getattr(p, "load_seconds", 0.0) or 0.0), 3) if p else None,
            "max_um_gb": getattr(p, "max_um_gb", None) if p else None,
            "max_um_gb_limit": limit,
            "working_set_gb": round(ws, 2) if ws else None,
            "context_length": getattr(p, "context_length", None) if p else None,
            "supports_vision": bool(getattr(p, "supports_vision", False)) if p else False,
            "provider": type(p).__name__ if p else None,
            "last_error": self.last_error,
        }
