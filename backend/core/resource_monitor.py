"""ResourceMonitor: read-only telemetry snapshot (engine stats + last generation metrics + process/Metal)."""

from __future__ import annotations

import os
import resource
import subprocess
import sys
import time
from typing import Any

from .interfaces import GenerationMetrics


def _metal_memory() -> tuple[float, float]:
    """(active_gb, limit_gb) — only if mlx was already imported by the real provider."""
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return 0.0, 0.0
    active = 0.0
    try:
        fn = getattr(mx, "get_active_memory", None) or mx.metal.get_active_memory
        active = float(fn()) / 1e9
    except Exception:  # noqa: BLE001
        pass
    limit = 0.0
    try:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        limit = float(info.get("max_recommended_working_set_size", 0)) / 1e9
    except Exception:  # noqa: BLE001
        pass
    return active, limit


class ResourceMonitor:
    RSS_TTL = 2.0

    def __init__(self, engine_manager: Any, queue: Any = None):
        self.engine_manager = engine_manager
        self.queue = queue
        self.last_metrics = GenerationMetrics()
        self.context_used = 0
        self.context_max = 0
        self._rss_cache: tuple[float, float] = (0.0, 0.0)

    def record(self, metrics: GenerationMetrics | None, context_used: int | None = None,
               context_max: int | None = None) -> None:
        if metrics is not None:
            self.last_metrics = metrics
        if context_used is not None:
            self.context_used = int(context_used)
        if context_max is not None:
            self.context_max = int(context_max)

    def reset_context(self, context_max: int | None = None) -> None:
        self.context_used = 0
        if context_max:
            self.context_max = int(context_max)

    def _rss_gb(self) -> float:
        ts, val = self._rss_cache
        now = time.monotonic()
        if now - ts < self.RSS_TTL and val:
            return val
        rss = 0.0
        try:
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())], capture_output=True, text=True,
                                 timeout=1.0).stdout.strip()
            rss = int(out) * 1024 / 1e9 if out else 0.0
        except Exception:  # noqa: BLE001
            pass
        if not rss:  # fallback: peak RSS (bytes on macOS)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss = peak / 1e9 if sys.platform == "darwin" else peak * 1024 / 1e9
        self._rss_cache = (now, rss)
        return rss

    def snapshot(self) -> dict:
        em = self.engine_manager
        p = em.current() if em is not None else None
        stats: dict = {}
        if p is not None:
            try:
                stats = p.stats() or {}
            except Exception:  # noqa: BLE001
                stats = {}
        m = self.last_metrics
        active, limit = _metal_memory()
        try:
            load = os.getloadavg()[0]
        except OSError:
            load = 0.0
        ctx_max = self.context_max or (getattr(p, "context_length", 0) if p else 0) or 0
        q = self.queue
        return {
            "decode_tps": round(m.tokens_per_second, 2),
            "prefill_tps": round(m.prefill_tokens_per_second, 2),
            "reuse_pct": round(m.reuse_pct, 2),
            "ssd_mb_per_token": round(m.ssd_mb_per_token, 3),
            "loaded_experts": int(stats.get("loaded_experts", 0) or 0),
            "total_experts": int(stats.get("total_experts", 0) or 0),
            "slab_gb": round(float(stats.get("slab_gb", stats.get("um_gb", 0.0)) or 0.0), 3),
            "active_metal_gb": round(active, 3),
            "metal_limit_gb": round(limit, 3),
            "metal_pct": round(active / limit * 100.0, 2) if limit else 0.0,
            "rss_gb": round(self._rss_gb(), 3),
            "cpu_load": round(load, 2),
            "context_used": self.context_used,
            "context_max": ctx_max,
            "model_id": getattr(p, "model_id", None) if p else None,
            "bits": getattr(p, "bits", None) if p else None,
            "queue_depth": q.depth() if q is not None else 0,
            "busy": bool(q.busy) if q is not None else False,
            "tokens_generated": m.tokens_generated,
            "prompt_tokens": m.prompt_tokens,
            "ts": time.time(),
        }
