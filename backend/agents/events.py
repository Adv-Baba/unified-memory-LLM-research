"""Per-project async pub/sub event bus with persisted history (ISP: agent event stream only)."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any, AsyncIterator

from .models import AgentEvent
from .repository import AgentRepository

log = logging.getLogger(__name__)


class AgentEventBus:
    def __init__(self, repo: AgentRepository, queue_size: int = 1000) -> None:
        self.repo = repo
        self._subs: dict[str, set[asyncio.Queue]] = defaultdict(set)
        self._queue_size = queue_size

    async def publish(self, project_id: str, type_: str, **data: Any) -> dict[str, Any]:
        return self.publish_nowait(project_id, type_, **data)

    def publish_nowait(self, project_id: str, type_: str, **data: Any) -> dict[str, Any]:
        event = AgentEvent(project_id=project_id, type=type_, data=data)
        try:
            event.seq = self.repo.add_event(event)
        except Exception:  # persistence failure must never break a run
            log.exception("failed to persist agent event")
        payload = event.as_dict()
        for q in list(self._subs.get(project_id, ())):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:  # slow consumer: drop oldest
                try:
                    q.get_nowait()
                    q.put_nowait(payload)
                except Exception:
                    pass
        return payload

    def history(self, project_id: str, since: int = 0, limit: int = 2000) -> list[dict[str, Any]]:
        return [e.as_dict() for e in self.repo.list_events(project_id, since=since, limit=limit)]

    async def subscribe(self, project_id: str, since: int | None = None,
                        heartbeat: float | None = None) -> AsyncIterator[dict[str, Any] | None]:
        """Yield events (replaying history after `since` first). Yields None every `heartbeat` seconds of silence."""
        q: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size)
        self._subs[project_id].add(q)
        try:
            last = 0
            if since is not None:
                for ev in self.history(project_id, since=since):
                    last = max(last, int(ev.get("seq") or 0))
                    yield ev
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=heartbeat) if heartbeat else await q.get()
                except asyncio.TimeoutError:
                    yield None
                    continue
                if ev.get("seq") and int(ev["seq"]) <= last:
                    continue  # already replayed
                yield ev
        finally:
            self._subs[project_id].discard(q)
            if not self._subs[project_id]:
                self._subs.pop(project_id, None)

    def subscriber_count(self, project_id: str) -> int:
        return len(self._subs.get(project_id, ()))
