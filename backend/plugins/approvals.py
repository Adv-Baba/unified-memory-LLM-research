"""ApprovalBroker: interactive human-in-the-loop approval of tool calls (SRP).

Every tool call whose policy is ``ask`` creates an :class:`Approval` whose ``future`` resolves to
``True`` (approved) or ``False`` (denied / timed out).  UI clients observe pending approvals through
``subscribe()`` (pub/sub, one asyncio.Queue per subscriber) or poll ``list_pending()``.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator


@dataclass
class Approval:
    id: str
    tool: str
    arguments: dict[str, Any]
    caller: str
    context: dict[str, Any]
    created_at: float
    future: asyncio.Future
    status: str = "pending"  # pending | approved | denied | timeout

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "approval_id": self.id,
            "tool": self.tool,
            "name": self.tool,
            "arguments": self.arguments,
            "caller": self.caller,
            "context": self.context,
            "created_at": self.created_at,
            "status": self.status,
        }


class Subscription:
    """A single subscriber's event queue. Use as an async iterator or call ``get()`` directly."""

    def __init__(self, broker: "ApprovalBroker") -> None:
        self._broker = broker
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=1000)

    async def get(self) -> dict[str, Any]:
        return await self.queue.get()

    def close(self) -> None:
        self._broker._subscribers.discard(self)

    def __enter__(self) -> "Subscription":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


class ApprovalBroker:
    def __init__(self) -> None:
        self._pending: dict[str, Approval] = {}
        self._subscribers: set[Subscription] = set()

    # ------------------------------------------------------------------ lifecycle of an approval
    def create(self, tool: str, arguments: dict, caller: str, context: dict | None = None) -> Approval:
        loop = asyncio.get_running_loop()
        approval = Approval(
            id=uuid.uuid4().hex,
            tool=tool,
            arguments=dict(arguments or {}),
            caller=caller,
            context=dict(context or {}),
            created_at=time.time(),
            future=loop.create_future(),
        )
        self._pending[approval.id] = approval
        self._publish({"type": "approval_required", **approval.as_dict()})
        return approval

    def resolve(self, approval_id: str, approved: bool, *, reason: str | None = None) -> bool:
        approval = self._pending.pop(approval_id, None)
        if approval is None:
            return False
        approval.status = reason or ("approved" if approved else "denied")
        if not approval.future.done():
            approval.future.set_result(bool(approved))
        self._publish({"type": "approval_resolved", "approval_id": approval_id, "id": approval_id,
                       "approved": bool(approved), "status": approval.status, "tool": approval.tool})
        return True

    async def wait(self, approval: Approval, timeout: float | None = 300.0) -> bool:
        """Await a decision; on timeout the approval is resolved as denied (status ``timeout``)."""
        try:
            return bool(await asyncio.wait_for(asyncio.shield(approval.future), timeout))
        except asyncio.TimeoutError:
            self.resolve(approval.id, False, reason="timeout")
            return False
        except asyncio.CancelledError:
            self.resolve(approval.id, False, reason="cancelled")
            raise

    def get(self, approval_id: str) -> Approval | None:
        return self._pending.get(approval_id)

    def list_pending(self) -> list[dict]:
        return [a.as_dict() for a in sorted(self._pending.values(), key=lambda a: a.created_at)]

    def cancel_all(self) -> None:
        for approval_id in list(self._pending):
            self.resolve(approval_id, False, reason="cancelled")

    # ------------------------------------------------------------------ pub/sub
    def open_subscription(self) -> Subscription:
        sub = Subscription(self)
        self._subscribers.add(sub)
        return sub

    async def subscribe(self) -> AsyncIterator[dict]:
        sub = self.open_subscription()
        try:
            while True:
                yield await sub.get()
        finally:
            sub.close()

    def _publish(self, event: dict) -> None:
        for sub in list(self._subscribers):
            try:
                sub.queue.put_nowait(event)
            except asyncio.QueueFull:  # slow consumer: drop oldest
                try:
                    sub.queue.get_nowait()
                    sub.queue.put_nowait(event)
                except Exception:
                    pass
