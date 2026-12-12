"""Priority inference queue: ONE worker thread executes all Metal work serially.

Interactive Chat > API Requests > Sub-Agent Turns > Background Automations. Lower value = higher priority;
equal priorities are FIFO. Cancelling a stream (event set, consumer `aclose()`, or client disconnect) closes
the synchronous generator in the worker thread so the provider's `finally` cleanup runs.
"""

from __future__ import annotations

import asyncio
import itertools
import logging
import queue as _queue
import threading
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, AsyncIterator, Callable, Iterator, TypeVar

log = logging.getLogger("tt.queue")
T = TypeVar("T")


class Priority(IntEnum):
    INTERACTIVE = 0
    API = 1
    AGENT = 2
    AUTOMATION = 3


class QueueStopped(RuntimeError):
    pass


@dataclass
class _Job:
    kind: str  # "run" | "stream"
    fn: Callable[[], Any]
    loop: asyncio.AbstractEventLoop
    priority: int
    out: asyncio.Queue | None = None
    future: asyncio.Future | None = None
    cancelled: threading.Event = field(default_factory=threading.Event)

    def post(self, item: tuple[str, Any]) -> None:
        try:
            self.loop.call_soon_threadsafe(self.out.put_nowait, item)  # type: ignore[union-attr]
        except RuntimeError:  # loop closed
            self.cancelled.set()

    def resolve(self, value: Any = None, error: BaseException | None = None) -> None:
        def _set() -> None:
            fut = self.future
            if fut is None or fut.done():
                return
            if isinstance(error, asyncio.CancelledError):
                fut.cancel()
            elif error is not None:
                fut.set_exception(error)
            else:
                fut.set_result(value)

        try:
            self.loop.call_soon_threadsafe(_set)
        except RuntimeError:
            pass


_STOP = object()


class InferenceQueue:
    def __init__(self) -> None:
        self._q: _queue.PriorityQueue = _queue.PriorityQueue()
        self._seq = itertools.count()
        self._thread: threading.Thread | None = None
        self._busy = threading.Event()
        self._current_priority: int | None = None
        self._lock = threading.Lock()
        self.completed = 0

    # ----------------------------------------------------------------- lifecycle
    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._worker, name="tt-inference-worker", daemon=True)
            self._thread.start()

    async def stop(self) -> None:
        t = self._thread
        if not t or not t.is_alive():
            return
        self._q.put((-1, -1, _STOP))
        await asyncio.to_thread(t.join, 10.0)
        self._thread = None

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # ----------------------------------------------------------------- observability
    def depth(self) -> int:
        """Jobs waiting (not counting the one currently executing)."""
        return self._q.qsize()

    @property
    def busy(self) -> bool:
        return self._busy.is_set()

    def status(self) -> dict:
        return {"depth": self.depth(), "busy": self.busy, "current_priority": self._current_priority,
                "completed": self.completed}

    # ----------------------------------------------------------------- submission
    def _submit(self, job: _Job) -> None:
        if not self.running:
            self.start()
        self._q.put((int(job.priority), next(self._seq), job))

    async def run(self, priority: Priority | int, fn: Callable[[], T]) -> T:
        loop = asyncio.get_running_loop()
        job = _Job(kind="run", fn=fn, loop=loop, priority=int(priority), future=loop.create_future())
        self._submit(job)
        try:
            return await job.future  # type: ignore[misc]
        except asyncio.CancelledError:
            job.cancelled.set()
            raise

    async def stream(self, priority: Priority | int, fn: Callable[[], Iterator[str]],
                     cancel: asyncio.Event | None = None) -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        job = _Job(kind="stream", fn=fn, loop=loop, priority=int(priority), out=asyncio.Queue())
        self._submit(job)

        watcher: asyncio.Task | None = None
        if cancel is not None:
            async def _watch() -> None:
                await cancel.wait()
                job.cancelled.set()
                job.out.put_nowait(("cancelled", None))  # type: ignore[union-attr]

            watcher = asyncio.create_task(_watch())
        try:
            while True:
                kind, payload = await job.out.get()  # type: ignore[union-attr]
                if kind == "chunk":
                    yield payload
                elif kind == "error":
                    raise payload
                else:  # "end" | "cancelled"
                    break
        finally:
            job.cancelled.set()
            if watcher is not None:
                watcher.cancel()

    # ----------------------------------------------------------------- worker
    def _worker(self) -> None:
        while True:
            prio, _, job = self._q.get()
            if job is _STOP:
                break
            if job.cancelled.is_set():
                if job.kind == "stream":
                    job.post(("cancelled", None))
                else:
                    job.resolve(error=asyncio.CancelledError())
                continue
            self._busy.set()
            self._current_priority = prio
            try:
                if job.kind == "run":
                    self._exec_run(job)
                else:
                    self._exec_stream(job)
            finally:
                self._busy.clear()
                self._current_priority = None
                self.completed += 1

    @staticmethod
    def _exec_run(job: _Job) -> None:
        try:
            job.resolve(value=job.fn())
        except BaseException as e:  # noqa: BLE001 - forwarded to awaiting coroutine
            job.resolve(error=e)

    @staticmethod
    def _exec_stream(job: _Job) -> None:
        gen = None
        try:
            gen = job.fn()
            for chunk in gen:
                if job.cancelled.is_set():
                    break
                job.post(("chunk", chunk))
            job.post(("end", None))
        except BaseException as e:  # noqa: BLE001
            log.exception("stream job failed")
            job.post(("error", e))
        finally:
            if gen is not None and hasattr(gen, "close"):
                try:
                    gen.close()  # triggers provider `finally` cleanup (reset_transient + clear_cache)
                except Exception:  # pragma: no cover
                    log.exception("generator close failed")
