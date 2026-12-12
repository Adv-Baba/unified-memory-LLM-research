import asyncio
import threading

import pytest

from backend.core.inference_queue import InferenceQueue, Priority


def test_priority_ordering():
    async def main():
        q = InferenceQueue()
        q.start()
        gate = threading.Event()
        order: list[str] = []
        blocker = asyncio.create_task(q.run(Priority.INTERACTIVE, lambda: gate.wait(5)))
        await asyncio.sleep(0.05)  # worker now busy on blocker
        tasks = [
            asyncio.create_task(q.run(Priority.AUTOMATION, lambda: order.append("automation"))),
            asyncio.create_task(q.run(Priority.AGENT, lambda: order.append("agent"))),
            asyncio.create_task(q.run(Priority.API, lambda: order.append("api"))),
            asyncio.create_task(q.run(Priority.INTERACTIVE, lambda: order.append("interactive"))),
        ]
        await asyncio.sleep(0.05)
        assert q.depth() == 4 and q.busy
        gate.set()
        await asyncio.gather(blocker, *tasks)
        await q.stop()
        return order

    assert asyncio.run(main()) == ["interactive", "api", "agent", "automation"]


def test_run_returns_value_and_propagates_errors():
    async def main():
        q = InferenceQueue()
        assert await q.run(Priority.API, lambda: 41 + 1) == 42

        def boom():
            raise ValueError("nope")

        with pytest.raises(ValueError):
            await q.run(Priority.API, boom)
        await q.stop()

    asyncio.run(main())


def test_stream_cancel_closes_generator():
    state = {"closed": False, "produced": 0}

    def gen():
        try:
            for i in range(10_000):
                state["produced"] += 1
                import time
                time.sleep(0.002)
                yield str(i)
        finally:
            state["closed"] = True

    async def main():
        q = InferenceQueue()
        cancel = asyncio.Event()
        got = []
        async for chunk in q.stream(Priority.INTERACTIVE, gen, cancel=cancel):
            got.append(chunk)
            if len(got) == 3:
                cancel.set()
        # wait for worker to observe the cancellation
        for _ in range(100):
            if state["closed"]:
                break
            await asyncio.sleep(0.01)
        await q.stop()
        return got

    got = asyncio.run(main())
    assert len(got) >= 3
    assert state["closed"] is True
    assert state["produced"] < 10_000


def test_stream_aclose_closes_generator():
    state = {"closed": False}

    def gen():
        try:
            while True:
                import time
                time.sleep(0.002)
                yield "x"
        finally:
            state["closed"] = True

    async def main():
        q = InferenceQueue()
        agen = q.stream(Priority.API, gen)
        assert await agen.__anext__() == "x"
        await agen.aclose()
        for _ in range(100):
            if state["closed"]:
                break
            await asyncio.sleep(0.01)
        await q.stop()

    asyncio.run(main())
    assert state["closed"]


def test_cancelled_before_start_is_skipped():
    ran = []

    async def main():
        q = InferenceQueue()
        gate = threading.Event()
        blocker = asyncio.create_task(q.run(Priority.INTERACTIVE, lambda: gate.wait(5)))
        await asyncio.sleep(0.05)
        cancel = asyncio.Event()
        cancel.set()

        def gen():
            ran.append(True)
            yield "never"

        out = [c async for c in q.stream(Priority.AUTOMATION, gen, cancel=cancel)]
        gate.set()
        await blocker
        await asyncio.sleep(0.05)
        await q.stop()
        return out

    assert asyncio.run(main()) == []
    assert ran == []
