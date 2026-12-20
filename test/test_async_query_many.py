import asyncio

import pytest

from datasketch.aio import AsyncMinHashLSH


async def test_query_many_bounded_and_ordered(monkeypatch):
    lsh = AsyncMinHashLSH(params=(2, 4))
    active = peak = 0

    async def query(value):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if value % 2 == 0:
            await asyncio.sleep(0)
        active -= 1
        return [value]

    monkeypatch.setattr(lsh, "query", query)
    assert await lsh.query_many(iter(range(5)), 2) == [[0], [1], [2], [3], [4]]
    assert peak == 2
    assert await lsh.query_many([]) == []
    with pytest.raises(ValueError, match="batch_size"):
        await lsh.query_many([1], 0)


async def test_query_many_drains_siblings_on_failure(monkeypatch):
    lsh = AsyncMinHashLSH(params=(2, 4))
    stopped = asyncio.Event()

    async def query(value):
        if value == 1:
            raise ValueError("invalid sketch")
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(lsh, "query", query)
    sketches = iter(range(3))
    with pytest.raises(ValueError, match="invalid sketch"):
        await lsh.query_many(sketches, 2)
    assert stopped.is_set()
    assert next(sketches) == 2


async def test_cancelling_query_many_stops_inflight_queries(monkeypatch):
    lsh = AsyncMinHashLSH(params=(2, 4))
    started = asyncio.Event()
    active = set()

    async def query(value):
        active.add(value)
        if len(active) == 2:
            started.set()
        try:
            await asyncio.Event().wait()
        finally:
            active.remove(value)

    monkeypatch.setattr(lsh, "query", query)
    task = asyncio.create_task(lsh.query_many(range(3), 2))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not active
