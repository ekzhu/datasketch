import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from datasketch import MinHash
from datasketch.aio import AsyncMinHashLSH


@pytest.fixture
def buffered_index():
    index = AsyncMinHashLSH(num_perm=8, params=(2, 4), prepickle=True)
    stores = [Mock(insert=AsyncMock(), empty_buffer=AsyncMock()) for _ in range(3)]
    index.keys, *index.hashtables = stores
    index.keys.has_key = AsyncMock(return_value=False)
    return index, stores


@pytest.mark.parametrize("successful", [None, 0, 1, 2])
async def test_buffered_insert_retry_after_write_error(buffered_index, successful):
    index, stores = buffered_index
    sketch = MinHash(8)
    async with index.insertion_session() as session:
        for i, store in enumerate(stores):
            if i != successful:
                store.insert.side_effect = OSError("write failed")
        with pytest.raises(OSError, match="write failed"):
            await session.insert("a", sketch)
        for store in stores:
            store.insert.side_effect = None
        if successful is None:
            await session.insert("a", sketch)
        with pytest.raises(ValueError, match="already exists"):
            await session.insert("a", sketch)
        await session.insert("b", sketch)


async def test_failed_unchecked_insert_keeps_prior_reservation(buffered_index):
    index, stores = buffered_index
    sketch = MinHash(8)
    async with index.insertion_session() as session:
        await session.insert("a", sketch)
        for store in stores:
            store.insert.side_effect = OSError("write failed")
        with pytest.raises(OSError):
            await session.insert("a", sketch, check_duplication=False)
        with pytest.raises(ValueError, match="already exists"):
            await session.insert("a", sketch)


async def test_failed_insert_waits_for_concurrent_unchecked_write(buffered_index):
    index, stores = buffered_index
    sketch = MinHash(8)
    started = asyncio.Event()
    release = asyncio.Event()

    async def delayed_error(*args, **kwargs):
        started.set()
        await release.wait()
        raise OSError("late failure")

    async with index.insertion_session() as session:
        for store in stores:
            store.insert.side_effect = delayed_error
        attempt = asyncio.create_task(session.insert("a", sketch))
        await started.wait()
        try:
            for store in stores:
                store.insert = AsyncMock()
            await session.insert("a", sketch, check_duplication=False)
        finally:
            release.set()
        with pytest.raises(OSError, match="late failure"):
            await attempt
        with pytest.raises(ValueError, match="already exists"):
            await session.insert("a", sketch)


async def test_cancelled_insert_keeps_reservation(buffered_index):
    index, stores = buffered_index
    sketch = MinHash(8)
    async with index.insertion_session() as session:
        for store in stores:
            store.insert.side_effect = asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await session.insert("a", sketch)
        with pytest.raises(ValueError, match="already exists"):
            await session.insert("a", sketch)
