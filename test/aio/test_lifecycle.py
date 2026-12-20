import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from datasketch.aio import AsyncMinHashLSH


@pytest.fixture
def handles(monkeypatch):
    opened = []

    async def open_storage(config, name):
        storage = Mock(close=AsyncMock())
        opened.append((name, storage))
        return storage

    monkeypatch.setattr("datasketch.aio.lsh.async_unordered_storage", open_storage)
    monkeypatch.setattr("datasketch.aio.lsh.async_ordered_storage", open_storage)
    return opened


async def test_close_before_open(handles):
    lsh = AsyncMinHashLSH(params=(2, 4))
    await lsh.close()
    assert not handles
    async with lsh:
        assert len(handles) == 3


async def test_reopen_after_context_error(handles):
    lsh = AsyncMinHashLSH(params=(2, 4))
    with pytest.raises(ValueError, match="body"):
        async with lsh:
            lsh.batch_size = 42
            raise ValueError("body")

    await lsh.close()
    for _, handle in handles:
        handle.close.assert_awaited_once()

    async with lsh:
        assert [name for name, _ in handles[3:]] == [name for name, _ in handles[:3]]
        for _, handle in handles[3:]:
            assert handle.batch_size == 42
            handle.close.assert_not_awaited()


async def test_concurrent_open_and_close(handles):
    lsh = AsyncMinHashLSH(params=(2, 4))
    await asyncio.gather(lsh.init_storages(), lsh.init_storages(), lsh)
    assert len(handles) == 3
    await asyncio.gather(lsh.close(), lsh.close())
    for _, handle in handles:
        handle.close.assert_awaited_once()


async def test_reopen_waits_for_interrupted_close(handles):
    lsh = await AsyncMinHashLSH(params=(2, 4))
    closing = asyncio.Event()

    async def block():
        closing.set()
        await asyncio.Event().wait()

    lsh.hashtables[0].close.side_effect = block
    task = asyncio.create_task(lsh.close())
    await closing.wait()
    reopening = asyncio.create_task(lsh.init_storages())
    await asyncio.sleep(0)
    assert not reopening.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await reopening
    assert len(handles) == 6
    await lsh.close()
    for _, handle in handles:
        handle.close.assert_awaited_once()


async def test_failed_close_releases_other_handles(handles):
    lsh = await AsyncMinHashLSH(params=(2, 4))
    lsh.hashtables[0].close.side_effect = OSError("flush")
    with pytest.raises(OSError, match="flush"):
        await lsh.close()
    for _, handle in handles:
        handle.close.assert_awaited_once()
    async with lsh:
        assert len(handles) == 6


@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
async def test_incomplete_open_can_retry(monkeypatch, handles, error):
    lsh = AsyncMinHashLSH(params=(2, 4))
    with monkeypatch.context() as patch:
        patch.setattr("datasketch.aio.lsh.async_ordered_storage", AsyncMock(side_effect=error))
        with pytest.raises(error):
            await lsh.init_storages()
    for _, handle in handles:
        handle.close.assert_awaited_once()
    async with lsh:
        assert len(lsh.hashtables) == 2


async def test_mongo_flush_error_closes_client(monkeypatch):
    pytest.importorskip("motor.motor_asyncio")
    from datasketch.aio.storage import AsyncMongoListStorage

    client = Mock()
    monkeypatch.setattr("motor.motor_asyncio.AsyncIOMotorClient", Mock(return_value=client))
    storage = AsyncMongoListStorage({"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}})
    storage._buffer.execute = AsyncMock(side_effect=OSError("flush"))
    with pytest.raises(OSError, match="flush"):
        await storage.close()
    client.close.assert_called_once()
