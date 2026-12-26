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


async def test_concurrent_open(handles):
    lsh = AsyncMinHashLSH(params=(2, 4))
    await asyncio.gather(lsh.init_storages(), lsh.init_storages(), lsh)
    assert len(handles) == 3
    await lsh.close()
    for _, handle in handles:
        handle.close.assert_awaited_once()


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
