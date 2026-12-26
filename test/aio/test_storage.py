import importlib.util
from unittest.mock import AsyncMock, MagicMock

import pytest

from datasketch import storage as sync_storage
from datasketch.aio import storage as aio_storage

pytestmark = pytest.mark.skipif(
    aio_storage.redis is None or aio_storage.RedisStorage is None,
    reason="redis>=5.0.1 is required for async Redis storage tests",
)

STORAGE_CONFIG_REDIS = {
    "type": "aioredis",
    "redis": {"host": "localhost", "port": 6379},
}


def _patch_redis(monkeypatch):
    events = []
    clients = []

    def make_sync_client(**kwargs):
        client = MagicMock()
        client.connection_pool = object()
        client.response_callbacks = {}
        return client

    def make_async_client(**kwargs):
        index = len(clients)
        client = MagicMock()
        client.connection_pool = object()
        client.response_callbacks = {}

        async def aclose():
            events.append(("aclose", index))

        client.aclose = AsyncMock(side_effect=aclose)
        clients.append(client)
        events.append(("create", index))
        return client

    def make_buffer(connection_pool, response_callbacks, transaction, buffer_size, shard_hint=None):
        index = len(clients) - 1
        buf = MagicMock()
        buf.buffer_size = buffer_size

        async def execute():
            events.append(("execute", index))
            return []

        buf.execute = AsyncMock(side_effect=execute)
        return buf

    monkeypatch.setattr(sync_storage.redis, "Redis", make_sync_client)
    monkeypatch.setattr(sync_storage, "RedisBuffer", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(aio_storage.redis, "Redis", make_async_client)
    monkeypatch.setattr(aio_storage, "AsyncRedisBuffer", make_buffer)
    return events, clients


@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncRedisListStorage", "AsyncRedisSetStorage"],
)
async def test_empty_buffer_closes_previous_client(monkeypatch, storage_cls_name):
    """empty_buffer() must close the old Redis client before replacing it."""
    events, clients = _patch_redis(monkeypatch)
    storage_cls = getattr(aio_storage, storage_cls_name)
    storage = storage_cls(STORAGE_CONFIG_REDIS, name=b"test_storage")
    first_client = storage._redis
    first_buffer = storage._buffer

    await storage.empty_buffer()

    assert first_buffer.execute.await_count == 1
    assert first_client.aclose.await_count == 1
    assert storage._redis is not first_client
    assert storage._redis.aclose.await_count == 0
    assert storage._name == b"test_storage"
    assert events == [("create", 0), ("execute", 0), ("aclose", 0), ("create", 1)]

    second_client = storage._redis
    await storage.empty_buffer()

    assert second_client.aclose.await_count == 1
    assert storage._redis is not second_client
    assert storage._redis.aclose.await_count == 0

    await storage.close()
    assert len(clients) == 3
    assert all(client.aclose.await_count == 1 for client in clients)


async def test_empty_buffer_leaves_client_open_on_execute_error(monkeypatch):
    """If buffer execution fails, empty_buffer() must not close or replace the client."""
    _events, _clients = _patch_redis(monkeypatch)
    storage = aio_storage.AsyncRedisListStorage(STORAGE_CONFIG_REDIS, name=b"test_storage")
    first_client = storage._redis
    storage._buffer.execute = AsyncMock(side_effect=RuntimeError("flush failed"))

    with pytest.raises(RuntimeError, match="flush failed"):
        await storage.empty_buffer()

    assert first_client.aclose.await_count == 0
    assert storage._redis is first_client


async def test_redis_client_without_aclose_is_rejected(monkeypatch):
    """redis-py before 5.0.1 must fail at setup, not when the index is closed."""
    monkeypatch.delattr(aio_storage.redis.Redis, "aclose")
    spec = importlib.util.spec_from_file_location("storage_with_old_redis", aio_storage.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for open_storage in (module.async_ordered_storage, module.async_unordered_storage):
        with pytest.raises(RuntimeError, match=r"redis-py 5\.0\.1 or newer"):
            await open_storage(STORAGE_CONFIG_REDIS, name=b"test_storage")
