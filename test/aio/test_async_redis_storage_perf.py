import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from datasketch.aio import storage as aio_storage

_requires_redis = pytest.mark.skipif(
    aio_storage.redis is None or aio_storage.RedisStorage is None,
    reason="redis>=5.0.1 is required for async Redis storage tests",
)

_REDIS_CONFIG = {
    "type": "aioredis",
    "redis": {"host": "localhost", "port": 6379},
}


class _FakeAsyncPipeline:
    """In-memory async Redis pipeline recording commands and RTT executions."""

    def __init__(self, client: "_FakeAsyncRedisClient"):
        self._client = client
        self._commands: list[tuple[str, tuple, dict]] = []
        self.explicit_transaction = False

    def multi(self):
        self.explicit_transaction = True

    def hset(self, *args, **kwargs):
        self._commands.append(("hset", args, kwargs))
        return self

    def rpush(self, *args, **kwargs):
        if len(args) < 2:
            raise RuntimeError("wrong number of arguments for 'rpush'")
        self._commands.append(("rpush", args, kwargs))
        return self

    def sadd(self, *args, **kwargs):
        if len(args) < 2:
            raise RuntimeError("wrong number of arguments for 'sadd'")
        self._commands.append(("sadd", args, kwargs))
        return self

    def lrange(self, *args, **kwargs):
        self._commands.append(("lrange", args, kwargs))
        return self

    def smembers(self, *args, **kwargs):
        self._commands.append(("smembers", args, kwargs))
        return self

    def lrem(self, *args, **kwargs):
        self._commands.append(("lrem", args, kwargs))
        return self

    def srem(self, *args, **kwargs):
        self._commands.append(("srem", args, kwargs))
        return self

    def exists(self, *args, **kwargs):
        self._commands.append(("exists", args, kwargs))
        return self

    def hdel(self, *args, **kwargs):
        if len(args) < 2:
            raise RuntimeError("wrong number of arguments for 'hdel'")
        self._commands.append(("hdel", args, kwargs))
        return self

    def delete(self, *args, **kwargs):
        if not args:
            raise RuntimeError("wrong number of arguments for 'del'")
        self._commands.append(("delete", args, kwargs))
        return self

    def llen(self, *args, **kwargs):
        self._commands.append(("llen", args, kwargs))
        return self

    def scard(self, *args, **kwargs):
        self._commands.append(("scard", args, kwargs))
        return self

    def eval(self, *args, **kwargs):
        self._commands.append(("eval", args, kwargs))
        return self

    async def execute(self):
        cmds = self._commands
        self._commands = []
        self.explicit_transaction = False
        self._client.pipeline_executions += 1
        self._client.pipeline_batch_sizes.append(len(cmds))
        self._client.rtt_count += 1
        return [self._client._apply(cmd, args, kwargs) for cmd, args, kwargs in cmds]

    def __await__(self):
        async def _self():
            return self

        return _self().__await__()

    async def aclose(self):
        self._commands.clear()
        self._client.buffer_closes += 1


class _FakeAsyncRedisClient:
    """In-memory async Redis client enforcing Redis argument rules and tracking RTTs."""

    def __init__(self):
        self.connection_pool = MagicMock()
        self.connection_pool.connection_kwargs = {}
        self.response_callbacks = {}
        self.hashes: dict[bytes, dict[bytes, bytes]] = {}
        self.lists: dict[bytes, list[bytes]] = {}
        self.sets: dict[bytes, set[bytes]] = {}
        self.rtt_count = 0
        self.pipeline_executions = 0
        self.pipeline_batch_sizes: list[int] = []
        self.delete_arg_counts: list[int] = []
        self.hdel_arg_counts: list[int] = []
        self.rpush_arg_counts: list[int] = []
        self.sadd_arg_counts: list[int] = []
        self.buffer_closes = 0
        self.client_closes = 0

    def pipeline(self):
        return _FakeAsyncPipeline(self)

    def _apply(self, cmd: str, args: tuple, _kwargs: dict):
        if cmd == "hset":
            name, key, val = args
            self.hashes.setdefault(name, {})[key] = val
            return 1
        if cmd == "rpush":
            redis_key, *vals = args
            self.rpush_arg_counts.append(len(vals))
            self.lists.setdefault(redis_key, []).extend(vals)
            return len(self.lists[redis_key])
        if cmd == "sadd":
            redis_key, *vals = args
            self.sadd_arg_counts.append(len(vals))
            s = self.sets.setdefault(redis_key, set())
            before = len(s)
            s.update(vals)
            return len(s) - before
        if cmd == "lrange":
            return list(self.lists.get(args[0], ()))
        if cmd == "smembers":
            return set(self.sets.get(args[0], ()))
        if cmd == "lrem":
            redis_key, _count, val = args
            lst = self.lists.get(redis_key)
            if not lst:
                return 0
            if val in lst:
                lst.remove(val)
                if not lst:
                    del self.lists[redis_key]
                return 1
            return 0
        if cmd == "srem":
            redis_key, val = args
            s = self.sets.get(redis_key)
            if not s or val not in s:
                return 0
            s.remove(val)
            if not s:
                del self.sets[redis_key]
            return 1
        if cmd == "exists":
            redis_key = args[0]
            return int(redis_key in self.lists or redis_key in self.sets)
        if cmd == "hdel":
            name, *keys = args
            self.hdel_arg_counts.append(len(keys))
            h = self.hashes.get(name, {})
            return sum(1 for k in keys if h.pop(k, None) is not None)
        if cmd == "delete":
            self.delete_arg_counts.append(len(args))
            removed = 0
            for k in args:
                if k in self.lists:
                    del self.lists[k]
                    removed += 1
                if k in self.sets:
                    del self.sets[k]
                    removed += 1
                if k in self.hashes:
                    del self.hashes[k]
                    removed += 1
            return removed
        if cmd == "llen":
            return len(self.lists.get(args[0], ()))
        if cmd == "scard":
            return len(self.sets.get(args[0], ()))
        if cmd == "eval":
            return "eval_ok"
        raise AssertionError(f"Unexpected command: {cmd}")

    async def hkeys(self, name):
        self.rtt_count += 1
        return list(self.hashes.get(name, {}).keys())

    async def hvals(self, name):
        self.rtt_count += 1
        return list(self.hashes.get(name, {}).values())

    async def hlen(self, name):
        self.rtt_count += 1
        return len(self.hashes.get(name, {}))

    async def hdel(self, *args):
        if len(args) < 2:
            raise RuntimeError("wrong number of arguments for 'hdel'")
        self.rtt_count += 1
        return self._apply("hdel", args, {})

    async def delete(self, *args):
        if not args:
            raise RuntimeError("wrong number of arguments for 'del'")
        self.rtt_count += 1
        return self._apply("delete", args, {})

    async def rpush(self, *args):
        if len(args) < 2:
            raise RuntimeError("wrong number of arguments for 'rpush'")
        self.rtt_count += 1
        return self._apply("rpush", args, {})

    async def sadd(self, *args):
        if len(args) < 2:
            raise RuntimeError("wrong number of arguments for 'sadd'")
        self.rtt_count += 1
        return self._apply("sadd", args, {})

    async def aclose(self):
        self.client_closes += 1


def _make_storage(storage_cls, *, buffer_size: int = 16, client: _FakeAsyncRedisClient | None = None):
    fake_redis = client if client is not None else _FakeAsyncRedisClient()
    storage = storage_cls(_REDIS_CONFIG, name=b"perf:")
    storage._redis = fake_redis
    storage._buffer = _FakeAsyncPipeline(fake_redis)
    storage.buffer_size = buffer_size
    return storage, fake_redis


@_requires_redis
@pytest.mark.parametrize("storage_cls", [aio_storage.AsyncRedisListStorage, aio_storage.AsyncRedisSetStorage])
async def test_close_closes_buffer_and_redis_client(storage_cls):
    storage, fake_redis = _make_storage(storage_cls)
    await storage.close()
    assert fake_redis.buffer_closes == 1
    assert fake_redis.client_closes == 1


@_requires_redis
async def test_close_closes_redis_even_if_buffer_close_fails():
    storage, fake_redis = _make_storage(aio_storage.AsyncRedisListStorage)
    storage._buffer = MagicMock()
    storage._buffer.aclose = AsyncMock(side_effect=RuntimeError("buffer close error"))

    with pytest.raises(RuntimeError, match="buffer close error"):
        await storage.close()

    assert fake_redis.client_closes == 1


@_requires_redis
async def test_close_supports_reset_only_buffer():
    storage, fake_redis = _make_storage(aio_storage.AsyncRedisListStorage)
    reset_called = False

    class _ResetOnlyBuffer:
        async def reset(self):
            nonlocal reset_called
            reset_called = True

    storage._buffer = _ResetOnlyBuffer()
    await storage.close()
    assert reset_called is True
    assert fake_redis.client_closes == 1


@_requires_redis
async def test_async_redis_buffer_execute_command_skips_coroutine_wrapper_when_sync():
    pool = aio_storage.redis.ConnectionPool(host="localhost", port=6379)
    buf = aio_storage.AsyncRedisBuffer(pool, {}, transaction=True, buffer_size=8)
    try:
        async_calls = 0
        orig_async_self = buf._async_self

        def tracked_async_self():
            nonlocal async_calls
            async_calls += 1
            return orig_async_self()

        buf._async_self = tracked_async_self
        await buf.execute_command("HSET", b"dir", b"k1", b"v1")
        await buf.execute_command("RPUSH", b"v1", b"x")
        assert len(buf.command_stack) == 2
        assert async_calls == 0

        # When super().execute_command returns an awaitable (e.g., immediate_execute_command),
        # execute_command must still await it.
        awaited = False

        async def fake_immediate(*_args, **_kwargs):
            nonlocal awaited
            awaited = True
            return "ok"

        buf.watching = True
        buf.immediate_execute_command = fake_immediate
        await buf.execute_command("HSET", b"dir", b"k2", b"v2")
        assert awaited is True
    finally:
        await buf.aclose()
        await pool.aclose()


@_requires_redis
@pytest.mark.parametrize("storage_cls", [aio_storage.AsyncRedisListStorage, aio_storage.AsyncRedisSetStorage])
async def test_insert_and_remove_empty_args_are_noops(storage_cls):
    storage, fake_redis = _make_storage(storage_cls, buffer_size=4)
    await storage.insert(b"k1")
    await storage.insert(b"k1", buffer=True)
    await storage.remove()
    await storage.remove(buffer=True)

    assert fake_redis.rtt_count == 0
    assert fake_redis.hashes == {}
    assert fake_redis.lists == {}
    assert fake_redis.sets == {}


@_requires_redis
@pytest.mark.parametrize(
    ("storage_cls", "counter_attr"),
    [
        (aio_storage.AsyncRedisListStorage, "rpush_arg_counts"),
        (aio_storage.AsyncRedisSetStorage, "sadd_arg_counts"),
    ],
)
async def test_insert_pipelines_non_buffered_and_chunks_large_values(storage_cls, counter_attr):
    storage, fake_redis = _make_storage(storage_cls, buffer_size=4)

    # Small non-buffered insert: 1 pipelined RTT for HSET + RPUSH/SADD.
    await storage.insert(b"k1", b"v1", b"v2", b"v3")
    assert fake_redis.rtt_count == 1
    assert fake_redis.pipeline_executions == 1
    assert fake_redis.pipeline_batch_sizes == [2]

    # Oversized non-buffered insert: 1 pipelined RTT (HSET + chunk0) + 2 chunked RTTs.
    vals = [f"v{i}".encode() for i in range(10)]
    await storage.insert(b"k2", *vals)
    assert fake_redis.rtt_count == 4
    assert getattr(fake_redis, counter_attr) == [3, 4, 4, 2]

    # Oversized buffered insert: queues HSET + chunked RPUSH/SADD onto buffer.
    await storage.insert(b"k3", *[f"b{i}".encode() for i in range(6)], buffer=True)
    push_cmd = "rpush" if counter_attr == "rpush_arg_counts" else "sadd"
    assert len(storage._buffer._commands) == 3
    assert [c[0] for c in storage._buffer._commands] == ["hset", push_cmd, push_cmd]


@_requires_redis
@pytest.mark.parametrize("storage_cls", [aio_storage.AsyncRedisListStorage, aio_storage.AsyncRedisSetStorage])
async def test_remove_pipelines_non_buffered_and_chunks_large_batches(storage_cls):
    storage, fake_redis = _make_storage(storage_cls, buffer_size=4)
    for i in range(10):
        await storage.insert(f"k{i}".encode(), f"v{i}".encode())

    fake_redis.rtt_count = 0
    fake_redis.pipeline_executions = 0
    fake_redis.hdel_arg_counts.clear()
    fake_redis.delete_arg_counts.clear()

    keys = [f"k{i}".encode() for i in range(10)]
    await storage.remove(*keys)

    # 10 keys with buffer_size=4 -> 3 pipelined chunks (3 RTTs instead of 6+).
    assert fake_redis.rtt_count == 3
    assert fake_redis.pipeline_executions == 3
    assert fake_redis.hdel_arg_counts == [4, 4, 2]
    assert fake_redis.delete_arg_counts == [4, 4, 2]
    assert await storage.keys() == []


@_requires_redis
@pytest.mark.parametrize(
    ("storage_cls", "expected_cmd"),
    [
        (aio_storage.AsyncRedisListStorage, "lrange"),
        (aio_storage.AsyncRedisSetStorage, "smembers"),
    ],
)
async def test_getmany_empty_and_chunked(storage_cls, expected_cmd):
    storage, fake_redis = _make_storage(storage_cls, buffer_size=3)
    await storage.insert(b"k1", b"a", b"b")
    await storage.insert(b"k2", b"c")
    await storage.insert(b"k3", b"d")
    await storage.insert(b"k4", b"e", b"f")

    fake_redis.rtt_count = 0
    fake_redis.pipeline_executions = 0

    assert await storage.getmany() == []
    assert fake_redis.rtt_count == 0

    keys = [b"k4", b"missing", b"k1", b"k2", b"k3"]
    results = await storage.getmany(*keys)
    assert fake_redis.rtt_count == 2
    assert len(results) == 5
    if expected_cmd == "lrange":
        assert results == [[b"e", b"f"], [], [b"a", b"b"], [b"c"], [b"d"]]
    else:
        assert [set(r) for r in results] == [{b"e", b"f"}, set(), {b"a", b"b"}, {b"c"}, {b"d"}]


@_requires_redis
@pytest.mark.parametrize(
    ("storage_cls", "items_per_key"),
    [
        (aio_storage.AsyncRedisListStorage, 2),
        (aio_storage.AsyncRedisSetStorage, 1),
    ],
)
async def test_remove_val_pipelines_direct_check_and_drops_empty_key(storage_cls, items_per_key):
    storage, fake_redis = _make_storage(storage_cls, buffer_size=8)
    await storage.insert(b"k1", b"v1", b"v1", b"v2", b"v3")
    await storage.insert(b"k2", b"only")

    fake_redis.rtt_count = 0
    fake_redis.pipeline_executions = 0

    # Removing one of many values takes exactly 1 pipelined RTT (no HDEL needed).
    await storage.remove_val(b"k1", b"v1")
    assert fake_redis.rtt_count == 1
    assert b"k1" in await storage.keys()

    # Removing remaining values removes the directory entry when key disappears.
    for _ in range(items_per_key):
        await storage.remove_val(b"k1", b"v1")
    await storage.remove_val(b"k1", b"v2")
    await storage.remove_val(b"k1", b"v3")
    assert b"k1" not in await storage.keys()

    await storage.remove_val(b"k2", b"only")
    assert await storage.keys() == []


@_requires_redis
@pytest.mark.parametrize("storage_cls", [aio_storage.AsyncRedisListStorage, aio_storage.AsyncRedisSetStorage])
async def test_itemcounts_empty_skips_pipeline_and_large_keys_chunked(storage_cls):
    storage, fake_redis = _make_storage(storage_cls, buffer_size=4)

    # Empty keyspace: only HKEYS RTT, zero pipeline executions.
    assert await storage.itemcounts() == {}
    assert fake_redis.pipeline_executions == 0

    for i in range(10):
        await storage.insert(f"k{i}".encode(), b"a", b"b")

    fake_redis.pipeline_executions = 0
    fake_redis.pipeline_batch_sizes.clear()
    counts = await storage.itemcounts()
    assert len(counts) == 10
    assert all(v == 2 for v in counts.values())
    assert fake_redis.pipeline_executions == 3
    assert fake_redis.pipeline_batch_sizes == [4, 4, 2]


@_requires_redis
@pytest.mark.parametrize("storage_cls", [aio_storage.AsyncRedisListStorage, aio_storage.AsyncRedisSetStorage])
async def test_non_positive_buffer_size_remains_safe(storage_cls):
    storage, _ = _make_storage(storage_cls, buffer_size=0)
    await storage.insert(b"k1", b"v1", b"v2")
    assert len(await storage.getmany(b"k1")) == 1
    assert await storage.itemcounts() == {b"k1": 2}
    await storage.remove(b"k1")
    assert await storage.keys() == []


@_requires_redis
async def test_concurrent_buffered_inserts_preserve_all_commands(monkeypatch):
    storage, fake_redis = _make_storage(aio_storage.AsyncRedisListStorage, buffer_size=16)
    monkeypatch.setattr(aio_storage.redis, "Redis", lambda **_kwargs: fake_redis)
    monkeypatch.setattr(aio_storage, "AsyncRedisBuffer", lambda *_args, **_kwargs: _FakeAsyncPipeline(fake_redis))
    await asyncio.gather(*(storage.insert(f"k{i}".encode(), f"v{i}".encode(), buffer=True) for i in range(10)))
    await storage.empty_buffer()
    assert len(await storage.keys()) == 10
