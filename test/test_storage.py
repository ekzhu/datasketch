import os
import pickle
from unittest.mock import MagicMock

import pytest

from datasketch import MinHash, MinHashLSH
from datasketch import storage as sync_storage

_requires_redis = pytest.mark.skipif(
    sync_storage.redis is None,
    reason="redis is required for Redis storage tests",
)
_requires_cassandra = pytest.mark.skipif(
    sync_storage.cassandra is None,
    reason="cassandra-driver is required for Cassandra storage tests",
)

DO_TEST_REDIS = os.environ.get("DO_TEST_REDIS") == "true"

STORAGE_CONFIG_REDIS = {
    "type": "redis",
    "redis": {"host": "localhost", "port": 6379},
}


def _patch_redis(monkeypatch):
    events = []
    clients = []

    def make_client(**kwargs):
        index = len(clients)
        client = MagicMock()
        client.connection_pool = kwargs.get("connection_pool", object())
        client.response_callbacks = {}

        def close():
            events.append(("close", index))

        client.close = MagicMock(side_effect=close)
        clients.append(client)
        events.append(("create", index))
        return client

    def make_buffer(connection_pool, response_callbacks, transaction, buffer_size, shard_hint=None):
        index = len(clients) - 1
        buf = MagicMock()
        buf.buffer_size = buffer_size

        def execute():
            events.append(("execute", index))
            return []

        buf.execute = MagicMock(side_effect=execute)
        return buf

    monkeypatch.setattr(sync_storage.redis, "Redis", make_client)
    monkeypatch.setattr(sync_storage, "RedisBuffer", make_buffer)
    return events, clients


@_requires_redis
@pytest.mark.parametrize(
    "storage_cls_name",
    ["RedisListStorage", "RedisSetStorage"],
)
def test_redis_empty_buffer_closes_previous_client_and_keeps_buffer_size(monkeypatch, storage_cls_name):
    """empty_buffer() must close the old Redis client and preserve buffer_size."""
    events, clients = _patch_redis(monkeypatch)
    storage_cls = getattr(sync_storage, storage_cls_name)
    storage = storage_cls(STORAGE_CONFIG_REDIS, name=b"test_storage")
    storage.buffer_size = 7
    assert storage.buffer_size == 7
    assert storage._buffer.buffer_size == 7
    first_client = storage._redis
    first_buffer = storage._buffer

    storage.empty_buffer()

    assert first_buffer.execute.call_count == 1
    assert first_client.close.call_count == 1
    assert storage._redis is not first_client
    assert storage._redis.close.call_count == 0
    assert storage._name == b"test_storage"
    assert storage.buffer_size == 7
    assert storage._buffer.buffer_size == 7
    assert events == [("create", 0), ("execute", 0), ("close", 0), ("create", 1)]

    second_client = storage._redis
    storage.empty_buffer()

    assert second_client.close.call_count == 1
    assert storage._redis is not second_client
    assert storage._redis.close.call_count == 0
    assert storage.buffer_size == 7
    assert storage._buffer.buffer_size == 7
    assert len(clients) == 3


@_requires_redis
def test_redis_empty_buffer_leaves_client_open_on_execute_error(monkeypatch):
    """If buffer execution fails, empty_buffer() must not close or replace the client."""
    _events, _clients = _patch_redis(monkeypatch)
    storage = sync_storage.RedisListStorage(STORAGE_CONFIG_REDIS, name=b"test_storage")
    storage.buffer_size = 7
    first_client = storage._redis
    storage._buffer.execute = MagicMock(side_effect=RuntimeError("flush failed"))

    with pytest.raises(RuntimeError, match="flush failed"):
        storage.empty_buffer()

    assert first_client.close.call_count == 0
    assert storage._redis is first_client
    assert storage.buffer_size == 7


@_requires_redis
@pytest.mark.parametrize("shared_pool", [False, True], ids=["owned-pool", "shared-pool"])
def test_redis_empty_buffer_falls_back_to_pool_disconnect_for_legacy_clients(monkeypatch, shared_pool):
    """Older redis-py clients without close() disconnect owned pools but leave shared pools intact."""
    pools = []

    class _LegacyClient:
        def __init__(self, connection_pool):
            self.connection_pool = connection_pool
            self.response_callbacks = {}

    def make_legacy_client(**kwargs):
        pool = kwargs.get("connection_pool")
        if pool is None:
            pool = MagicMock()
            pools.append(pool)
        return _LegacyClient(pool)

    def make_buffer(connection_pool, response_callbacks, transaction, buffer_size, shard_hint=None):
        buf = MagicMock()
        buf.buffer_size = buffer_size
        buf.execute = MagicMock(return_value=[])
        return buf

    monkeypatch.setattr(sync_storage.redis, "Redis", make_legacy_client)
    monkeypatch.setattr(sync_storage, "RedisBuffer", make_buffer)

    external_pool = MagicMock()
    config = (
        {"type": "redis", "redis": {"connection_pool": external_pool}}
        if shared_pool
        else STORAGE_CONFIG_REDIS
    )
    storage = sync_storage.RedisListStorage(config, name=b"legacy_test")
    storage.empty_buffer()

    if shared_pool:
        assert external_pool.disconnect.call_count == 0
    else:
        assert pools[0].disconnect.call_count == 1
        assert pools[1].disconnect.call_count == 0


@_requires_redis
@pytest.mark.parametrize(
    "storage_cls_name",
    ["RedisListStorage", "RedisSetStorage"],
)
def test_redis_pickle_preserves_buffer_size(monkeypatch, storage_cls_name):
    """Unpickling sync Redis storage must preserve the configured buffer_size."""
    _patch_redis(monkeypatch)
    storage_cls = getattr(sync_storage, storage_cls_name)
    storage = storage_cls(STORAGE_CONFIG_REDIS, name=b"pickle_test")
    storage.buffer_size = 11

    restored = pickle.loads(pickle.dumps(storage))

    assert restored._name == b"pickle_test"
    assert restored.buffer_size == 11
    assert restored._buffer.buffer_size == 11


@_requires_cassandra
@pytest.mark.parametrize(
    "storage_cls_name",
    ["CassandraListStorage", "CassandraSetStorage"],
)
def test_cassandra_buffer_size_propagates_to_client(monkeypatch, storage_cls_name):
    """Setting buffer_size on Cassandra storage must propagate to CassandraClient."""
    created_clients = []

    def make_client(cassandra_params, name, buffer_size, storage_kind):
        client = MagicMock()
        client.buffer_size = buffer_size
        created_clients.append(client)
        return client

    monkeypatch.setattr(sync_storage, "CassandraClient", make_client)
    storage_cls = getattr(sync_storage, storage_cls_name)
    config = {"type": "cassandra", "cassandra": {"seeds": ["127.0.0.1"], "keyspace": "lsh_test"}}
    storage = storage_cls(config, name=b"cass_test")

    storage.buffer_size = 13

    assert storage.buffer_size == 13
    assert created_clients[0].buffer_size == 13


@_requires_redis
@pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
def test_redis_sessions_use_and_keep_buffer_size():
    """Redis sessions must apply buffer_size to pipelines and keep it when re-entered."""
    config = {
        "type": "redis",
        "basename": b"sync_storage_buffer_test",
        "redis": {"host": "localhost", "port": 6379},
    }
    m1, m2, m3 = MinHash(16), MinHash(16), MinHash(16)
    m1.update(b"a")
    m2.update(b"b")
    m3.update(b"c")
    lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=config, prepickle=False)
    try:
        lsh.clear()
        session = lsh.insertion_session(buffer_size=1)
        with session:
            assert lsh.keys.buffer_size == 1
            assert lsh.keys._buffer.buffer_size == 1
            assert all(t.buffer_size == 1 and t._buffer.buffer_size == 1 for t in lsh.hashtables)
            session.insert(b"a", m1)
            session.insert(b"b", m2)
            # With buffer_size=1 the first key is flushed before the session closes.
            assert b"a" in lsh
        # Exiting the session rebuilds the Redis clients and pipelines.
        with session:
            assert lsh.keys.buffer_size == 1
            assert lsh.keys._buffer.buffer_size == 1
            assert all(t.buffer_size == 1 and t._buffer.buffer_size == 1 for t in lsh.hashtables)
            session.insert(b"c", m3)

        assert b"a" in lsh
        assert b"b" in lsh
        assert b"c" in lsh

        session = lsh.deletion_session(buffer_size=1)
        with session:
            session.remove(b"a")
        with session:
            assert lsh.keys.buffer_size == 1
            assert lsh.keys._buffer.buffer_size == 1
            assert all(t.buffer_size == 1 and t._buffer.buffer_size == 1 for t in lsh.hashtables)
            session.remove(b"b")
            session.remove(b"c")

        assert b"a" not in lsh
        assert b"b" not in lsh
        assert b"c" not in lsh
    finally:
        lsh.clear()
