import os
import pickle
import uuid
from unittest.mock import MagicMock

import pytest

from datasketch import MinHash, MinHashLSH
from datasketch import storage as sync_storage

_requires_redis = pytest.mark.skipif(
    sync_storage.redis is None,
    reason="redis is required for Redis storage tests",
)
_requires_mongo = pytest.mark.skipif(
    sync_storage.pymongo is None,
    reason="pymongo is required for MongoDB storage tests",
)
_requires_cassandra = pytest.mark.skipif(
    sync_storage.cassandra is None,
    reason="cassandra-driver is required for Cassandra storage tests",
)

DO_TEST_MONGO = os.environ.get("DO_TEST_MONGO") == "true"
DO_TEST_REDIS = os.environ.get("DO_TEST_REDIS") == "true"
MONGO_URL = os.environ.get("MONGO_UNIT_TEST_URL")

STORAGE_CONFIG_REDIS = {
    "type": "redis",
    "redis": {"host": "localhost", "port": 6379},
}
STORAGE_CONFIG_MONGO = {
    "type": "mongo",
    "mongo": {"url": MONGO_URL} if MONGO_URL else {"host": "localhost", "port": 27017, "db": "lsh_test"},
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


@_requires_redis
@pytest.mark.parametrize(
    "storage_cls_name",
    ["RedisListStorage", "RedisSetStorage"],
)
def test_redis_copies_config_and_isolates_caller_mutations(monkeypatch, storage_cls_name):
    """Caller mutations to Redis config dicts must not reach status(), empty_buffer(), pickle, or pool ownership."""
    monkeypatch.delenv("DATASKETCH_UNSET_REDIS_HOST", raising=False)
    created_redis_kwargs = []
    created_buffer_tx = []

    def make_client(**kwargs):
        created_redis_kwargs.append(kwargs)
        client = MagicMock()
        client.connection_pool = kwargs.get("connection_pool", object())
        client.response_callbacks = {}
        client.hlen = MagicMock(return_value=4)
        return client

    def make_buffer(connection_pool, response_callbacks, transaction, buffer_size, shard_hint=None):
        created_buffer_tx.append(transaction)
        buf = MagicMock()
        buf.buffer_size = buffer_size
        buf.execute = MagicMock(return_value=[])
        return buf

    monkeypatch.setattr(sync_storage.redis, "Redis", make_client)
    monkeypatch.setattr(sync_storage, "RedisBuffer", make_buffer)

    storage_cls = getattr(sync_storage, storage_cls_name)
    config = {
        "type": "redis",
        "redis": {"host": {"env": "DATASKETCH_UNSET_REDIS_HOST", "default": "redis-a"}, "port": 6379, "db": 1},
        "redis_buffer": {"transaction": False},
    }
    storage = storage_cls(config, name=b"copy_test")

    # Mutate every nested config dict after construction.
    config["redis"]["host"]["default"] = "redis-mutated"
    config["redis"]["db"] = 9
    config["redis_buffer"]["transaction"] = True

    assert storage.status() == {"host": "redis-a", "port": 6379, "db": 1, "keyspace_size": 4}
    storage.empty_buffer()
    restored = pickle.loads(pickle.dumps(storage))
    assert restored.status() == {"host": "redis-a", "port": 6379, "db": 1, "keyspace_size": 4}
    assert created_redis_kwargs == [
        {"host": "redis-a", "port": 6379, "db": 1},
        {"host": "redis-a", "port": 6379, "db": 1},
        {"host": "redis-a", "port": 6379, "db": 1},
    ]
    assert created_buffer_tx == [False, False, False]

    # Shared connection_pool must stay shared and protected even if caller mutates the dict.
    class _LegacyClient:
        def __init__(self, pool):
            self.connection_pool = pool
            self.response_callbacks = {}

    external_pool = MagicMock()
    monkeypatch.setattr(sync_storage.redis, "Redis", lambda **kw: _LegacyClient(kw["connection_pool"]))
    pool_config = {"type": "redis", "redis": {"connection_pool": external_pool}}
    pooled = storage_cls(pool_config, name=b"pool_copy_test")
    pool_config["redis"].pop("connection_pool")
    pooled.empty_buffer()
    assert pooled._redis.connection_pool is external_pool
    assert external_pool.disconnect.call_count == 0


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
@pytest.mark.parametrize(
    "storage_cls_name",
    ["RedisListStorage", "RedisSetStorage"],
)
def test_redis_status_returns_only_safe_fields_and_omits_credentials(monkeypatch, storage_cls_name):
    """Sync Redis status() must return only safe fields and omit passwords and secrets."""
    monkeypatch.setenv("DATASKETCH_TEST_SYNC_REDIS_HOST", "redis.internal")
    monkeypatch.setenv("DATASKETCH_TEST_SYNC_REDIS_PASSWORD", "env-redis-secret")
    _events, clients = _patch_redis(monkeypatch)
    storage_cls = getattr(sync_storage, storage_cls_name)

    configs = [
        {
            "type": "redis",
            "redis": {
                "host": {"env": "DATASKETCH_TEST_SYNC_REDIS_HOST", "default": "localhost"},
                "port": 6379,
                "db": 2,
                "ssl": True,
                "username": "redis-user",
                "password": {"env": "DATASKETCH_TEST_SYNC_REDIS_PASSWORD", "default": "fallback-secret"},
                "ssl_password": "tls-key-secret",
            },
        },
        {
            "type": "redis",
            "redis": {
                "host": "redis.internal",
                "port": 6379,
                "db": 2,
                "ssl": True,
                "password": "literal-redis-secret",
            },
        },
    ]
    for idx, config in enumerate(configs):
        storage = storage_cls(config, name=b"status_creds")
        clients[idx].hlen = MagicMock(return_value=5)
        status = storage.status()

        assert status == {
            "host": "redis.internal",
            "port": 6379,
            "db": 2,
            "ssl": True,
            "keyspace_size": 5,
        }
        assert "keyspace_size" not in config["redis"]
        clients[idx].hlen.assert_called_once_with(b"status_creds")
        for secret in ("redis-user", "env-redis-secret", "fallback-secret", "tls-key-secret", "literal-redis-secret"):
            assert secret not in repr(status)


@_requires_mongo
@pytest.mark.parametrize(
    "storage_cls_name",
    ["MongoListStorage", "MongoSetStorage"],
)
def test_mongo_status_returns_only_safe_fields_and_omits_credentials_and_uri(monkeypatch, storage_cls_name):
    """Sync MongoDB status() must return only safe fields and never expose credentials or URIs."""
    monkeypatch.setenv("DATASKETCH_TEST_SYNC_MONGO_HOST", "mongo.internal")
    monkeypatch.setenv("DATASKETCH_TEST_SYNC_MONGO_PASSWORD", "env-mongo-secret")
    monkeypatch.setenv("DATASKETCH_TEST_SYNC_MONGO_URL", "mongodb://alice:uri-secret@mongo.internal:27017/lsh_db")

    def make_client(*args, **kwargs):
        client = MagicMock()
        collection = client.get_default_database.return_value.get_collection.return_value
        collection.aggregate.return_value.__enter__.side_effect = lambda: iter([{"count": 7}])
        return client

    monkeypatch.setattr(sync_storage.pymongo, "MongoClient", make_client)
    storage_cls = getattr(sync_storage, storage_cls_name)

    host_config = {
        "type": "mongo",
        "mongo": {
            "host": {"env": "DATASKETCH_TEST_SYNC_MONGO_HOST", "default": "localhost"},
            "port": 27017,
            "db": "lsh_status_db",
            "collection_prefix": "app_",
            "username": "alice",
            "password": {"env": "DATASKETCH_TEST_SYNC_MONGO_PASSWORD", "default": "fallback-secret"},
            "args": {"tlsCertificateKeyFilePassword": "key-secret", "password": "arg-secret"},
        },
    }
    storage = storage_cls(host_config, name="status_creds")
    try:
        status = storage.status()
    finally:
        storage.close()

    assert status == {
        "host": "mongo.internal",
        "port": 27017,
        "db": "lsh_status_db",
        "collection_prefix": "app_",
        "keyspace_size": 7,
    }
    assert "keyspace_size" not in host_config["mongo"]
    assert "keyspace_size" not in storage.mongo_param
    for secret in ("alice", "env-mongo-secret", "fallback-secret", "key-secret", "arg-secret"):
        assert secret not in repr(status)

    uri_configs = [
        {
            "type": "mongo",
            "mongo": {
                "url": "mongodb://bob:literal-uri-secret@mongo.internal:27017/lsh_db?authSource=admin",
                "password": "literal-mongo-secret",
            },
        },
        {
            "type": "mongo",
            "mongo": {
                "url": {"env": "DATASKETCH_TEST_SYNC_MONGO_URL", "default": "mongodb://localhost:27017/lsh_db"},
                "db": "lsh_db",
            },
        },
    ]
    for uri_config, expected in zip(
        uri_configs,
        [{"keyspace_size": 7}, {"db": "lsh_db", "keyspace_size": 7}],
    ):
        uri_storage = storage_cls(uri_config, name="status_uri")
        try:
            uri_status = uri_storage.status()
        finally:
            uri_storage.close()
        assert uri_status == expected
        assert "url" not in uri_status
        for secret in ("bob", "alice", "literal-uri-secret", "literal-mongo-secret", "uri-secret"):
            assert secret not in repr(uri_status)


@_requires_mongo
@pytest.mark.skipif(not DO_TEST_MONGO, reason="DO_TEST_MONGO not set")
@pytest.mark.parametrize(
    ("open_storage", "name_prefix", "values"),
    [
        (sync_storage.ordered_storage, "sync_status_live_list", (b"v1", b"v2")),
        (sync_storage.unordered_storage, "sync_status_live_set", (b"v1",)),
    ],
)
def test_mongo_status_live(open_storage, name_prefix, values):
    """Verify sync MongoDB status() against a live MongoDB server using an isolated collection."""
    unique_name = f"{name_prefix}_{uuid.uuid4().hex}".encode("ascii")
    storage = open_storage(STORAGE_CONFIG_MONGO, name=unique_name)
    try:
        assert storage.status()["keyspace_size"] == 0

        storage.insert(b"k1", *values)
        storage.insert(b"k2", *values)
        status = storage.status()
        assert status["keyspace_size"] == 2
        if MONGO_URL:
            assert "url" not in status
        else:
            assert status["host"] == "localhost"
            assert status["port"] == 27017
            assert status["db"] == "lsh_test"
    finally:
        try:
            storage._collection.drop()
        finally:
            storage.close()


@_requires_redis
@pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
@pytest.mark.parametrize(
    ("open_storage", "name_prefix", "values"),
    [
        (sync_storage.ordered_storage, "sync_storage_status_list", (b"v1", b"v2")),
        (sync_storage.unordered_storage, "sync_storage_status_set", (b"v1",)),
    ],
)
def test_redis_status_live(open_storage, name_prefix, values):
    """Verify sync Redis status() against a live Redis server using an isolated prefix."""
    unique_prefix = f"{name_prefix}_{uuid.uuid4().hex}_".encode("ascii")
    storage = open_storage(STORAGE_CONFIG_REDIS, name=unique_prefix)
    try:
        assert storage.status()["keyspace_size"] == 0

        storage.insert(b"k1", *values)
        storage.insert(b"k2", *values)
        assert storage.status() == {
            "host": "localhost",
            "port": 6379,
            "keyspace_size": 2,
        }
    finally:
        try:
            storage._clear()
        finally:
            storage._close_client(storage._redis)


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
