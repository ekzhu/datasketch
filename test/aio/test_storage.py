import importlib.util
import os
import pickle
from unittest.mock import AsyncMock, MagicMock

import pytest

from datasketch import storage as sync_storage
from datasketch.aio import storage as aio_storage

_requires_redis = pytest.mark.skipif(
    aio_storage.redis is None or aio_storage.RedisStorage is None,
    reason="redis>=5.0.1 is required for async Redis storage tests",
)
_requires_mongo = pytest.mark.skipif(
    aio_storage.pymongo is None,
    reason="pymongo>=4.13 is required for async MongoDB storage tests",
)

DO_TEST_MONGO = os.environ.get("DO_TEST_MONGO") == "true"
DO_TEST_REDIS = os.environ.get("DO_TEST_REDIS") == "true"
MONGO_URL = os.environ.get("MONGO_UNIT_TEST_URL")

STORAGE_CONFIG_REDIS = {
    "type": "aioredis",
    "redis": {"host": "localhost", "port": 6379},
}
STORAGE_CONFIG_MONGO = {
    "type": "aiomongo",
    "mongo": {"url": MONGO_URL} if MONGO_URL else {"host": "localhost", "port": 27017, "db": "lsh_test"},
}


def _patch_redis(monkeypatch):
    events = []
    clients = []

    def fail_sync_redis(*args, **kwargs):
        raise AssertionError("AsyncRedisStorage must not construct a synchronous Redis client or buffer")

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

    monkeypatch.setattr(sync_storage.redis, "Redis", fail_sync_redis)
    monkeypatch.setattr(sync_storage, "RedisBuffer", fail_sync_redis)
    monkeypatch.setattr(aio_storage.redis, "Redis", make_async_client)
    monkeypatch.setattr(aio_storage, "AsyncRedisBuffer", make_buffer)
    return events, clients


@_requires_redis
@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncRedisListStorage", "AsyncRedisSetStorage"],
)
async def test_async_redis_init_avoids_sync_client_and_uses_async_pool(monkeypatch, storage_cls_name):
    """AsyncRedisStorage must not construct a sync Redis client and must accept an async ConnectionPool."""

    def fail_sync_redis(*args, **kwargs):
        raise AssertionError("AsyncRedisStorage must not construct a synchronous Redis client or buffer")

    monkeypatch.setattr(sync_storage.redis, "Redis", fail_sync_redis)
    monkeypatch.setattr(sync_storage, "RedisBuffer", fail_sync_redis)

    storage_cls = getattr(aio_storage, storage_cls_name)
    pool = aio_storage.redis.ConnectionPool(host="localhost", port=6379)
    storage = storage_cls({"type": "aioredis", "redis": {"connection_pool": pool}}, name=b"async_pool")
    default_named = storage_cls(STORAGE_CONFIG_REDIS)
    try:
        assert isinstance(storage._redis, aio_storage.redis.Redis)
        assert storage._redis.connection_pool is pool
        assert isinstance(storage._buffer, aio_storage.AsyncRedisBuffer)
        assert storage._buffer.connection_pool is pool
        assert storage._name == b"async_pool"
        assert storage.initialized is True
        assert isinstance(default_named._name, bytes)
        assert len(default_named._name) == sync_storage._RANDOM_NAME_LENGTH
    finally:
        await storage.close()
        await default_named.close()
        await pool.aclose()


@_requires_redis
@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncRedisListStorage", "AsyncRedisSetStorage"],
)
async def test_async_redis_buffer_size_propagates_and_survives_pickle(monkeypatch, storage_cls_name):
    """Setting buffer_size or unpickling AsyncRedisStorage must update the underlying AsyncRedisBuffer."""
    _events, _clients = _patch_redis(monkeypatch)
    storage_cls = getattr(aio_storage, storage_cls_name)
    storage = storage_cls(STORAGE_CONFIG_REDIS, name=b"test_storage")

    storage.buffer_size = 17
    assert storage.buffer_size == 17
    assert storage.batch_size == 17
    assert storage._buffer.buffer_size == 17

    restored = pickle.loads(pickle.dumps(storage))
    assert restored._name == b"test_storage"
    assert restored.buffer_size == 17
    assert restored.batch_size == 17
    assert restored._buffer.buffer_size == 17

    storage.batch_size = 23
    assert storage.buffer_size == 23
    assert storage._buffer.buffer_size == 23
    await storage.empty_buffer()
    assert storage.buffer_size == 23
    assert storage.batch_size == 23
    assert storage._buffer.buffer_size == 23

    restored_after_batch = pickle.loads(pickle.dumps(storage))
    assert restored_after_batch.buffer_size == 23
    assert restored_after_batch.batch_size == 23
    assert restored_after_batch._buffer.buffer_size == 23


@_requires_redis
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


@_requires_redis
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


@_requires_redis
async def test_redis_client_without_aclose_is_rejected(monkeypatch):
    """redis-py before 5.0.1 must fail at setup, not when the index is closed."""
    monkeypatch.delattr(aio_storage.redis.Redis, "aclose")
    spec = importlib.util.spec_from_file_location("storage_with_old_redis", aio_storage.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for open_storage in (module.async_ordered_storage, module.async_unordered_storage):
        with pytest.raises(RuntimeError, match=r"redis-py 5\.0\.1 or newer"):
            await open_storage(STORAGE_CONFIG_REDIS, name=b"test_storage")


@_requires_mongo
@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncMongoListStorage", "AsyncMongoSetStorage"],
)
async def test_mongo_status_returns_parsed_config_and_keyspace_size(monkeypatch, storage_cls_name):
    """Async MongoDB storage status() must resolve _config and await size()."""
    monkeypatch.setenv("DATASKETCH_TEST_MONGO_HOST", "mongo.internal")
    client = MagicMock()
    client.close = AsyncMock()
    collection = client.get_default_database.return_value.get_collection.return_value
    collection.count_documents = AsyncMock(return_value=7)
    monkeypatch.setattr(aio_storage.pymongo, "AsyncMongoClient", MagicMock(return_value=client))

    config = {
        "type": "aiomongo",
        "mongo": {
            "host": {"env": "DATASKETCH_TEST_MONGO_HOST", "default": "localhost"},
            "port": 27017,
            "db": "lsh_status_db",
        },
    }
    storage_cls = getattr(aio_storage, storage_cls_name)
    storage = storage_cls(config, name="status_test")
    try:
        status = await storage.status()
    finally:
        await storage.close()

    assert status == {
        "host": "mongo.internal",
        "port": 27017,
        "db": "lsh_status_db",
        "keyspace_size": 7,
    }
    assert "keyspace_size" not in config["mongo"]
    assert "keyspace_size" not in storage.mongo_param
    collection.count_documents.assert_awaited_once_with({})


@_requires_mongo
@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncMongoListStorage", "AsyncMongoSetStorage"],
)
async def test_mongo_accepts_bytes_and_empty_names(monkeypatch, storage_cls_name):
    """AsyncMongoStorage must decode bytes names and fall back to a random name when empty."""
    clients = []

    def make_client(dsn, **kwargs):
        client = MagicMock()
        client.close = AsyncMock()
        clients.append((dsn, kwargs, client))
        return client

    monkeypatch.setattr(aio_storage.pymongo, "AsyncMongoClient", make_client)
    storage_cls = getattr(aio_storage, storage_cls_name)

    default_prefix = storage_cls(
        {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}},
        name=b"bytes_keys",
    )
    custom_prefix = storage_cls(
        {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017, "collection_prefix": "app_"}},
        name=b"bytes_keys",
    )
    empty_bytes = storage_cls(
        {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}},
        name=b"",
    )
    try:
        assert default_prefix._name == "bytes_keys"
        assert default_prefix._collection_name == "lsh_bytes_keys"
        assert custom_prefix._name == "bytes_keys"
        assert custom_prefix._collection_name == "app_bytes_keys"
        assert isinstance(empty_bytes._name, str)
        assert len(empty_bytes._name) == sync_storage._RANDOM_NAME_LENGTH
        assert empty_bytes._collection_name == f"lsh_{empty_bytes._name}"
    finally:
        await default_prefix.close()
        await custom_prefix.close()
        await empty_bytes.close()


@_requires_mongo
@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncMongoListStorage", "AsyncMongoSetStorage"],
)
async def test_mongo_copies_config_and_preserves_batch_size_on_pickle(monkeypatch, storage_cls_name):
    """Caller config mutations must not leak into AsyncMongoStorage, and pickle must keep batch_size."""
    calls = []

    def make_client(dsn, **kwargs):
        client = MagicMock()
        client.close = AsyncMock()
        collection = client.get_default_database.return_value.get_collection.return_value
        collection.count_documents = AsyncMock(return_value=3)
        calls.append((dsn, kwargs, client))
        return client

    monkeypatch.setattr(aio_storage.pymongo, "AsyncMongoClient", make_client)
    storage_cls = getattr(aio_storage, storage_cls_name)

    config = {
        "type": "aiomongo",
        "mongo": {
            "host": "mongo.internal",
            "port": 27017,
            "db": "lsh_db",
            "collection_prefix": "orig_",
            "args": {"tz_aware": False},
        },
    }
    storage = storage_cls(config, name=b"keys")
    storage.batch_size = 37

    # Mutate caller dict after construction; storage status() and unpickled copies must ignore it.
    config["mongo"]["host"] = "mutated.internal"
    config["mongo"]["db"] = "other_db"
    config["mongo"]["collection_name"] = "fixed_other"
    config["mongo"]["args"]["tz_aware"] = True

    restored = pickle.loads(pickle.dumps(storage))
    try:
        status = await storage.status()
        assert status == {
            "host": "mongo.internal",
            "port": 27017,
            "db": "lsh_db",
            "collection_prefix": "orig_",
            "keyspace_size": 3,
        }
        assert restored._name == "keys"
        assert restored._collection_name == "orig_keys"
        assert restored.batch_size == 37
        assert restored._buffer.batch_size == 37
        assert calls[-1][0] == "mongodb://mongo.internal:27017"
        assert calls[-1][1]["tz_aware"] is False
        assert "collection_name" not in restored.mongo_param
    finally:
        await storage.close()
        await restored.close()


@_requires_mongo
@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncMongoListStorage", "AsyncMongoSetStorage"],
)
async def test_mongo_status_omits_credentials_and_uri(monkeypatch, storage_cls_name):
    """Async MongoDB status() must return only safe fields and never expose credentials or URIs."""
    monkeypatch.setenv("DATASKETCH_TEST_MONGO_HOST", "mongo.internal")
    monkeypatch.setenv("DATASKETCH_TEST_MONGO_PASSWORD", "env-mongo-secret")
    monkeypatch.setenv("DATASKETCH_TEST_MONGO_URL", "mongodb://alice:uri-secret@mongo.internal:27017/lsh_db")
    client = MagicMock()
    client.close = AsyncMock()
    collection = client.get_default_database.return_value.get_collection.return_value
    collection.count_documents = AsyncMock(return_value=7)
    monkeypatch.setattr(aio_storage.pymongo, "AsyncMongoClient", MagicMock(return_value=client))

    storage_cls = getattr(aio_storage, storage_cls_name)

    host_config = {
        "type": "aiomongo",
        "mongo": {
            "host": {"env": "DATASKETCH_TEST_MONGO_HOST", "default": "localhost"},
            "port": 27017,
            "db": "lsh_status_db",
            "collection_prefix": "app_",
            "username": "alice",
            "password": {"env": "DATASKETCH_TEST_MONGO_PASSWORD", "default": "fallback-secret"},
            "args": {"tlsCertificateKeyFilePassword": "key-secret", "password": "arg-secret"},
        },
    }
    storage = storage_cls(host_config, name="status_creds")
    try:
        status = await storage.status()
    finally:
        await storage.close()

    assert status == {
        "host": "mongo.internal",
        "port": 27017,
        "db": "lsh_status_db",
        "collection_prefix": "app_",
        "keyspace_size": 7,
    }
    for secret in ("alice", "env-mongo-secret", "fallback-secret", "key-secret", "arg-secret"):
        assert secret not in repr(status)

    uri_configs = [
        {
            "type": "aiomongo",
            "mongo": {
                "url": "mongodb://bob:literal-uri-secret@mongo.internal:27017/lsh_db?authSource=admin",
                "password": "literal-mongo-secret",
            },
        },
        {
            "type": "aiomongo",
            "mongo": {
                "url": {"env": "DATASKETCH_TEST_MONGO_URL", "default": "mongodb://localhost:27017/lsh_db"},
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
            uri_status = await uri_storage.status()
        finally:
            await uri_storage.close()
        assert uri_status == expected
        assert "url" not in uri_status
        for secret in ("bob", "alice", "literal-uri-secret", "literal-mongo-secret", "uri-secret"):
            assert secret not in repr(uri_status)


@_requires_redis
@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncRedisListStorage", "AsyncRedisSetStorage"],
)
async def test_redis_status_returns_parsed_config_and_keyspace_size(monkeypatch, storage_cls_name):
    """Async Redis storage status() must be awaitable and report awaited keyspace_size."""
    monkeypatch.setenv("DATASKETCH_TEST_REDIS_HOST", "redis.internal")
    _events, clients = _patch_redis(monkeypatch)
    config = {
        "type": "aioredis",
        "redis": {
            "host": {"env": "DATASKETCH_TEST_REDIS_HOST", "default": "localhost"},
            "port": 6379,
        },
    }
    storage_cls = getattr(aio_storage, storage_cls_name)
    storage = storage_cls(config, name=b"status_test")
    clients[0].hlen = AsyncMock(return_value=5)
    try:
        status = await storage.status()
    finally:
        await storage.close()

    assert status == {
        "host": "redis.internal",
        "port": 6379,
        "keyspace_size": 5,
    }
    assert "keyspace_size" not in config["redis"]
    clients[0].hlen.assert_awaited_once_with(b"status_test")


@_requires_redis
@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncRedisListStorage", "AsyncRedisSetStorage"],
)
async def test_redis_status_omits_credentials(monkeypatch, storage_cls_name):
    """Async Redis status() must return only safe fields and never expose passwords or secrets."""
    monkeypatch.setenv("DATASKETCH_TEST_REDIS_HOST", "redis.internal")
    monkeypatch.setenv("DATASKETCH_TEST_REDIS_PASSWORD", "env-redis-secret")
    _events, clients = _patch_redis(monkeypatch)
    storage_cls = getattr(aio_storage, storage_cls_name)

    configs = [
        {
            "type": "aioredis",
            "redis": {
                "host": {"env": "DATASKETCH_TEST_REDIS_HOST", "default": "localhost"},
                "port": 6379,
                "db": 2,
                "ssl": True,
                "username": "redis-user",
                "password": {"env": "DATASKETCH_TEST_REDIS_PASSWORD", "default": "fallback-secret"},
                "ssl_password": "tls-key-secret",
            },
        },
        {
            "type": "aioredis",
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
        clients[idx].hlen = AsyncMock(return_value=5)
        try:
            status = await storage.status()
        finally:
            await storage.close()

        assert status == {
            "host": "redis.internal",
            "port": 6379,
            "db": 2,
            "ssl": True,
            "keyspace_size": 5,
        }
        for secret in ("redis-user", "env-redis-secret", "fallback-secret", "tls-key-secret", "literal-redis-secret"):
            assert secret not in repr(status)


@_requires_mongo
@pytest.mark.skipif(not DO_TEST_MONGO, reason="DO_TEST_MONGO not set")
@pytest.mark.parametrize(
    ("open_storage", "name", "values"),
    [
        (aio_storage.async_ordered_storage, "status_live_list", (b"v1", b"v2")),
        (aio_storage.async_unordered_storage, "status_live_set", (b"v1",)),
    ],
)
async def test_mongo_status_live(open_storage, name, values):
    """Verify async MongoDB status() against a live MongoDB server."""
    storage = await open_storage(STORAGE_CONFIG_MONGO, name=name)
    try:
        empty_status = await storage.status()
        assert empty_status["keyspace_size"] == 0

        await storage.insert(b"k1", *values)
        await storage.insert(b"k2", *values)
        status = await storage.status()
        assert status["keyspace_size"] == 2
        if MONGO_URL:
            assert "url" not in status
        else:
            assert status["host"] == "localhost"
            assert status["port"] == 27017
            assert status["db"] == "lsh_test"
    finally:
        await storage._collection.drop()
        await storage.close()


@_requires_redis
@pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
@pytest.mark.parametrize(
    ("open_storage", "name", "values"),
    [
        (aio_storage.async_ordered_storage, b"async_storage_status_list", (b"v1", b"v2")),
        (aio_storage.async_unordered_storage, b"async_storage_status_set", (b"v1",)),
    ],
)
async def test_redis_status_live(open_storage, name, values):
    """Verify async Redis status() against a live Redis server."""
    storage = await open_storage(STORAGE_CONFIG_REDIS, name=name)
    try:
        await storage._clear()
        empty_status = await storage.status()
        assert empty_status["keyspace_size"] == 0

        await storage.insert(b"k1", *values)
        await storage.insert(b"k2", *values)
        status = await storage.status()
        assert status == {
            "host": "localhost",
            "port": 6379,
            "keyspace_size": 2,
        }
    finally:
        await storage._clear()
        await storage.close()


if aio_storage.pymongo is not None:
    import pymongo

    class _InMemoryAsyncCursor:
        def __init__(self, docs):
            self._docs = list(docs)

        def __aiter__(self):
            async def _gen():
                for doc in self._docs:
                    yield dict(doc)

            return _gen()

    class _InMemoryAsyncMongoCollection:
        def __init__(self):
            self.docs = []
            self.find_filters = []
            self.delete_many_filters = []
            self.bulk_ops = []
            self.op_log = []

        def _matches(self, doc, flt):
            for k, v in flt.items():
                doc_val = doc.get(k)
                if isinstance(v, dict) and "$in" in v:
                    if isinstance(doc_val, list):
                        if not any(item in v["$in"] for item in doc_val):
                            return False
                    elif doc_val not in v["$in"]:
                        return False
                elif isinstance(doc_val, list):
                    if v not in doc_val:
                        return False
                elif doc_val != v:
                    return False
            return True

        async def insert_one(self, document):
            doc = dict(document)
            doc["_id"] = len(self.docs) + 1
            self.docs.append(doc)

        async def insert_many(self, documents, ordered=True):
            self.op_log.append("insert_many")
            for document in documents:
                doc = dict(document)
                doc["_id"] = len(self.docs) + 1
                self.docs.append(doc)

        async def delete_one(self, flt):
            for idx, doc in enumerate(self.docs):
                if self._matches(doc, flt):
                    self.docs.pop(idx)
                    return
            self.delete_many_filters.append(dict(flt))

        async def delete_many(self, flt):
            self.op_log.append(("delete_many", dict(flt)))
            self.delete_many_filters.append(dict(flt))
            self.docs = [doc for doc in self.docs if not self._matches(doc, flt)]

        async def find_one(self, flt):
            for doc in self.docs:
                if self._matches(doc, flt):
                    return dict(doc)
            return None

        async def update_one(self, flt, update):
            self.op_log.append("update_one")
            for doc in self.docs:
                if self._matches(doc, flt):
                    if "$set" in update:
                        doc.update(update["$set"])
                    return

        def find(self, filter=None, projection=None):
            flt = {} if filter is None else filter
            self.find_filters.append(dict(flt))
            matched = [doc for doc in self.docs if self._matches(doc, flt)]
            return _InMemoryAsyncCursor(matched)

        async def bulk_write(self, requests, ordered=True):
            self.op_log.append("bulk_write")
            for req in requests:
                self.bulk_ops.append(req)
                if isinstance(req, pymongo.DeleteOne):
                    await self.delete_one(req._filter)
                elif isinstance(req, pymongo.DeleteMany):
                    await self.delete_many(req._filter)
                elif isinstance(req, pymongo.UpdateOne):
                    doc = await self.find_one(req._filter)
                    if doc is None and req._upsert:
                        new_doc = dict(req._filter)
                        if "$setOnInsert" in req._doc:
                            new_doc.update(req._doc["$setOnInsert"])
                        await self.insert_one(new_doc)

    def _make_async_mongo_storage(monkeypatch, storage_cls, batch_size=10):
        coll = _InMemoryAsyncMongoCollection()
        client = MagicMock()
        client.close = AsyncMock()
        client.get_default_database.return_value.get_collection.return_value = coll
        monkeypatch.setattr(aio_storage.pymongo, "AsyncMongoClient", MagicMock(return_value=client))
        storage = storage_cls(STORAGE_CONFIG_MONGO, name=b"async_mongo_ops")
        storage.batch_size = batch_size
        return storage, coll, client


@_requires_mongo
async def test_async_mongo_set_buffered_remove_val_is_scoped_by_key(monkeypatch):
    """Buffered AsyncMongoSetStorage.remove_val() must only delete (key, val) and not affect other keys."""
    storage, coll, _client = _make_async_mongo_storage(monkeypatch, aio_storage.AsyncMongoSetStorage)
    try:
        await storage.insert(b"k1", b"shared", b"keep")
        await storage.insert(b"k2", b"shared")
        # Empty insert must be a no-op instead of raising IndexError.
        await storage.insert(b"k3")

        await storage.remove_val(b"k1", b"shared", buffer=True)
        await storage.empty_buffer()

        assert await storage.get(b"k1") == {b"keep"}
        assert await storage.get(b"k2") == {b"shared"}
        assert await storage.get(b"k3") == frozenset()
        assert all("key" in flt for flt in coll.delete_many_filters)

        # AsyncMongoSetStorage.remove() must actually delete keys (immediate and buffered).
        await storage.remove(b"k2")
        assert await storage.get(b"k2") == frozenset()
        await storage.remove(b"k1", buffer=True)
        await storage.empty_buffer()
        assert await storage.get(b"k1") == frozenset()
    finally:
        await storage.close()


@_requires_mongo
async def test_async_mongo_list_remove_val_removes_single_occurrence_and_drops_empty_doc(monkeypatch):
    """AsyncMongoListStorage.remove_val() must remove one occurrence and drop empty docs (immediate and buffered)."""
    storage, coll, _client = _make_async_mongo_storage(monkeypatch, aio_storage.AsyncMongoListStorage)
    try:
        await storage.insert(b"k1", b"a", b"b", b"a")
        await storage.insert(b"k2", b"a")

        # Immediate remove_val removes one occurrence.
        await storage.remove_val(b"k1", b"a", buffer=False)
        assert await storage.get(b"k1") == [b"b", b"a"]
        assert await storage.get(b"k2") == [b"a"]

        # Buffered remove_val removes the remaining occurrences and drops empty docs.
        await storage.remove_val(b"k1", b"b", buffer=True)
        await storage.remove_val(b"k1", b"a", buffer=True)
        await storage.remove_val(b"missing", b"z", buffer=True)
        await storage.empty_buffer()

        assert await storage.get(b"k1") == []
        assert not await storage.has_key(b"k1")
        assert await storage.get(b"k2") == [b"a"]
        assert [doc["key"] for doc in coll.docs] == [b"k2"]
    finally:
        await storage.close()


@_requires_mongo
async def test_async_mongo_buffer_preserves_causal_order_across_mixed_ops(monkeypatch):
    """Interleaved buffered inserts and deletes must flush in FIFO causal order so deleted entries do not resurrect."""
    # Ordered storage: insert(k1) then remove(k1) in the same buffer.
    list_storage, list_coll, _ = _make_async_mongo_storage(
        monkeypatch, aio_storage.AsyncMongoListStorage, batch_size=10
    )
    try:
        await list_storage.insert(b"k1", b"h1", b"h2", buffer=True)
        await list_storage.remove(b"k1", buffer=True)
        await list_storage.empty_buffer()
        assert await list_storage.get(b"k1") == []
        assert list_coll.docs == []
        assert [op if isinstance(op, str) else op[0] for op in list_coll.op_log] == ["insert_many", "delete_many"]
    finally:
        await list_storage.close()

    # Unordered storage: insert then remove_val in the same buffer.
    set_storage, set_coll, _ = _make_async_mongo_storage(
        monkeypatch, aio_storage.AsyncMongoSetStorage, batch_size=10
    )
    try:
        await set_storage.insert(b"k1", b"v1", buffer=True)
        await set_storage.insert(b"k2", b"v2", buffer=True)
        await set_storage.remove_val(b"k1", b"v1", buffer=True)
        await set_storage.remove_val(b"k2", b"v2", buffer=True)
        await set_storage.empty_buffer()
        assert await set_storage.get(b"k1") == frozenset()
        assert await set_storage.get(b"k2") == frozenset()
        assert set_coll.docs == []
        assert [op if isinstance(op, str) else op[0] for op in set_coll.op_log] == [
            "insert_many",
            "bulk_write",
            "delete_many",
            "delete_many",
        ]
    finally:
        await set_storage.close()


@_requires_mongo
async def test_async_mongo_getmany_batches_query_and_preserves_order(monkeypatch):
    """AsyncMongoListStorage and AsyncMongoSetStorage getmany() must use a single $in query and preserve key order."""
    list_storage, list_coll, _ = _make_async_mongo_storage(monkeypatch, aio_storage.AsyncMongoListStorage)
    try:
        await list_storage.insert(b"k1", b"h1", b"h2")
        await list_storage.insert(b"k2", b"h3")
        assert await list_storage.getmany() == []
        list_coll.find_filters.clear()

        result = await list_storage.getmany(b"k2", b"missing", b"k1")
        assert result == [[b"h3"], [], [b"h1", b"h2"]]
        assert list_coll.find_filters == [{"key": {"$in": [b"k2", b"missing", b"k1"]}}]
    finally:
        await list_storage.close()

    set_storage, set_coll, _ = _make_async_mongo_storage(monkeypatch, aio_storage.AsyncMongoSetStorage)
    try:
        await set_storage.insert(b"b1", b"k1", b"k2")
        await set_storage.insert(b"b2", b"k3")
        assert await set_storage.getmany() == []
        set_coll.find_filters.clear()

        result = await set_storage.getmany(b"b2", b"missing", b"b1")
        assert result == [{b"k3"}, set(), {b"k1", b"k2"}]
        assert set_coll.find_filters == [{"key": {"$in": [b"b2", b"missing", b"b1"]}}]
    finally:
        await set_storage.close()

