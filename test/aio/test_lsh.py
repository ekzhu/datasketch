import asyncio
import importlib.util
import os
import pickle
import random
import string
import sys
from itertools import chain, islice
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest
from pymongo import AsyncMongoClient, MongoClient
from pymongo.errors import ConfigurationError

from datasketch.aio import AsyncMinHashLSH
from datasketch.minhash import MinHash
from datasketch.weighted_minhash import WeightedMinHashGenerator

STORAGE_CONFIG_MONGO = {"type": "aiomongo"}
MONGO_URL = os.environ.get("MONGO_UNIT_TEST_URL")
if MONGO_URL:
    STORAGE_CONFIG_MONGO["mongo"] = {"url": MONGO_URL}
else:
    STORAGE_CONFIG_MONGO["mongo"] = {
        "host": "localhost",
        "port": 27017,
        "db": "lsh_test",
    }

STORAGE_CONFIG_REDIS = {
    "basename": b"async_lsh_test",
    "type": "aioredis",
    "redis": {"host": "localhost", "port": 6379},
    "prepickle": False,
}

DO_TEST_MONGO = os.environ.get("DO_TEST_MONGO") == "true"
DO_TEST_REDIS = os.environ.get("DO_TEST_REDIS") == "true"


def _clear_mongo():
    dsn = MONGO_URL or "mongodb://{host}:{port}".format(**STORAGE_CONFIG_MONGO["mongo"])
    MongoClient(dsn).drop_database(STORAGE_CONFIG_MONGO["mongo"]["db"])


async def _clear_redis():
    import redis.asyncio as redis

    r = redis.Redis(host="localhost", port=6379)
    async for key in r.scan_iter(match="async_lsh_test*"):
        await r.delete(key)
    await r.aclose()


@pytest.fixture(
    params=[
        pytest.param(
            STORAGE_CONFIG_MONGO,
            marks=pytest.mark.skipif(not DO_TEST_MONGO, reason="DO_TEST_MONGO not set"),
            id="mongo",
        ),
        pytest.param(
            STORAGE_CONFIG_REDIS,
            marks=pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set"),
            id="redis",
        ),
    ]
)
def storage_config(request):
    return request.param


@pytest.mark.asyncio
async def test_async_redis_explicit_false_returns_raw_keys():
    lsh = AsyncMinHashLSH(storage_config=STORAGE_CONFIG_REDIS, num_perm=16, params=(4, 4), prepickle=False)
    key = pickle.dumps("ordinary legacy key")
    signature = MinHash(16)
    lsh.hashtables = [
        Mock(get=AsyncMock(return_value=[key]), has_key=AsyncMock(return_value=True)) for _ in range(lsh.b)
    ]

    with pytest.raises(TypeError, match="bytes keys"):
        await lsh.insert("string key", signature)
    with patch("pickle.loads") as loads:
        assert await lsh.query(signature) == [key]
        assert await lsh._query_b(signature, lsh.b) == {key}
        loads.assert_not_called()


async def test_mongo_flush_error_closes_client(monkeypatch):
    from datasketch.aio.storage import AsyncMongoListStorage

    client = Mock()
    client.close = AsyncMock()
    monkeypatch.setattr("pymongo.AsyncMongoClient", Mock(return_value=client))
    storage = AsyncMongoListStorage({"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}})
    storage._buffer.execute = AsyncMock(side_effect=OSError("flush"))
    with pytest.raises(OSError, match="flush"):
        await storage.close()
    client.close.assert_awaited_once()


async def test_mongo_itemcounts_awaits_aggregate_cursor(monkeypatch):
    from datasketch.aio.storage import AsyncMongoListStorage

    docs = [{"_id": b"bucket_a", "count": 2}, {"_id": b"bucket_b", "count": 1}]
    cursor_closed = False

    class _FakeAsyncCommandCursor:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            nonlocal cursor_closed
            cursor_closed = True

        def __aiter__(self):
            async def _gen():
                for doc in docs:
                    yield doc

            return _gen()

    client = Mock()
    client.close = AsyncMock()
    collection = client.get_default_database.return_value.get_collection.return_value
    collection.aggregate = AsyncMock(return_value=_FakeAsyncCommandCursor())
    monkeypatch.setattr("pymongo.AsyncMongoClient", Mock(return_value=client))

    storage = AsyncMongoListStorage({"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}})
    counts = await storage.itemcounts()

    assert counts == {b"bucket_a": 2, b"bucket_b": 1}
    assert cursor_closed
    collection.aggregate.assert_awaited_once_with([{"$group": {"_id": "$key", "count": {"$sum": 1}}}])
    await storage.close()
    client.close.assert_awaited_once()


@pytest.mark.parametrize(
    ("version_tuple", "has_async_client"),
    [
        ((4, 8, 0), False),
        ((4, 12, 1), True),
        ((4, 13, 0, "b0"), True),
        ((4, 13, 0, ".dev0"), True),
    ],
)
async def test_mongo_client_below_4_13_is_rejected(monkeypatch, version_tuple, has_async_client):
    """PyMongo below 4.13 (including 4.12.1 with beta AsyncMongoClient) must fail at setup."""
    from datasketch.aio import storage as aio_storage

    monkeypatch.setattr(aio_storage.pymongo, "version_tuple", version_tuple)
    if not has_async_client:
        monkeypatch.delattr(aio_storage.pymongo, "AsyncMongoClient")
    spec = importlib.util.spec_from_file_location("storage_with_old_pymongo", aio_storage.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.pymongo is None
    config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}
    for open_storage in (module.async_ordered_storage, module.async_unordered_storage):
        with pytest.raises(RuntimeError, match=r"pymongo 4\.13 or newer"):
            await open_storage(config, name="test_storage")


@pytest.mark.parametrize(
    "version_tuple",
    [
        (4, 13, 0),
        (4, 13, 0, ".post1"),
        (4, 13, 1),
        (5, 0, 0),
    ],
)
async def test_mongo_client_4_13_and_newer_is_accepted(monkeypatch, version_tuple):
    """PyMongo 4.13 and newer with AsyncMongoClient passes the version guard."""
    from datasketch.aio import storage as aio_storage

    monkeypatch.setattr(aio_storage.pymongo, "version_tuple", version_tuple)
    spec = importlib.util.spec_from_file_location("storage_with_supported_pymongo", aio_storage.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    assert module.pymongo is not None
    client = Mock()
    client.close = AsyncMock()
    collection = client.get_default_database.return_value.get_collection.return_value
    collection.create_index = AsyncMock(return_value="key_1")
    monkeypatch.setattr(module.pymongo, "AsyncMongoClient", Mock(return_value=client))

    config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}
    storage = await module.async_ordered_storage(config, name="supported_version")
    await storage.close()
    client.close.assert_awaited_once()


async def test_mongo_rejects_motor_io_loop_arg():
    """Motor's io_loop option in mongo.args is rejected by PyMongo Async with ConfigurationError."""
    from datasketch.aio.storage import AsyncMongoListStorage, AsyncMongoSetStorage

    config = {
        "type": "aiomongo",
        "mongo": {"host": "localhost", "port": 27017, "args": {"io_loop": object()}},
    }
    for storage_cls in (AsyncMongoListStorage, AsyncMongoSetStorage):
        with pytest.raises(ConfigurationError, match="io_loop"):
            storage_cls(config, name="io_loop_test")

    lsh = AsyncMinHashLSH(num_perm=8, params=(2, 4), storage_config=config)
    with pytest.raises(ConfigurationError, match="io_loop"):
        await lsh
    assert lsh.keys is None
    assert lsh.hashtables is None


async def test_mongo_storage_loads_without_motor(monkeypatch):
    """The aiomongo backend must not require motor to be installed."""
    from datasketch.aio import storage as aio_storage

    monkeypatch.setitem(sys.modules, "motor", None)
    monkeypatch.setitem(sys.modules, "motor.motor_asyncio", None)
    spec = importlib.util.spec_from_file_location("storage_without_motor", aio_storage.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    client = Mock()
    client.close = AsyncMock()
    collection = client.get_default_database.return_value.get_collection.return_value
    collection.create_index = AsyncMock(return_value="key_1")
    monkeypatch.setattr(module.pymongo, "AsyncMongoClient", Mock(return_value=client))

    config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}
    storage = await module.async_ordered_storage(config, name="no_motor_keys")
    assert storage._collection_name == "lsh_no_motor_keys"
    await storage.close()
    client.close.assert_awaited_once()


async def test_mongo_collection_names_and_document_schema(monkeypatch):
    """Collection names and BSON document layout stay identical after switching to PyMongo Async."""
    created_collections = []
    inserted_docs = {}

    def make_client(*args, **kwargs):
        client = Mock()
        client.close = AsyncMock()

        def get_database(default_db):
            db = Mock()

            def get_collection(name):
                created_collections.append((default_db, name))
                inserted_docs[name] = []
                coll = Mock()
                coll.create_index = AsyncMock(return_value="key_1")
                coll.find_one = AsyncMock(return_value=None)

                async def insert_one(*, document):
                    inserted_docs[name].append(document)

                coll.insert_one = AsyncMock(side_effect=insert_one)
                return coll

            db.get_collection.side_effect = get_collection
            return db

        client.get_default_database.side_effect = get_database
        return client

    monkeypatch.setattr("pymongo.AsyncMongoClient", make_client)
    config = {
        "type": "aiomongo",
        "basename": b"compat",
        "mongo": {"host": "localhost", "port": 27017, "db": "lsh_db"},
    }
    m = MinHash(num_perm=8)
    m.update(b"sample")

    async with AsyncMinHashLSH(num_perm=8, params=(2, 4), storage_config=config, prepickle=False) as lsh:
        await lsh.insert(b"doc1", m)

    assert created_collections == [
        ("lsh_db", "lsh_compat_keys"),
        ("lsh_db", "lsh_compat_bucket_0"),
        ("lsh_db", "lsh_compat_bucket_1"),
    ]
    key_docs = inserted_docs["lsh_compat_keys"]
    assert len(key_docs) == 1
    assert key_docs[0]["key"] == b"doc1"
    band_hashes = key_docs[0]["vals"]
    assert len(band_hashes) == 2
    assert inserted_docs["lsh_compat_bucket_0"] == [{"key": band_hashes[0], "vals": b"doc1"}]
    assert inserted_docs["lsh_compat_bucket_1"] == [{"key": band_hashes[1], "vals": b"doc1"}]


@pytest.mark.parametrize("cancel", [False, True])
async def test_mongo_open_waits_for_indexes(monkeypatch, cancel):
    clients, indexes = [], []
    requested = asyncio.Event()

    def make_client(*args, **kwargs):
        client, index = Mock(), asyncio.get_running_loop().create_future()
        client.close = AsyncMock()
        client.get_default_database.return_value.get_collection.return_value.create_index.return_value = index
        clients.append(client)
        indexes.append(index)
        if len(indexes) % 3 == 0:
            requested.set()
        return client

    monkeypatch.setattr("pymongo.AsyncMongoClient", make_client)
    config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}
    lsh = AsyncMinHashLSH(num_perm=8, params=(2, 4), storage_config=config)
    async with asyncio.timeout(5):
        opening = asyncio.ensure_future(lsh)
        await requested.wait()
        indexes[0].set_result("key_1")
        await asyncio.sleep(0)
        assert not opening.done()

        if cancel:
            opening.cancel()
        else:
            indexes[1].set_exception(OSError("index failed"))
        with pytest.raises(asyncio.CancelledError if cancel else OSError):
            await opening
        assert indexes[2].cancelled()
        assert [client.close.await_count for client in clients] == [1, 1, 1]
        assert lsh.keys is None

        # The same index can be opened again.
        requested.clear()
        opening = asyncio.ensure_future(lsh)
        await requested.wait()
        for index in indexes[3:]:
            index.set_result("key_1")
        await opening
        assert lsh.keys is not None
        await lsh.close()
        assert [client.close.await_count for client in clients[3:]] == [1, 1, 1]


@pytest.mark.parametrize("params", [(0, 4), (2, 0), (-1, 4), (2, -1), (0, 0)])
def test_init_rejects_nonpositive_params(params):
    # Storage is only opened on await, so this needs no Mongo or Redis.
    with pytest.raises(ValueError, match="positive"):
        AsyncMinHashLSH(num_perm=8, params=params)


@pytest.mark.parametrize("params", [(2, 4), (1, 4), (8, 1)])
def test_init_accepts_positive_params(params):
    lsh = AsyncMinHashLSH(num_perm=8, params=params)
    assert (lsh.b, lsh.r) == params
    assert len(lsh.hashranges) == params[0]


def test_init_rejects_fixed_collection():
    config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017, "collection_name": "shared"}}
    with pytest.raises(ValueError, match="collection_prefix"):
        AsyncMinHashLSH(storage_config=config)


async def test_open_rejects_fixed_collection(monkeypatch):
    client = Mock()
    monkeypatch.setattr("pymongo.AsyncMongoClient", client)
    config = {"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}
    lsh = AsyncMinHashLSH(storage_config=config)
    config["mongo"]["collection_name"] = "shared"
    with pytest.raises(ValueError, match="collection_prefix"):
        await lsh
    client.assert_not_called()


def test_init_optimal_params():
    lsh = AsyncMinHashLSH(threshold=0.5, num_perm=8)
    assert lsh.b >= 1
    assert lsh.r >= 1
    assert lsh.b * lsh.r <= 8


@pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
async def test_redis_sessions_use_batch_size():
    m1, m2 = MinHash(16), MinHash(16)
    m1.update(b"a")
    m2.update(b"b")
    try:
        async with AsyncMinHashLSH(storage_config=STORAGE_CONFIG_REDIS, threshold=0.5, num_perm=16) as lsh:
            async with lsh.insertion_session(batch_size=1) as session:
                assert lsh.keys._buffer.buffer_size == 1
                assert all(t._buffer.buffer_size == 1 for t in lsh.hashtables)
                await session.insert(b"a", m1)
                await session.insert(b"b", m2)
                # With a batch size of 1 the first key is written before the session closes.
                assert await lsh.has_key(b"a")

            async with lsh.delete_session(batch_size=3) as session:
                assert lsh.keys._buffer.buffer_size == 3
                assert all(t._buffer.buffer_size == 3 for t in lsh.hashtables)
                await session.remove(b"a")
            assert not await lsh.has_key(b"a")
            assert await lsh.has_key(b"b")
    finally:
        await _clear_redis()


@pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
async def test_redis_sessions_keep_batch_size_when_reentered():
    m1, m2 = MinHash(16), MinHash(16)
    m1.update(b"a")
    m2.update(b"b")
    try:
        async with AsyncMinHashLSH(storage_config=STORAGE_CONFIG_REDIS, threshold=0.5, num_perm=16) as lsh:
            session = lsh.insertion_session(batch_size=1)
            async with session:
                await session.insert(b"a", m1)
            # Closing the session rebuilds the Redis pipelines.
            async with session:
                assert lsh.keys._buffer.buffer_size == 1
                assert all(t._buffer.buffer_size == 1 for t in lsh.hashtables)
                await session.insert(b"b", m2)

            session = lsh.delete_session(batch_size=1)
            async with session:
                await session.remove(b"a")
            async with session:
                assert lsh.keys._buffer.buffer_size == 1
                assert all(t._buffer.buffer_size == 1 for t in lsh.hashtables)
                await session.remove(b"b")
            assert not await lsh.has_key(b"a")
            assert not await lsh.has_key(b"b")
    finally:
        await _clear_redis()


class TestAsyncMinHashLSH:
    @pytest.fixture(autouse=True)
    async def cleanup(self, storage_config):
        yield
        if storage_config["type"] == "aiomongo":
            _clear_mongo()
        elif storage_config["type"] == "aioredis":
            await _clear_redis()

    async def test_init(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.8, prepickle=False) as lsh:
            assert await lsh.is_empty()
            b1, r1 = lsh.b, lsh.r

        async with AsyncMinHashLSH(
            storage_config=storage_config,
            threshold=0.8,
            weights=(0.2, 0.8),
            prepickle=False,
        ) as lsh:
            b2, r2 = lsh.b, lsh.r
        assert b1 < b2
        assert r1 > r2

    async def test_reopen(self, storage_config):
        lsh = AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16)
        sketch = MinHash(num_perm=16)
        sketch.update(b"data")
        async with lsh:
            original_keys = lsh.keys
            await lsh.insert(b"key", sketch)

        async with lsh:
            assert lsh.keys is not original_keys
            assert await lsh.query(sketch) == [b"key"]
            await lsh.remove(b"key")
            assert not await lsh.has_key(b"key")

    async def test__H(self, storage_config):
        for _l in range(2, 128 + 1, 16):
            m = MinHash()
            m.update(b"abcdefg")
            m.update(b"1234567")
            async with AsyncMinHashLSH(storage_config=storage_config, num_perm=128, prepickle=False) as lsh:
                await lsh.insert(b"m", m)
                sizes = []
                for ht in lsh.hashtables:
                    keys = await ht.keys()
                    for H in keys:
                        sizes.append(len(H))
                assert all(sizes[0] == s for s in sizes)

            if storage_config["type"] == "aioredis":
                await _clear_redis()

    async def test_insert(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            seq = [
                b"aahhb",
                b"aahh",
                b"aahhc",
                b"aac",
                b"kld",
                b"bhg",
                b"kkd",
                b"yow",
                b"ppi",
                b"eer",
            ]
            objs = [MinHash(16) for _ in range(len(seq))]
            for e, obj in zip(seq, objs):
                for i in e:
                    obj.update(bytes([i]))

            data = [(e, m) for e, m in zip(seq, objs)]
            for key, minhash in data:
                await lsh.insert(key, minhash)
            for t in lsh.hashtables:
                assert await t.size() >= 1
                items = []
                for H in await t.keys():
                    items.extend(await t.get(H))
                assert b"aahh" in items
                assert b"bhg" in items
            assert await lsh.has_key(b"aahh")
            assert await lsh.has_key(b"bhg")
            for i, H in enumerate(await lsh.keys.get(b"aahhb")):
                assert b"aahhb" in await lsh.hashtables[i].get(H)

            m3 = MinHash(18)
            with pytest.raises(ValueError):
                await lsh.insert(b"c", m3)

    async def test_insert_non_bytes_key_raises_error(self, storage_config):
        """Test that inserting non-bytes keys with prepickle=False raises TypeError."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")

            # Should raise TypeError when trying to insert with string key
            with pytest.raises(TypeError):
                await lsh.insert("string_key", m1)

            # Should raise TypeError when trying to insert with int key
            with pytest.raises(TypeError):
                await lsh.insert(123, m1)

    async def test_insert_duplicate_raises(self, storage_config):
        """Re-inserting an existing key must raise ValueError by default."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            m = MinHash(16)
            m.update(b"a")
            await lsh.insert(b"a", m)

            with pytest.raises(ValueError, match="already exists"):
                await lsh.insert(b"a", m)

    async def test_insert_check_duplication_false(self, storage_config):
        """`check_duplication=False` must bypass the existence check."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            m = MinHash(16)
            m.update(b"a")
            await lsh.insert(b"a", m)
            # Must not raise ValueError.
            await lsh.insert(b"a", m, check_duplication=False)
            assert await lsh.has_key(b"a")

    async def test_clear_is_scoped_and_reusable(self, storage_config):
        config = dict(storage_config, basename=b"async_lsh_test_clear")
        other = dict(storage_config, basename=b"async_lsh_test_clear_other")
        async with (
            AsyncMinHashLSH(storage_config=config, num_perm=16) as lsh,
            AsyncMinHashLSH(storage_config=other, num_perm=16) as neighbor,
        ):
            m = MinHash(16)
            m.update(b"value")
            for index in (lsh, neighbor):
                await index.insert(b"a", m)
                await index.insert(b"b", m)
            await lsh.clear()
            await lsh.clear()
            assert not await lsh.has_key(b"a")
            assert await lsh.query(m) == []
            assert set(await neighbor.query(m)) == {b"a", b"b"}
            replacement = MinHash(16, scheme="affine64")
            replacement.update(b"other")
            await lsh.insert(b"a", replacement)
            assert await lsh.query(replacement) == [b"a"]

    async def test_is_empty(self, storage_config):
        """is_empty() reflects insertions."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            assert await lsh.is_empty()

            m = MinHash(16)
            m.update(b"a")
            await lsh.insert(b"a", m)
            assert not await lsh.is_empty()

            await lsh.remove(b"a")
            assert await lsh.is_empty()

    async def test_query_many(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, num_perm=16) as lsh:
            a, b = MinHash(16), MinHash(16)
            a.update(b"a")
            b.update(b"b")
            await lsh.insert(b"a", a)
            sketches = [b, a, b]
            expected = [set(await lsh.query(m)) for m in sketches]
            actual = await lsh.query_many(iter(sketches), batch_size=2)
            assert list(map(set, actual)) == expected

    async def test_query(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            m3 = MinHash(16)
            m3.update(b"b")
            fs = (
                lsh.insert(b"a", m1, check_duplication=False),
                lsh.insert(b"b", m2, check_duplication=False),
                lsh.insert(b"b", m3, check_duplication=False),
            )
            await asyncio.gather(*fs)
            result = await lsh.query(m1)
            assert b"a" in result
            result = await lsh.query(m2)
            assert b"b" in result

            m3 = MinHash(18)
            with pytest.raises(ValueError):
                await lsh.query(m3)

    async def test_remove(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            m3 = MinHash(16)
            m3.update(b"a")
            await lsh.insert(b"a", m1)
            await lsh.insert(b"b", m2)
            await lsh.insert(b"a1", m3)

            await lsh.remove(b"a")
            assert not await lsh.has_key(b"a")
            assert await lsh.has_key(b"a1")
            hashtable_correct = False
            for table in lsh.hashtables:
                for H in await table.keys():
                    table_vals = await table.get(H)
                    assert len(table_vals) > 0
                    assert b"a" not in table_vals
                    if b"a1" in table_vals:
                        hashtable_correct = True
            assert hashtable_correct

            with pytest.raises(ValueError):
                await lsh.remove(b"c")

    async def test_pickle(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            await lsh.insert(b"a", m1)
            await lsh.insert(b"b", m2)
            pickled = pickle.dumps(lsh)

        async with pickle.loads(pickled) as lsh2:
            result = await lsh2.query(m1)
            assert b"a" in result
            result = await lsh2.query(m2)
            assert b"b" in result
            await lsh2.close()

    async def test_insertion_session(self, storage_config):
        def chunk(it, size):
            it = iter(it)
            return iter(lambda: tuple(islice(it, size)), ())

        _chunked_str = chunk((random.choice(string.ascii_lowercase) for _ in range(10000)), 4)
        seq = frozenset(
            chain(
                ("".join(s).encode() for s in _chunked_str),
                (
                    b"aahhb",
                    b"aahh",
                    b"aahhc",
                    b"aac",
                    b"kld",
                    b"bhg",
                    b"kkd",
                    b"yow",
                    b"ppi",
                    b"eer",
                ),
            )
        )
        objs = [MinHash(16) for _ in range(len(seq))]
        for e, obj in zip(seq, objs):
            for i in e:
                obj.update(bytes([i]))

        data = [(e, m) for e, m in zip(seq, objs)]

        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            async with lsh.insertion_session(batch_size=1000) as session:
                fs = (session.insert(key, minhash, check_duplication=False) for key, minhash in data)
                await asyncio.gather(*fs)

            for t in lsh.hashtables:
                assert await t.size() >= 1
                items = []
                for H in await t.keys():
                    items.extend(await t.get(H))
                assert b"aahhb" in items
                assert b"kld" in items
            assert await lsh.has_key(b"aahhb")
            assert await lsh.has_key(b"kld")
            for i, H in enumerate(await lsh.keys.get(b"aahh")):
                assert b"aahh" in await lsh.hashtables[i].get(H)

    async def test_remove_session(self, storage_config):
        def chunk(it, size):
            it = iter(it)
            return iter(lambda: tuple(islice(it, size)), ())

        _chunked_str = chunk((random.choice(string.ascii_lowercase) for _ in range(10000)), 4)
        seq = frozenset(
            chain(
                ("".join(s).encode() for s in _chunked_str),
                (
                    b"aahhb",
                    b"aahh",
                    b"aahhc",
                    b"aac",
                    b"kld",
                    b"bhg",
                    b"kkd",
                    b"yow",
                    b"ppi",
                    b"eer",
                ),
            )
        )
        objs = [MinHash(16) for _ in range(len(seq))]
        for e, obj in zip(seq, objs):
            for i in e:
                obj.update(bytes([i]))

        data = [(e, m) for e, m in zip(seq, objs)]
        keys_to_remove = (
            b"aahhb",
            b"aahh",
            b"aahhc",
            b"aac",
            b"kld",
            b"bhg",
            b"kkd",
            b"yow",
            b"ppi",
            b"eer",
        )
        keys_left = frozenset(seq) - frozenset(keys_to_remove)

        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            async with lsh.insertion_session(batch_size=1000) as session:
                fs = (session.insert(key, minhash, check_duplication=False) for key, minhash in data)
                await asyncio.gather(*fs)

            async with lsh.delete_session(batch_size=3) as session:
                fs = (session.remove(key) for key in keys_to_remove)
                await asyncio.gather(*fs)

            for t in lsh.hashtables:
                assert await t.size() >= 1
                items = []
                for H in await t.keys():
                    items.extend(await t.get(H))
                for key in keys_to_remove:
                    assert key not in items
                for key in keys_left:
                    assert key in items

            for key in keys_to_remove:
                assert not (await lsh.has_key(key))
            for key in keys_left:
                assert await lsh.has_key(key)

    async def test_count(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, num_perm=16) as lsh:
            assert await lsh.count() == 0
            m = MinHash(16)
            m.update(b"shared")
            await lsh.insert(b"a", m)
            await lsh.insert(b"b", m)
            assert await lsh.count() == 2
            await lsh.remove(b"a")
            assert await lsh.count() == 1
            await lsh.remove(b"b")
            assert await lsh.count() == 0

    async def test_get_counts(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            await lsh.insert(b"a", m1)
            await lsh.insert(b"b", m2)
            counts = await lsh.get_counts()
            assert len(counts) == lsh.b
            for table in counts:
                assert sum(table.values()) == 2

    @pytest.mark.parametrize("prepickle", [False, True])
    async def test_repeated_unchecked_key(self, storage_config, prepickle):
        async with AsyncMinHashLSH(
            storage_config=storage_config, num_perm=16, params=(4, 4), prepickle=prepickle
        ) as lsh:
            first, second = MinHash(16), MinHash(16)
            first.update(b"a")
            second.update(b"b")
            await lsh.insert(b"key", first)
            await lsh.insert(b"key", second, check_duplication=False)
            await lsh.insert(b"key", second, check_duplication=False)
            await lsh.insert(b"other", second)

            # A repeated (band, hash) still contributes just one key.
            counts = await lsh.get_subset_counts(b"key")
            assert all(sorted(band.values()) == [1, 1] for band in counts)

            await lsh.remove(b"key")
            assert not await lsh.has_key(b"key")
            assert await lsh.query(first) == []
            assert await lsh.query(second) == [b"other"]
            await lsh.remove(b"other")
            assert await lsh.is_empty()

    async def test_get_subset_counts(self, storage_config):
        """Test get_subset_counts which uses the getmany() method."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            m3 = MinHash(16)
            m3.update(b"c")
            await lsh.insert(b"a", m1)
            await lsh.insert(b"b", m2)
            await lsh.insert(b"c", m3)

            # Test get_subset_counts with a subset of keys
            subset_counts = await lsh.get_subset_counts(b"a", b"b")
            assert len(subset_counts) == lsh.b
            for table in subset_counts:
                assert sum(table.values()) == 2

            # Test with all keys
            all_counts = await lsh.get_subset_counts(b"a", b"b", b"c")
            assert len(all_counts) == lsh.b
            for table in all_counts:
                assert sum(table.values()) == 3

            # Test with single key
            single_counts = await lsh.get_subset_counts(b"a")
            assert len(single_counts) == lsh.b
            for table in single_counts:
                assert sum(table.values()) == 1

    async def test_unordered_storage_getmany(self, storage_config):
        """Exercise `getmany()` on hashtable (unordered / set-backed) storage.

        Without the polymorphic `_get_items` dispatch, Redis set-backed
        storage would inherit a `getmany` that sends LRANGE against set
        keys and fails with WRONGTYPE.
        """
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=False) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            await lsh.insert(b"a", m1)
            await lsh.insert(b"b", m2)

            hashtable = lsh.hashtables[0]
            hash_keys = await hashtable.keys()
            assert len(hash_keys) > 0

            results = await hashtable.getmany(*hash_keys)
            assert len(results) == len(hash_keys)
            combined = {v for items in results for v in items}
            assert b"a" in combined or b"b" in combined

    async def test_get_subset_counts_prepickle(self, storage_config):
        """get_subset_counts must pickle query keys to match prepickled storage."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            # Use non-bytes (str) keys that prepickle needs to serialize.
            await lsh.insert("a", m1)
            await lsh.insert("b", m2)

            subset_counts = await lsh.get_subset_counts("a", "b")
            assert len(subset_counts) == lsh.b
            for table in subset_counts:
                assert sum(table.values()) == 2

            single_counts = await lsh.get_subset_counts("a")
            assert len(single_counts) == lsh.b
            for table in single_counts:
                assert sum(table.values()) == 1

    @pytest.mark.skipif(not DO_TEST_MONGO, reason="MongoDB-specific test")
    async def test_arbitrary_url(self):
        config = {
            "type": "aiomongo",
            "mongo": {"url": MONGO_URL or "mongodb://localhost/lsh_test"},
        }
        async with AsyncMinHashLSH(storage_config=config, threshold=0.5, num_perm=16) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            await lsh.insert(b"a", m1)

        async with AsyncMongoClient(config["mongo"]["url"]) as client:
            database = client.get_default_database("lsh_test")
            collection_names = await database.list_collection_names()
            assert len(collection_names) > 0
            await client.drop_database(database.name)

    @pytest.mark.skipif(not DO_TEST_MONGO, reason="MongoDB-specific test")
    async def test_collection_prefix(self):
        config = STORAGE_CONFIG_MONGO.copy()
        config["mongo"] = config["mongo"].copy()
        config["mongo"]["collection_prefix"] = "unit_test_"
        async with AsyncMinHashLSH(storage_config=config, num_perm=16, params=(2, 8)) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            await lsh.insert(b"a", m1)
            assert await lsh.count() == 1
            assert [sum(table.values()) for table in await lsh.get_counts()] == [1, 1]
            assert await lsh.query(m1) == [b"a"]

        dsn = MONGO_URL or "mongodb://{host}:{port}/{db}".format(**config["mongo"])
        async with AsyncMongoClient(dsn) as client:
            names = await client.get_default_database("lsh_test").list_collection_names()
        assert sum(name.startswith("unit_test_") for name in names) == 3
        _clear_mongo()

    @pytest.mark.skipif(not DO_TEST_MONGO, reason="MongoDB-specific test")
    async def test_mongo_stored_layout_and_reopen_compatibility(self):
        """Verify collection names, stored documents, buffered deletion, and reopening an existing index."""
        config = {
            "type": "aiomongo",
            "basename": b"compat_idx",
            "mongo": STORAGE_CONFIG_MONGO["mongo"].copy(),
        }
        m1, m2, m3 = MinHash(16), MinHash(16), MinHash(16)
        m1.update(b"alpha")
        m2.update(b"beta")
        m3.update(b"gamma")

        async with AsyncMinHashLSH(storage_config=config, num_perm=16, params=(2, 8), prepickle=False) as lsh:
            await lsh.insert(b"k1", m1)
            async with lsh.insertion_session(batch_size=2) as session:
                await session.insert(b"k2", m2)
                await session.insert(b"k3", m3)

        dsn = MONGO_URL or "mongodb://{host}:{port}".format(**config["mongo"])
        db_name = config["mongo"].get("db", "db_0")
        with MongoClient(dsn) as sync_client:
            db = sync_client.get_default_database(db_name)
            names = set(db.list_collection_names())
            expected_names = {"lsh_compat_idx_keys", "lsh_compat_idx_bucket_0", "lsh_compat_idx_bucket_1"}
            assert expected_names <= names
            for coll_name in expected_names:
                assert "key_1" in db[coll_name].index_information()

            key_doc = db["lsh_compat_idx_keys"].find_one({"key": b"k1"}, {"_id": False})
            assert key_doc is not None
            assert isinstance(key_doc["vals"], list)
            assert len(key_doc["vals"]) == 2
            for band_idx, band_hash in enumerate(key_doc["vals"]):
                bucket_doc = db[f"lsh_compat_idx_bucket_{band_idx}"].find_one(
                    {"key": band_hash, "vals": b"k1"},
                    {"_id": False},
                )
                assert bucket_doc == {"key": band_hash, "vals": b"k1"}

        # Reopen the existing index with a fresh AsyncMinHashLSH instance.
        async with AsyncMinHashLSH(storage_config=config, num_perm=16, params=(2, 8), prepickle=False) as reopened:
            assert await reopened.count() == 3
            assert await reopened.has_key(b"k1")
            assert b"k1" in await reopened.query(m1)
            assert b"k2" in await reopened.query(m2)
            assert [sum(table.values()) for table in await reopened.get_counts()] == [3, 3]

            async with reopened.delete_session(batch_size=2) as session:
                await session.remove(b"k2")
                await session.remove(b"k3")

            assert await reopened.count() == 1
            assert await reopened.has_key(b"k1")
            assert not await reopened.has_key(b"k2")
            assert not await reopened.has_key(b"k3")
            assert await reopened.query(m1) == [b"k1"]
            assert [sum(table.values()) for table in await reopened.get_counts()] == [1, 1]


class TestWeightedMinHashLSH:
    @pytest.fixture(autouse=True)
    async def cleanup(self, storage_config):
        yield
        if storage_config["type"] == "aiomongo":
            _clear_mongo()
        elif storage_config["type"] == "aioredis":
            await _clear_redis()

    async def test_init(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.8, prepickle=False) as lsh:
            assert await lsh.is_empty()
            b1, r1 = lsh.b, lsh.r
        async with AsyncMinHashLSH(
            storage_config=storage_config,
            threshold=0.8,
            weights=(0.2, 0.8),
            prepickle=False,
        ) as lsh:
            b2, r2 = lsh.b, lsh.r
        assert b1 < b2
        assert r1 > r2

    async def test__H(self, storage_config):
        mg = WeightedMinHashGenerator(100, sample_size=128)
        for _l in range(2, mg.sample_size + 1, 16):
            m = mg.minhash(np.random.randint(1, 99999999, 100))
            async with AsyncMinHashLSH(storage_config=storage_config, num_perm=128, prepickle=False) as lsh:
                await lsh.insert(b"m", m)
                fs = (ht.keys() for ht in lsh.hashtables)
                hashtables = await asyncio.gather(*fs)
                sizes = [len(H) for H in hashtables]
                assert all(sizes[0] == s for s in sizes)

            if storage_config["type"] == "aioredis":
                await _clear_redis()

    async def test_insert(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=4, prepickle=False) as lsh:
            mg = WeightedMinHashGenerator(10, 4)
            m1 = mg.minhash(np.random.uniform(1, 10, 10))
            m2 = mg.minhash(np.random.uniform(1, 10, 10))
            await lsh.insert(b"a", m1)
            await lsh.insert(b"b", m2)
            for t in lsh.hashtables:
                assert await t.size() >= 1
                items = []
                for H in await t.keys():
                    items.extend(await t.get(H))
                assert b"a" in items
                assert b"b" in items
            assert await lsh.has_key(b"a")
            assert await lsh.has_key(b"b")
            for i, H in enumerate(await lsh.keys.get(b"a")):
                assert b"a" in await lsh.hashtables[i].get(H)

            mg = WeightedMinHashGenerator(10, 5)
            m3 = mg.minhash(np.random.uniform(1, 10, 10))
            with pytest.raises(ValueError):
                await lsh.insert(b"c", m3)

    async def test_query(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=4, prepickle=False) as lsh:
            mg = WeightedMinHashGenerator(10, 4)
            m1 = mg.minhash(np.random.uniform(1, 10, 10))
            m2 = mg.minhash(np.random.uniform(1, 10, 10))
            await lsh.insert(b"a", m1)
            await lsh.insert(b"b", m2)
            result = await lsh.query(m1)
            assert b"a" in result
            result = await lsh.query(m2)
            assert b"b" in result

            mg = WeightedMinHashGenerator(10, 5)
            m3 = mg.minhash(np.random.uniform(1, 10, 10))
            with pytest.raises(ValueError):
                await lsh.query(m3)

    async def test_remove(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=4, prepickle=False) as lsh:
            mg = WeightedMinHashGenerator(10, 4)
            m1 = mg.minhash(np.random.uniform(1, 10, 10))
            m2 = mg.minhash(np.random.uniform(1, 10, 10))
            await lsh.insert(b"a", m1)
            await lsh.insert(b"b", m2)

            await lsh.remove(b"a")
            assert not await lsh.has_key(b"a")
            for table in lsh.hashtables:
                for H in await table.keys():
                    table_vals = await table.get(H)
                    assert len(table_vals) > 0
                    assert b"a" not in table_vals

            with pytest.raises(ValueError):
                await lsh.remove(b"c")

    async def test_pickle(self, storage_config):
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=4, prepickle=False) as lsh:
            mg = WeightedMinHashGenerator(10, 4)
            m1 = mg.minhash(np.random.uniform(1, 10, 10))
            m2 = mg.minhash(np.random.uniform(1, 10, 10))
            await lsh.insert(b"a", m1)
            await lsh.insert(b"b", m2)
            pickled = pickle.dumps(lsh)

        async with pickle.loads(pickled) as lsh2:
            result = await lsh2.query(m1)
            assert b"a" in result
            result = await lsh2.query(m2)
            assert b"b" in result
            await lsh2.close()


class TestAsyncMinHashLSHWithPrepickle:
    """Test AsyncMinHashLSH with prepickle=True to verify string keys work."""

    @pytest.fixture(autouse=True)
    async def cleanup(self, storage_config):
        yield
        if storage_config["type"] == "aiomongo":
            _clear_mongo()
        elif storage_config["type"] == "aioredis":
            await _clear_redis()

    async def test_insert_query_with_string_keys(self, storage_config):
        """Test that string keys work with prepickle=True."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")

            # String keys should work with prepickle=True
            await lsh.insert("string_key_1", m1)
            await lsh.insert("string_key_2", m2)

            result = await lsh.query(m1)
            assert "string_key_1" in result

            result = await lsh.query(m2)
            assert "string_key_2" in result

    async def test_insert_with_int_keys(self, storage_config):
        """Test that integer keys work with prepickle=True."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")

            # Integer keys should work with prepickle=True
            await lsh.insert(123, m1)
            await lsh.insert(456, m2)

            result = await lsh.query(m1)
            assert 123 in result

            result = await lsh.query(m2)
            assert 456 in result

    async def test_pickle_with_prepickle_true(self, storage_config):
        """Test pickle/unpickle with prepickle=True."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            await lsh.insert("test_key", m1)
            pickled = pickle.dumps(lsh)

        async with pickle.loads(pickled) as lsh2:
            result = await lsh2.query(m1)
            assert "test_key" in result
            await lsh2.close()

    async def test_has_key_with_string_key_prepickle(self, storage_config):
        """has_key() must pickle the lookup key under prepickle=True to match storage."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True) as lsh:
            m = MinHash(16)
            m.update(b"a")
            await lsh.insert("string_key", m)

            assert await lsh.has_key("string_key")
            assert not await lsh.has_key("missing_key")

    async def test_remove_with_string_key_prepickle(self, storage_config):
        """remove() must pickle the key under prepickle=True so it actually removes."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True) as lsh:
            m = MinHash(16)
            m.update(b"a")
            await lsh.insert("string_key", m)
            assert await lsh.has_key("string_key")

            await lsh.remove("string_key")
            assert not await lsh.has_key("string_key")

            # Removing a non-existent key should still raise ValueError.
            with pytest.raises(ValueError):
                await lsh.remove("string_key")

    async def test_delete_session_with_string_key_prepickle(self, storage_config):
        """delete_session.remove() must work with string keys under prepickle=True."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True) as lsh:
            m1 = MinHash(16)
            m1.update(b"a")
            m2 = MinHash(16)
            m2.update(b"b")
            await lsh.insert("key1", m1)
            await lsh.insert("key2", m2)

            async with lsh.delete_session(batch_size=10) as session:
                await session.remove("key1")

            assert not await lsh.has_key("key1")
            assert await lsh.has_key("key2")

    async def test_insert_duplicate_prepickle(self, storage_config):
        """Duplicate detection must work for pickled (e.g. string) keys too."""
        async with AsyncMinHashLSH(storage_config=storage_config, threshold=0.5, num_perm=16, prepickle=True) as lsh:
            m = MinHash(16)
            m.update(b"a")
            await lsh.insert("k", m)

            with pytest.raises(ValueError, match="already exists"):
                await lsh.insert("k", m)

            # Bypass still works with string keys.
            await lsh.insert("k", m, check_duplication=False)


async def test_failed_insert_does_not_poison_async_scheme():
    m_affine = MinHash(16, scheme="affine32")
    m_affine.update(b"a")
    m_legacy = MinHash(16, scheme="legacy")
    m_legacy.update(b"b")

    lsh = AsyncMinHashLSH(num_perm=16, params=(2, 4), storage_config=STORAGE_CONFIG_REDIS, prepickle=False)
    lsh.keys = Mock(has_key=AsyncMock(return_value=False), insert=AsyncMock())
    lsh.hashtables = [Mock(insert=AsyncMock()) for _ in range(lsh.b)]
    with pytest.raises(TypeError, match="bytes keys"):
        await lsh.insert("str-key", m_affine)
    assert lsh._minhash_scheme is None

    lsh_prepickle = AsyncMinHashLSH(num_perm=16, params=(2, 4), storage_config={"type": "aiomongo"}, prepickle=True)
    lsh_prepickle.keys = Mock(has_key=AsyncMock(return_value=False), insert=AsyncMock())
    lsh_prepickle.hashtables = [Mock(insert=AsyncMock()) for _ in range(lsh_prepickle.b)]
    with pytest.raises(TypeError):
        await lsh_prepickle.insert(["unhashable"], m_affine)
    assert lsh_prepickle._minhash_scheme is None
    await lsh_prepickle.insert("leg", m_legacy)
    assert lsh_prepickle._minhash_scheme == "legacy"

    # Duplicate key check failure must not poison scheme.
    lsh_dup = AsyncMinHashLSH(num_perm=16, params=(2, 4), storage_config={"type": "aiomongo"}, prepickle=True)
    lsh_dup.keys = Mock(has_key=AsyncMock(return_value=True), insert=AsyncMock())
    lsh_dup.hashtables = [Mock(insert=AsyncMock()) for _ in range(lsh_dup.b)]
    with pytest.raises(ValueError, match="already exists"):
        await lsh_dup.insert("dup", m_affine)
    assert lsh_dup._minhash_scheme is None

    # Storage write error must not poison scheme.
    lsh_err = AsyncMinHashLSH(num_perm=16, params=(2, 4), storage_config={"type": "aiomongo"}, prepickle=True)
    lsh_err.keys = Mock(has_key=AsyncMock(return_value=False), insert=AsyncMock(side_effect=RuntimeError("io")))
    lsh_err.hashtables = [Mock(insert=AsyncMock()) for _ in range(lsh_err.b)]
    with pytest.raises(RuntimeError, match="io"):
        await lsh_err.insert("k", m_affine)
    assert lsh_err._minhash_scheme is None


async def test_pickle_preserves_learned_async_scheme():
    m_legacy = MinHash(16, scheme="legacy")
    m_legacy.update(b"a")
    m_affine = MinHash(16, scheme="affine32")
    m_affine.update(b"b")

    lsh = AsyncMinHashLSH(num_perm=16, params=(2, 4), storage_config={"type": "aiomongo"}, prepickle=True)
    serialized_key = pickle.dumps("leg")
    lsh.keys = Mock(
        has_key=AsyncMock(return_value=False),
        insert=AsyncMock(),
        remove=AsyncMock(),
        close=AsyncMock(),
    )
    lsh.hashtables = [
        Mock(
            insert=AsyncMock(),
            get=AsyncMock(return_value=[serialized_key]),
            close=AsyncMock(),
        )
        for _ in range(lsh.b)
    ]
    await lsh.insert("leg", m_legacy)
    assert lsh._minhash_scheme == "legacy"

    restored = pickle.loads(pickle.dumps(lsh))
    assert restored._minhash_scheme == "legacy"
    with pytest.raises(ValueError, match="MinHash scheme"):
        await restored.query(m_affine)


@pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
@pytest.mark.parametrize("buffer", [False, True], ids=["direct", "buffered"])
async def test_redis_list_storage_remove_val(buffer):
    from datasketch.aio.storage import async_ordered_storage

    await _clear_redis()
    storage = await async_ordered_storage(STORAGE_CONFIG_REDIS, name=b"async_lsh_test_remove_val")
    try:
        await storage.insert(b"k", b"a", b"v", b"v", b"b")

        async def remove_val(val):
            await storage.remove_val(b"k", val, buffer=buffer)
            if buffer:
                await storage.empty_buffer()

        # Only one occurrence of a repeated value is removed per call.
        await remove_val(b"v")
        assert await storage.get(b"k") == [b"a", b"v", b"b"]
        await remove_val(b"v")
        assert await storage.get(b"k") == [b"a", b"b"]

        await remove_val(b"a")
        await remove_val(b"b")
        assert await storage.get(b"k") == []
        assert b"k" not in await storage.keys()
        assert not await storage.has_key(b"k")
        if buffer:
            await storage.insert(b"k", b"old", buffer=True)
            await storage.remove_val(b"k", b"old", buffer=True)
            await storage.insert(b"k", b"new", buffer=True)
            await storage.empty_buffer()
            assert await storage.has_key(b"k")
            assert await storage.get(b"k") == [b"new"]
    finally:
        await storage.close()
        await _clear_redis()


@pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
@pytest.mark.parametrize("buffer", [False, True], ids=["direct", "buffered"])
async def test_redis_set_storage_remove_val(buffer):
    from datasketch.aio.storage import async_unordered_storage

    await _clear_redis()
    storage = await async_unordered_storage(STORAGE_CONFIG_REDIS, name=b"async_lsh_test_remove_val")
    try:
        await storage.insert(b"k", b"a", b"b")
        for val, has_key in ((b"a", True), (b"b", False)):
            await storage.remove_val(b"k", val, buffer=buffer)
            if buffer:
                await storage.empty_buffer()
            assert await storage.has_key(b"k") == has_key
    finally:
        await storage.close()
        await _clear_redis()
