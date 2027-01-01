import os
import pickle
import uuid
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import numpy as np
import pytest

import datasketch.storage as storage_module
from datasketch.lsh import MinHashLSH
from datasketch.lshensemble import MinHashLSHEnsemble
from datasketch.minhash import MinHash
from datasketch.storage import ordered_storage, unordered_storage
from datasketch.weighted_minhash import WeightedMinHashGenerator

STORAGE_CONFIG_REDIS = {
    "basename": b"lsh_test",
    "type": "redis",
    "redis": {"host": "localhost", "port": 6379},
}

STORAGE_CONFIG_MONGO = {"type": "mongo"}
MONGO_URL = os.environ.get("MONGO_UNIT_TEST_URL")
if MONGO_URL:
    STORAGE_CONFIG_MONGO["mongo"] = {"url": MONGO_URL}
else:
    STORAGE_CONFIG_MONGO["mongo"] = {
        "host": "localhost",
        "port": 27017,
        "db": "lsh_sync_test",
    }
# The cleanup drops only the collections with the prefix of this test run.
MONGO_PREFIX = f"lsh_test_{uuid.uuid4().hex}_"
STORAGE_CONFIG_MONGO["mongo"]["collection_prefix"] = MONGO_PREFIX

STORAGE_CONFIG_CASSANDRA = {
    "basename": b"test",
    "type": "cassandra",
    "cassandra": {
        "seeds": ["127.0.0.1"],
        "keyspace": "lsh_test",
        "replication": {"class": "SimpleStrategy", "replication_factor": "1"},
        "drop_keyspace": True,
        "drop_tables": True,
    },
}

DO_TEST_REDIS = os.environ.get("DO_TEST_REDIS") == "true"
DO_TEST_MONGO = os.environ.get("DO_TEST_MONGO") == "true"
DO_TEST_CASSANDRA = os.environ.get("DO_TEST_CASSANDRA") == "true"


class _FakeMongoCursor:
    def __init__(self, docs):
        self._docs = list(docs)
        self._index = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def __iter__(self):
        return iter(self._docs)

    def __next__(self):
        if self._index >= len(self._docs):
            raise StopIteration
        doc = self._docs[self._index]
        self._index += 1
        return doc


def _mongo_matches(doc, filt):
    for field, condition in filt.items():
        if isinstance(condition, dict) and "$in" in condition:
            if doc.get(field) not in condition["$in"]:
                return False
        else:
            value = doc.get(field)
            if isinstance(value, list):
                if condition not in value and value != condition:
                    return False
            elif value != condition:
                return False
    return True


def _mongo_project(doc, projection):
    if not projection:
        return dict(doc)
    include_keys = {k for k, v in projection.items() if v}
    if include_keys:
        return {k: v for k, v in doc.items() if k in include_keys or (k == "_id" and projection.get("_id", True))}
    exclude_keys = {k for k, v in projection.items() if not v}
    return {k: v for k, v in doc.items() if k not in exclude_keys}


class _FakeMongoCollection:
    def __init__(self):
        self.docs = []
        self.indexes = []
        self._next_id = 1

    def create_index(self, keys):
        self.indexes.append(f"{keys}_1")
        return f"{keys}_1"

    def insert_one(self, document):
        stored = dict(document)
        stored["_id"] = self._next_id
        self._next_id += 1
        self.docs.append(stored)

    def insert_many(self, documents, ordered=True):
        for document in documents:
            self.insert_one(document)

    def update_one(self, filt, update, upsert=False):
        for doc in self.docs:
            if _mongo_matches(doc, filt):
                if "$set" in update:
                    doc.update(update["$set"])
                return
        if upsert:
            self.insert_one(update.get("$setOnInsert", {}))

    def delete_one(self, filt):
        for idx, doc in enumerate(self.docs):
            if _mongo_matches(doc, filt):
                del self.docs[idx]
                return

    def delete_many(self, filt):
        if not filt:
            self.docs.clear()
            return
        self.docs = [doc for doc in self.docs if not _mongo_matches(doc, filt)]

    def find(self, filter=None, projection=None):
        filt = filter or {}
        matched = [_mongo_project(doc, projection) for doc in self.docs if _mongo_matches(doc, filt)]
        return _FakeMongoCursor(matched)

    def find_one(self, filter=None, projection=None):
        filt = filter or {}
        for doc in self.docs:
            if _mongo_matches(doc, filt):
                return _mongo_project(doc, projection)
        return None

    def bulk_write(self, requests, ordered=False):
        for req in requests:
            if isinstance(req, storage_module.pymongo.UpdateOne):
                self.update_one(req._filter, req._doc, upsert=req._upsert)
            elif isinstance(req, storage_module.pymongo.DeleteMany):
                self.delete_many(req._filter)
            else:
                raise AssertionError(f"Unexpected bulk_write request: {req!r}")

    def aggregate(self, pipeline):
        docs = list(self.docs)
        for stage in pipeline:
            if "$group" in stage:
                spec = stage["$group"]
                groups = {}
                for doc in docs:
                    group_key = doc.get(spec["_id"].lstrip("$"))
                    groups.setdefault(group_key, []).append(doc)
                next_docs = []
                for group_key, members in groups.items():
                    row = {"_id": group_key}
                    if "count" in spec:
                        expr = spec["count"]["$sum"]
                        if expr == 1:
                            row["count"] = len(members)
                        else:
                            field = expr["$size"].lstrip("$")
                            row["count"] = sum(len(member[field]) for member in members)
                    next_docs.append(row)
                docs = next_docs
            elif "$count" in stage:
                field = stage["$count"]
                docs = [{field: len(docs)}] if docs else []
            else:
                raise AssertionError(f"Unexpected pipeline stage: {stage!r}")
        return _FakeMongoCursor(docs)


class _FakeMongoServer:
    def __init__(self):
        self.databases = {}
        self.clients = []

    def make_client(self, dsn, **kwargs):
        server = self

        class _FakeMongoClient:
            def __init__(self):
                self.dsn = dsn
                self.kwargs = kwargs
                self.closed = 0

            def get_default_database(self, default=None):
                db_name = urlsplit(dsn).path.lstrip("/") or default
                db = server.databases.setdefault(db_name, {})

                class _FakeDatabase:
                    def get_collection(self, name):
                        return db.setdefault(name, _FakeMongoCollection())

                    def list_collection_names(self):
                        return list(db.keys())

                return _FakeDatabase()

            def close(self):
                self.closed += 1

        client = _FakeMongoClient()
        self.clients.append(client)
        return client


@pytest.mark.skipif(storage_module.pymongo is None, reason="pymongo is unavailable")
def test_mongo_storage_config_and_lifecycle(monkeypatch):
    server = _FakeMongoServer()
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", server.make_client)
    monkeypatch.setenv("TEST_MONGO_HOST", "db.internal")

    configs = [
        (
            {"type": "mongo", "mongo": {"host": {"env": "TEST_MONGO_HOST", "default": "localhost"}, "port": 27018}},
            "mongodb://db.internal:27018",
            "lsh_items",
            {},
        ),
        (
            {
                "type": "mongo",
                "mongo": {"username": "u", "password": "p", "host": "h", "port": 27017, "collection_prefix": "pfx_"},
            },
            "mongodb://u:p@h:27017",
            "pfx_items",
            {},
        ),
        (
            {
                "type": "mongo",
                "mongo": {"replica_set": "rs0", "replica_set_nodes": "n1:1,n2:2", "collection_name": "fixed"},
            },
            "mongodb://n1:1,n2:2/?replicaSet=rs0",
            "fixed",
            {},
        ),
        (
            {"type": "mongo", "mongo": {"url": "mongodb://custom:27019/mydb", "args": {"appname": "ds"}}},
            "mongodb://custom:27019/mydb",
            "lsh_items",
            {"appname": "ds"},
        ),
    ]
    for config, expected_dsn, expected_coll, expected_kwargs in configs:
        storage = ordered_storage(config, name=b"items")
        assert storage._collection_name == expected_coll
        assert server.clients[-1].dsn == expected_dsn
        assert server.clients[-1].kwargs == expected_kwargs
        assert storage._collection.indexes == ["key_1"]
        storage.close()
        assert server.clients[-1].closed == 1

    # Invalid type is rejected.
    with pytest.raises(ValueError, match="not supported"):
        storage_module.MongoStorage({"type": "redis", "mongo": {}})

    # Index creation failure closes the client and propagates the error.
    failing_client = Mock()
    failing_coll = failing_client.get_default_database.return_value.get_collection.return_value
    failing_coll.create_index.side_effect = RuntimeError("index boom")
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", Mock(return_value=failing_client))
    with pytest.raises(RuntimeError, match="index boom"):
        ordered_storage({"type": "mongo", "mongo": {"host": "localhost", "port": 27017}}, name="broken")
    failing_client.close.assert_called_once()

    # close() still closes the client when flushing pending buffered writes fails.
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", server.make_client)
    storage = ordered_storage({"type": "mongo", "mongo": {"host": "localhost", "port": 27017}}, name="flush_err")
    storage._buffer.flush = Mock(side_effect=OSError("flush failed"))
    with pytest.raises(OSError, match="flush failed"):
        storage.close()
    assert server.clients[-1].closed == 1


@pytest.mark.skipif(storage_module.pymongo is None, reason="pymongo is unavailable")
def test_mongo_list_storage_operations(monkeypatch):
    server = _FakeMongoServer()
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", server.make_client)
    config = {"type": "mongo", "mongo": {"host": "localhost", "port": 27017, "db": "sync_db"}}
    storage = ordered_storage(config, name=b"keys")

    assert storage.size() == 0
    assert storage.keys() == []
    assert storage.itemcounts() == {}
    assert storage.get(b"missing") == []
    assert storage.getmany() == []
    assert not storage.has_key(b"k1")

    storage.insert(b"k1", b"a", b"v", b"v", b"b")
    storage.insert(b"k1", b"c")
    storage.insert(b"k2", b"x")
    assert storage.has_key(b"k1")
    assert set(storage.keys()) == {b"k1", b"k2"}
    assert storage.size() == 2
    assert storage.get(b"k1") == [b"a", b"v", b"v", b"b", b"c"]
    assert storage.itemcounts() == {b"k1": 5, b"k2": 1}

    got_many = storage.getmany(b"k2", b"missing", b"k1", b"missing")
    assert got_many == [[b"x"], [], [b"a", b"v", b"v", b"b", b"c"], []]
    got_many[1].append(b"mutated")
    assert got_many[3] == []

    # remove_val removes one occurrence at a time and deletes empty docs.
    storage.remove_val(b"k1", b"v")
    assert storage.get(b"k1") == [b"a", b"v", b"b", b"c"]
    storage.remove_val(b"k1", b"nonexistent")
    storage.remove_val(b"k1", b"c")
    assert storage.get(b"k1") == [b"a", b"v", b"b"]
    storage.remove_val(b"k2", b"x")
    assert not storage.has_key(b"k2")
    assert storage.size() == 1

    # Buffered operations preserve causal order across insert -> remove -> re-insert -> remove_val.
    storage.buffer_size = 2
    storage.insert(b"b1", b"one", buffer=True)
    storage.insert(b"b2", b"two", buffer=True)
    assert not storage.has_key(b"b1")
    storage.remove(b"b1", buffer=True)
    assert storage.has_key(b"b1")
    assert storage.has_key(b"b2")
    storage.insert(b"b1", b"three", buffer=True)
    storage.remove_val(b"b1", b"three", buffer=True)
    storage.empty_buffer()
    assert not storage.has_key(b"b1")
    assert storage.get(b"b2") == [b"two"]

    storage.remove()
    storage.remove(b"b2")
    assert not storage.has_key(b"b2")

    storage._clear()
    assert storage.size() == 0

    fixed = ordered_storage(
        {"type": "mongo", "mongo": {"host": "localhost", "port": 27017, "collection_name": "shared"}}
    )
    with pytest.raises(ValueError, match="fixed collection_name"):
        fixed._clear()

    storage.buffer_size = 7
    restored = pickle.loads(pickle.dumps(storage))
    assert restored.buffer_size == restored._buffer.buffer_size == 7
    assert restored._collection_name == "lsh_keys"
    storage.close()
    restored.close()
    fixed.close()


@pytest.mark.skipif(storage_module.pymongo is None, reason="pymongo is unavailable")
def test_mongo_set_storage_operations(monkeypatch):
    server = _FakeMongoServer()
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", server.make_client)
    config = {"type": "mongo", "mongo": {"host": "localhost", "port": 27017, "db": "sync_db"}}
    storage = unordered_storage(config, name=b"bucket_0")

    storage.insert(b"h1")
    assert storage.size() == 0

    storage.insert(b"h1", b"a", b"b", b"a")
    storage.insert(b"h2", b"a", b"c")
    assert storage.get(b"h1") == {b"a", b"b"}
    assert storage.get(b"h2") == {b"a", b"c"}
    assert set(storage.keys()) == {b"h1", b"h2"}
    assert storage.size() == 2
    assert storage.itemcounts() == {b"h1": 2, b"h2": 2}
    assert storage.getmany() == []
    many = storage.getmany(b"h1", b"missing", b"h1")
    assert many == [{b"a", b"b"}, set(), {b"a", b"b"}]
    many[0].add(b"z")
    assert many[2] == {b"a", b"b"}

    # remove_val scopes deletion to (key, val) and removes duplicate legacy docs.
    storage._collection.insert_one({"key": b"h1", "vals": b"a"})
    storage.remove_val(b"h1", b"a")
    assert storage.get(b"h1") == {b"b"}
    assert storage.get(b"h2") == {b"a", b"c"}
    storage.remove_val(b"h1", b"missing")

    # Buffered set writes and deletes preserve (key, val) scoping and order.
    storage.buffer_size = 2
    storage.insert(b"h3", b"x", b"y", buffer=True)
    storage.remove_val(b"h3", b"x", buffer=True)
    storage.remove_val(b"h2", b"a", buffer=True)
    storage.remove(b"h1", buffer=True)
    storage.empty_buffer()
    assert storage.get(b"h3") == {b"y"}
    assert storage.get(b"h2") == {b"c"}
    assert not storage.has_key(b"h1")

    storage._clear()
    assert storage.size() == 0
    storage.close()


@pytest.mark.skipif(storage_module.pymongo is None, reason="pymongo is unavailable")
def test_minhash_lsh_mongo_layout_and_workflows(monkeypatch):
    server = _FakeMongoServer()
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", server.make_client)

    # Fixed collection_name is rejected before any client is created.
    bad_config = {"type": "mongo", "mongo": {"host": "localhost", "port": 27017, "collection_name": "shared"}}
    with pytest.raises(ValueError, match="collection_prefix"):
        MinHashLSH(num_perm=8, params=(2, 4), storage_config=bad_config)
    assert server.clients == []

    config = {
        "type": "mongo",
        "basename": b"compat_idx",
        "mongo": {"host": "localhost", "port": 27017, "db": "lsh_db"},
    }
    lsh = MinHashLSH(num_perm=8, params=(2, 4), storage_config=config)
    m1, m2, empty = MinHash(8), MinHash(8), MinHash(8)
    m1.update(b"alpha")
    m2.update(b"beta")

    # prepickle defaults to False for mongo, requiring bytes keys.
    with pytest.raises(TypeError):
        lsh.insert("str_key", m1)

    lsh.insert(b"k1", m1)
    db = server.databases["lsh_db"]
    assert set(db.keys()) == {"lsh_compat_idx_keys", "lsh_compat_idx_bucket_0", "lsh_compat_idx_bucket_1"}
    key_doc = db["lsh_compat_idx_keys"].find_one({"key": b"k1"}, {"_id": False})
    assert key_doc["key"] == b"k1"
    band_hashes = key_doc["vals"]
    assert len(band_hashes) == 2
    assert list(db["lsh_compat_idx_bucket_0"].find({"key": band_hashes[0]}, {"_id": False})) == [
        {"key": band_hashes[0], "vals": b"k1"}
    ]
    assert list(db["lsh_compat_idx_bucket_1"].find({"key": band_hashes[1]}, {"_id": False})) == [
        {"key": band_hashes[1], "vals": b"k1"}
    ]

    with lsh.insertion_session(buffer_size=2) as session:
        session.insert(b"k2", m2)
        session.insert(b"empty", empty)
    assert lsh.count() == 3
    assert b"k1" in lsh.query(m1)
    lsh.add_to_query_buffer(m2)
    assert b"k2" in lsh.collect_query_buffer()
    assert [sum(t.values()) for t in lsh.get_counts()] == [3, 3]
    assert [sum(t.values()) for t in lsh.get_subset_counts(b"k1", b"k2")] == [2, 2]

    # Reopening via the same basename reads the persisted collections.
    reopened = MinHashLSH(num_perm=8, params=(2, 4), storage_config=config)
    assert reopened.count() == 3
    assert b"k1" in reopened.query(m1)

    # Removing an empty MinHash clears every band; deletion_session removes buffered keys.
    reopened.remove(b"empty")
    assert b"empty" not in reopened
    with reopened.deletion_session(buffer_size=2) as session:
        session.remove(b"k2")
    assert reopened.count() == 1
    assert reopened.query(m1) == [b"k1"]

    # Merge another MongoDB-backed index sharing a key and remove it cleanly.
    other_config = {
        "type": "mongo",
        "basename": b"other_idx",
        "mongo": {"host": "localhost", "port": 27017, "db": "lsh_db"},
    }
    other = MinHashLSH(num_perm=8, params=(2, 4), storage_config=other_config)
    other.insert(b"k1", m2)
    reopened.merge(other)
    assert reopened.query(m1) == [b"k1"]
    assert reopened.query(m2) == [b"k1"]
    reopened.remove(b"k1")
    assert reopened.count() == 0
    assert reopened.is_empty()

    # prepickle=True supports non-bytes keys.
    pickled_config = {
        "type": "mongo",
        "basename": b"prepickle_idx",
        "mongo": {"host": "localhost", "port": 27017, "db": "lsh_db"},
    }
    lsh_str = MinHashLSH(num_perm=8, params=(2, 4), storage_config=pickled_config, prepickle=True)
    lsh_str.insert("doc-1", m1)
    assert lsh_str.query(m1) == ["doc-1"]
    lsh_restored = pickle.loads(pickle.dumps(lsh_str))
    assert lsh_restored.query(m1) == ["doc-1"]

    reopened.clear()
    assert reopened.count() == 0
    assert reopened.is_empty()


@pytest.mark.skipif(storage_module.pymongo is None, reason="pymongo is unavailable")
def test_mongo_restricted_keys_and_mixed_bucket(monkeypatch):
    server = _FakeMongoServer()
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", server.make_client)
    config = {"type": "mongo", "mongo": {"host": "localhost", "port": 27017}}
    index = MinHashLSH(num_perm=8, params=(2, 4), storage_config=config, prepickle=True)
    sketch = MinHash(8)
    sketch.update(b"apple")
    legacy = uuid.uuid4()
    try:
        with pytest.raises(TypeError, match="UUID"):
            index.insert(legacy, sketch)
        assert index.is_empty()
        index.insert(str(legacy), sketch)
        assert index.query(sketch) == [str(legacy)]
        band = index.keys.get(pickle.dumps(str(legacy)))[0]
        index.hashtables[0].insert(band, pickle.dumps(legacy))
        with pytest.raises(pickle.UnpicklingError):
            index.query(sketch)
        with pytest.raises(TypeError, match="UUID"):
            index.remove(legacy)
    finally:
        index.close()


@pytest.mark.skipif(storage_module.pymongo is None, reason="pymongo is unavailable")
def test_minhash_lsh_mongo_pickle_after_config_change(monkeypatch):
    server = _FakeMongoServer()
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", server.make_client)

    config = {
        "type": "mongo",
        "basename": b"idx",
        "mongo": {"host": "localhost", "port": 27017, "db": "lsh_db", "args": {"tz_aware": False}},
    }
    m1, m2 = MinHash(8), MinHash(8)
    m1.update(b"alpha")
    m2.update(b"beta")
    lsh = MinHashLSH(num_perm=8, params=(2, 4), storage_config=config)
    lsh.insert(b"k1", m1)
    config["mongo"]["collection_name"] = "other"
    config["mongo"]["args"]["tz_aware"] = True

    restored = pickle.loads(pickle.dumps(lsh))
    assert restored.query(m1) == [b"k1"]
    assert server.clients[-1].kwargs["tz_aware"] is False
    restored.insert(b"k2", m2)
    assert restored.count() == 2
    assert set(server.databases["lsh_db"]) == {"lsh_idx_keys", "lsh_idx_bucket_0", "lsh_idx_bucket_1"}


@pytest.mark.skipif(storage_module.pymongo is None, reason="pymongo is unavailable")
def test_minhash_lsh_mongo_closes_clients(monkeypatch):
    server = _FakeMongoServer()
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", server.make_client)
    config = {
        "type": "mongo",
        "basename": b"close_idx",
        "mongo": {"host": "localhost", "port": 27017, "db": "lsh_db"},
    }

    # An index with two bands has three clients. close() writes the buffered operations first.
    lsh = MinHashLSH(num_perm=8, params=(2, 4), storage_config=config)
    lsh.keys.insert(b"k1", b"band", buffer=True)
    lsh.close()
    assert [client.closed for client in server.clients] == [1, 1, 1]
    assert len(server.databases["lsh_db"]["lsh_close_idx_keys"].docs) == 1

    # Every client is closed, even if one storage cannot write its operations.
    server.clients.clear()
    lsh = MinHashLSH(num_perm=8, params=(2, 4), storage_config=config)
    lsh.hashtables[1]._buffer.flush = Mock(side_effect=OSError("flush failed"))
    with pytest.raises(OSError, match="flush failed"):
        lsh.close()
    assert [client.closed for client in server.clients] == [1, 1, 1]

    # The clients that are already open are closed if a later collection fails to open.
    create_index = _FakeMongoCollection.create_index
    for failing in (2, 3):
        server.clients.clear()

        def fail(self, keys, failing=failing):
            if len(server.clients) == failing:
                raise RuntimeError("index boom")
            return create_index(self, keys)

        monkeypatch.setattr(_FakeMongoCollection, "create_index", fail)
        with pytest.raises(RuntimeError, match="index boom"):
            MinHashLSH(num_perm=8, params=(2, 4), storage_config=config)
        assert [client.closed for client in server.clients] == [1] * failing


@pytest.mark.skipif(storage_module.pymongo is None, reason="pymongo is unavailable")
def test_ensemble_rejects_mongo(monkeypatch):
    client = Mock()
    monkeypatch.setattr(storage_module.pymongo, "MongoClient", client)
    with pytest.raises(ValueError, match="does not support MongoDB"):
        MinHashLSHEnsemble(storage_config={"type": "mongo", "mongo": {"host": "localhost", "port": 27017}})
    client.assert_not_called()


@pytest.mark.skipif(
    not hasattr(storage_module, "CassandraClient"),
    reason="cassandra-driver is unavailable",
)
def test_cassandra_schema_validation_and_set_upsert():
    client = object.__new__(storage_module.CassandraClient)
    client.storage_kind = "ordered"
    client._session = Mock(keyspace="lsh_test")
    client._session.prepare.return_value = "prepared-schema-query"
    client._session.execute.return_value = [
        SimpleNamespace(kind="partition_key", position=0, column_name="key"),
        SimpleNamespace(kind="clustering", position=0, column_name="value"),
        SimpleNamespace(kind="clustering", position=1, column_name="ts"),
        SimpleNamespace(kind="regular", position=-1, column_name="ignored"),
    ]

    client._validate_table_schema("lsh_table")
    assert client.schema_version == 2
    client._session.prepare.assert_called_once_with(client.QUERY_GET_TABLE_SCHEMA)
    client._session.execute.assert_called_once_with(
        "prepared-schema-query",
        ("lsh_test", "lsh_table"),
    )

    client._session.execute.return_value = [
        SimpleNamespace(kind="partition_key", position=0, column_name="key"),
        SimpleNamespace(kind="clustering", position=0, column_name="value"),
    ]
    with pytest.warns(RuntimeWarning, match="legacy schema version 1"):
        client._validate_table_schema("legacy_table")
    assert client.schema_version == 1

    client._session.execute.return_value = [
        SimpleNamespace(kind="partition_key", position=0, column_name="unexpected"),
    ]
    with pytest.raises(RuntimeError, match="incompatible primary key"):
        client._validate_table_schema("unknown_table")

    client._stmt_upsert = "set-upsert"
    client._execute = Mock()
    client.upsert(b"key", [b"same", b"same"])
    client._execute.assert_called_once_with(
        [
            ("set-upsert", (b"key", b"same")),
            ("set-upsert", (b"key", b"same")),
        ]
    )

    session = Mock()
    with (
        patch.object(storage_module.CassandraSharedSession, "get_session", return_value=session),
        patch.object(storage_module.c_cluster, "MonotonicTimestampGenerator", return_value=Mock()),
        patch.object(storage_module.CassandraClient, "_validate_table_schema") as validate_schema,
    ):
        storage_module.CassandraClient({}, b"table", 100)
    validate_schema.assert_called_once_with("lsh_table")


@pytest.mark.skipif(not hasattr(storage_module, "CassandraClient"), reason="cassandra-driver is unavailable")
@pytest.mark.parametrize("storage_kind", ["ordered", "unordered"])
@pytest.mark.parametrize("schema_version", [1, 2])
def test_cassandra_opens_legacy_and_current_tables(storage_kind, schema_version):
    session = Mock(keyspace="MixedCaseKeyspace")
    rows = [
        SimpleNamespace(kind="partition_key", position=0, column_name="key"),
        SimpleNamespace(kind="clustering", position=0, column_name="value"),
    ]
    if schema_version == 2:
        rows.append(SimpleNamespace(kind="clustering", position=1, column_name="ts"))
    session.execute.return_value = rows
    with patch.object(storage_module.CassandraSharedSession, "get_session", return_value=session):
        if storage_kind == "ordered" and schema_version == 1:
            with pytest.warns(RuntimeWarning, match="fresh basename"):
                client = storage_module.CassandraClient({}, b"ExAmPle", 100, storage_kind)
        else:
            client = storage_module.CassandraClient({}, b"ExAmPle", 100, storage_kind)
    assert session.execute.call_args.args[1] == ("MixedCaseKeyspace", "lsh_example")
    assert client.schema_version == schema_version
    assert client.storage_kind == storage_kind
    create = session.execute.call_args_list[0].args[0]
    if storage_kind == "ordered":
        assert "PRIMARY KEY (key, value, ts)" in create
    else:
        assert "PRIMARY KEY (key, value)" in create
    assert "DROP TABLE" not in create


@pytest.mark.skipif(not hasattr(storage_module, "CassandraClient"), reason="cassandra-driver is unavailable")
@pytest.mark.parametrize("storage_kind", ["ordered", "unordered"])
def test_cassandra_storage_passes_its_kind_to_the_client(storage_kind):
    storage_class = (
        storage_module.CassandraListStorage if storage_kind == "ordered" else storage_module.CassandraSetStorage
    )
    with patch.object(storage_module, "CassandraClient") as client:
        storage_class({"type": "cassandra", "cassandra": {}}, name=b"example", buffer_size=100)
    client.assert_called_once_with({}, b"example", 100, storage_kind)


@pytest.mark.skipif(not hasattr(storage_module, "CassandraClient"), reason="cassandra-driver is unavailable")
def test_cassandra_shared_select_buffer_returns_results_per_table():
    def execute_concurrent(_session, statements, concurrency):
        # Each row names the table and the key of its query.
        return [(True, [SimpleNamespace(value=(query.split()[5], key), ts=0)]) for query, (key,) in statements]

    session = Mock()
    session.prepare.side_effect = lambda query: query
    with (
        patch.object(storage_module.CassandraSharedSession, "get_session", return_value=session),
        patch.object(storage_module.CassandraClient, "_validate_table_schema"),
        patch.object(storage_module.c_concurrent, "execute_concurrent", side_effect=execute_concurrent) as execute,
    ):
        one = storage_module.CassandraClient({"shared_buffer": True}, b"one", 100)
        two = storage_module.CassandraClient({"shared_buffer": True}, b"two", 100)
        one.add_to_select_buffer([b"a"])
        two.add_to_select_buffer([b"b"])
        one.add_to_select_buffer([b"c"])
        assert one.collect_select_buffer() == [[("lsh_one", b"a")], [("lsh_one", b"c")]]
        assert two.collect_select_buffer() == [[("lsh_two", b"b")]]
        assert one.collect_select_buffer() == two.collect_select_buffer() == []
    execute.assert_called_once()


@pytest.mark.skipif(not DO_TEST_CASSANDRA, reason="DO_TEST_CASSANDRA not set")
def test_cassandra_legacy_ordering_and_new_storage_semantics():
    config = {
        **STORAGE_CONFIG_CASSANDRA,
        "cassandra": {**STORAGE_CONFIG_CASSANDRA["cassandra"], "drop_tables": False},
    }
    session = storage_module.CassandraSharedSession.get_session(**config["cassandra"])
    names = [b"compatlegacy", b"compatordered", b"compatset"]
    try:
        for name in names:
            session.execute(storage_module.CassandraClient.QUERY_DROP_TABLE.format("lsh_" + name.decode("ascii")))
        session.execute(storage_module.CassandraClient.QUERY_CREATE_TABLE.format("lsh_compatlegacy"))
        with pytest.warns(RuntimeWarning, match="legacy schema version 1"):
            legacy = storage_module.CassandraListStorage(config, name=names[0])
        legacy.insert(b"key", b"same", b"same")
        assert legacy.get(b"key") == [b"same"]

        ordered = storage_module.CassandraListStorage(config, name=names[1])
        ordered.insert(b"key", b"same", b"same")
        assert ordered.get(b"key") == [b"same", b"same"]

        bucket = storage_module.CassandraSetStorage(config, name=names[2])
        bucket.insert(b"key", b"same", b"same")
        bucket.insert(b"key", b"same")
        assert bucket.get(b"key") == {b"same"}
        assert bucket.itemcounts()[b"key"] == 1
    finally:
        for name in names:
            session.execute(storage_module.CassandraClient.QUERY_DROP_TABLE.format("lsh_" + name.decode("ascii")))


@pytest.mark.skipif(not DO_TEST_CASSANDRA, reason="DO_TEST_CASSANDRA not set")
def test_cassandra_ensemble():
    small, large = MinHash(num_perm=16), MinHash(num_perm=16)
    small.update(b"a")
    large.update_batch([b"b", b"c", b"d"])
    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=2, storage_config=STORAGE_CONFIG_CASSANDRA, prepickle=False)
    lsh.index([(b"small", small, 1), (b"large", large, 3)])
    assert b"small" in lsh
    assert list(lsh.query(small, 1)) == [b"small"]
    assert list(lsh.query(large, 3)) == [b"large"]


def _clear_redis_keys(pattern="lsh_test*"):
    if not DO_TEST_REDIS:
        return
    try:
        import redis

        r = redis.Redis(host="localhost", port=6379)
        for key in r.scan_iter(match=pattern):
            r.delete(key)
    except (ImportError, ConnectionError):
        pass  # Redis not available, skip cleanup


def _clear_mongo():
    if not DO_TEST_MONGO:
        return
    dsn = MONGO_URL or "mongodb://{host}:{port}".format(**STORAGE_CONFIG_MONGO["mongo"])
    default_db = STORAGE_CONFIG_MONGO["mongo"].get("db", "lsh_sync_test")
    with storage_module.pymongo.MongoClient(dsn) as client:
        database = client.get_default_database(default_db)
        for name in database.list_collection_names(filter={"name": {"$regex": f"^{MONGO_PREFIX}"}}):
            database.drop_collection(name)


@pytest.fixture(
    params=[
        pytest.param(
            STORAGE_CONFIG_REDIS,
            marks=pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set"),
            id="redis",
        ),
        pytest.param(
            STORAGE_CONFIG_MONGO,
            marks=pytest.mark.skipif(not DO_TEST_MONGO, reason="DO_TEST_MONGO not set"),
            id="mongo",
        ),
        pytest.param(
            STORAGE_CONFIG_CASSANDRA,
            marks=pytest.mark.skipif(not DO_TEST_CASSANDRA, reason="DO_TEST_CASSANDRA not set"),
            id="cassandra",
        ),
    ]
)
def storage_config(request):
    return request.param


class TestMinHashLSH:
    def teardown_method(self, method):
        _clear_redis_keys()
        _clear_mongo()

    @pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
    def test_clear_redis(self):
        import redis

        db = redis.Redis(**STORAGE_CONFIG_REDIS["redis"])
        lsh = MinHashLSH(num_perm=16, params=(4, 4), storage_config=STORAGE_CONFIG_REDIS)
        other = MinHashLSH(
            num_perm=16, params=(4, 4), storage_config={**STORAGE_CONFIG_REDIS, "basename": b"lsh_test_other"}
        )
        signature = MinHash(16)
        other.insert(b"shared", signature)
        db.set(b"lsh_test_unrelated", b"keep")
        existing_keys = set(db.scan_iter(match=b"lsh_test*"))
        lsh.insert(b"shared", signature)
        lsh.insert(b"second", signature)

        lsh.clear()
        lsh.clear()

        assert set(db.scan_iter(match=b"lsh_test*")) == existing_keys
        assert other.query(signature) == [b"shared"]
        assert lsh.query(signature) == []

    @pytest.mark.skipif(not DO_TEST_CASSANDRA, reason="DO_TEST_CASSANDRA not set")
    @pytest.mark.parametrize("basename", [b"mybucket", b"MixedCase"])
    def test_cassandra_reopens_existing_basename(self, basename):
        config = {**STORAGE_CONFIG_CASSANDRA, "basename": basename}
        signature = MinHash(num_perm=16)
        signature.update(b"value")
        lsh = MinHashLSH(num_perm=16, params=(4, 4), storage_config=config)
        lsh.insert(b"key", signature)

        config["cassandra"] = {**config["cassandra"], "drop_keyspace": False, "drop_tables": False}
        reopened = MinHashLSH(num_perm=16, params=(4, 4), storage_config=config)
        assert b"key" in reopened
        assert reopened.query(signature) == [b"key"]

    def test_init(self, storage_config):
        lsh = MinHashLSH(threshold=0.8, storage_config=storage_config, prepickle=False)
        assert lsh.is_empty()
        b1, r1 = lsh.b, lsh.r
        lsh = MinHashLSH(threshold=0.8, weights=(0.2, 0.8))
        b2, r2 = lsh.b, lsh.r
        assert b1 < b2
        assert r1 > r2

    @pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
    @pytest.mark.parametrize(
        ("encoding", "errors", "other_key"),
        [("latin-1", "strict", b"item-\xc3\xbf"), ("utf-8", "ignore", b"item-")],
    )
    def test_clear_redis_binary_keys(self, encoding, errors, other_key):
        import redis

        db = redis.Redis(**STORAGE_CONFIG_REDIS["redis"])
        config = {
            **STORAGE_CONFIG_REDIS,
            "redis": {
                **STORAGE_CONFIG_REDIS["redis"],
                "decode_responses": True,
                "encoding": encoding,
                "encoding_errors": errors,
            },
        }
        lsh = MinHashLSH(
            num_perm=16,
            params=(4, 4),
            storage_config=config,
            prepickle=False,
            hashfunc=lambda band: band.hex().encode(),
        )
        lsh.insert(b"item-\xff", MinHash(16))
        namespace = STORAGE_CONFIG_REDIS["basename"] + b"_keys"
        db.set(namespace + other_key, b"keep")

        lsh.clear()

        assert not db.exists(namespace + b"item-\xff")
        assert db.get(namespace + other_key) == b"keep"

    def test__H(self, storage_config):
        """Check _H output consistent bytes length given
        the same concatenated hash value size.
        """
        for _l in range(2, 128 + 1, 16):
            lsh = MinHashLSH(num_perm=128, storage_config=storage_config, prepickle=False)
            m = MinHash()
            m.update(b"abcdefg")
            m.update(b"1234567")
            lsh.insert(b"m", m)
            sizes = [len(H) for ht in lsh.hashtables for H in ht]
            assert all(sizes[0] == s for s in sizes)

            _clear_redis_keys()

    def test_insert(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert(b"a", m1)
        lsh.insert(b"b", m2)
        for t in lsh.hashtables:
            assert len(t) >= 1
            items = []
            for H in t:
                items.extend(t[H])
            assert b"a" in items
            assert b"b" in items
        assert b"a" in lsh
        assert b"b" in lsh
        for i, H in enumerate(lsh.keys[b"a"]):
            assert b"a" in lsh.hashtables[i][H]

    def test_ordered_storage_preserves_duplicate_values(self, storage_config):
        storage = ordered_storage(storage_config, name=b"lsh_test_duplicate_values")
        storage.insert(b"key", b"same", b"same")
        assert list(storage.get(b"key")) == [b"same", b"same"]

    def test_remove_empty_minhash_clears_every_band(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        empty = MinHash(16)
        lsh.insert(b"empty", empty)

        band_hashes = list(lsh.keys[b"empty"])
        assert len(band_hashes) == lsh.b
        assert len(set(band_hashes)) == 1

        lsh.remove(b"empty")
        assert b"empty" not in lsh.keys
        for band_hash, hashtable in zip(band_hashes, lsh.hashtables):
            assert b"empty" not in hashtable.get(band_hash)

    def test_insert_non_bytes_key_raises_error(self, storage_config):
        """Test that inserting non-bytes keys with prepickle=False raises TypeError."""
        lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        m1 = MinHash(16)
        m1.update(b"a")

        # Should raise TypeError when trying to insert with string key
        with pytest.raises(TypeError):
            lsh.insert("string_key", m1)

        # Should raise TypeError when trying to insert with int key
        with pytest.raises(TypeError):
            lsh.insert(123, m1)

    def test_query(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert(b"a", m1)
        lsh.insert(b"b", m2)
        result = lsh.query(m1)
        assert b"a" in result
        result = lsh.query(m2)
        assert b"b" in result
        m3 = MinHash(18)
        with pytest.raises(ValueError):
            lsh.query(m3)

    def test_query_buffer(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert(b"a", m1)
        lsh.insert(b"b", m2)
        lsh.add_to_query_buffer(m1)
        result = lsh.collect_query_buffer()
        assert b"a" in result
        lsh.add_to_query_buffer(m2)
        result = lsh.collect_query_buffer()
        assert b"b" in result
        m3 = MinHash(18)
        with pytest.raises(ValueError):
            lsh.add_to_query_buffer(m3)

    def test_remove(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert(b"a", m1)
        lsh.insert(b"b", m2)

        lsh.remove(b"a")
        assert b"a" not in lsh.keys
        for table in lsh.hashtables:
            for H in table:
                assert len(table[H]) > 0
                assert b"a" not in table[H]

        with pytest.raises(ValueError):
            lsh.remove(b"c")

    def test_get_subset_counts(self, storage_config):
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")

        lsh_c = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        lsh_c.insert(b"a", m1)
        lsh_c.insert(b"b", m2)
        lsh_m = MinHashLSH(threshold=0.5, num_perm=16)
        lsh_m.insert(b"a", m1)
        lsh_m.insert(b"b", m2)

        assert lsh_c.get_subset_counts(b"a") == lsh_m.get_subset_counts(b"a")
        assert lsh_c.get_subset_counts(b"b") == lsh_m.get_subset_counts(b"b")

    def test_insertion_session(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        data = [(b"a", m1), (b"b", m2)]
        with lsh.insertion_session() as session:
            for key, minhash in data:
                session.insert(key, minhash)
        for t in lsh.hashtables:
            assert len(t) >= 1
            items = []
            for H in t:
                items.extend(t[H])
            assert b"a" in items
            assert b"b" in items
        assert b"a" in lsh
        assert b"b" in lsh
        for i, H in enumerate(lsh.keys[b"a"]):
            assert b"a" in lsh.hashtables[i][H]

    def test_deletion_session(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        m3 = MinHash(16)
        m3.update(b"c")
        lsh.insert(b"a", m1)
        lsh.insert(b"b", m2)
        lsh.insert(b"c", m3)

        keys_to_delete = [b"a", b"b"]
        with lsh.deletion_session() as session:
            for key in keys_to_delete:
                session.remove(key)

        assert b"a" not in lsh.keys
        assert b"b" not in lsh.keys
        assert b"c" in lsh.keys

        for table in lsh.hashtables:
            for H in table:
                items = table[H]
                assert b"a" not in items
                assert b"b" not in items

    @pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set")
    def test_deletion_session_merged_key_redis(self):
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh = MinHashLSH(num_perm=16, params=(4, 4), storage_config=STORAGE_CONFIG_REDIS)
        other = MinHashLSH(
            num_perm=16, params=(4, 4), storage_config={**STORAGE_CONFIG_REDIS, "basename": b"lsh_test_other"}
        )
        lsh.insert(b"k", m1)
        lsh.insert(b"shared", m1)
        other.insert(b"k", m2)
        lsh.merge(other)

        with lsh.deletion_session() as session:
            session.remove(b"k")
        # The empty buckets of m2 are gone. The buckets shared with the other key stay.
        assert lsh.query(m1) == [b"shared"]
        assert lsh.query(m2) == []
        assert [list(table.values()) for table in lsh.get_counts()] == [[1]] * lsh.b

        with lsh.deletion_session() as session:
            session.remove(b"shared")
        assert lsh.is_empty()

    def test_count(self, storage_config):
        lsh = MinHashLSH(num_perm=16, params=(2, 8), storage_config=storage_config, prepickle=False)
        assert lsh.count() == 0
        m = MinHash(16)
        m.update(b"apple")
        lsh.insert(b"a", m)
        lsh.insert(b"b", m)
        assert lsh.count() == 2
        with lsh.insertion_session(buffer_size=10) as session:
            session.insert(b"c", m)
            assert lsh.count() == 2
        assert lsh.count() == 3
        lsh.remove(b"a")
        assert lsh.count() == 2
        lsh.clear()
        assert lsh.count() == 0

    def test_get_counts(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=16, storage_config=storage_config, prepickle=False)
        m1 = MinHash(16)
        m1.update(b"a")
        m2 = MinHash(16)
        m2.update(b"b")
        lsh.insert(b"a", m1)
        lsh.insert(b"b", m2)
        counts = lsh.get_counts()
        assert len(counts) == lsh.b
        for table in counts:
            assert sum(table.values()) == 2


class TestWeightedMinHashLSH:
    def teardown_method(self, method):
        _clear_redis_keys()
        _clear_mongo()

    def test_init(self, storage_config):
        lsh = MinHashLSH(threshold=0.8, storage_config=storage_config, prepickle=False)
        assert lsh.is_empty()
        b1, r1 = lsh.b, lsh.r

        lsh = MinHashLSH(
            threshold=0.8,
            weights=(0.2, 0.8),
            storage_config=storage_config,
            prepickle=False,
        )
        b2, r2 = lsh.b, lsh.r
        assert b1 < b2
        assert r1 > r2

    def test__H(self, storage_config):
        """Check _H output consistent bytes length given
        the same concatenated hash value size.
        """
        mg = WeightedMinHashGenerator(100, sample_size=128)
        for _l in range(2, mg.sample_size + 1, 16):
            m = mg.minhash(np.random.randint(1, 99999999, 100))
            lsh = MinHashLSH(num_perm=128, storage_config=storage_config, prepickle=False)
            lsh.insert(b"m", m)
            sizes = [len(H) for ht in lsh.hashtables for H in ht]
            assert all(sizes[0] == s for s in sizes)

            _clear_redis_keys()

    def test_insert(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=4, storage_config=storage_config, prepickle=False)
        mg = WeightedMinHashGenerator(10, 4)
        m1 = mg.minhash(np.random.uniform(1, 10, 10))
        m2 = mg.minhash(np.random.uniform(1, 10, 10))
        lsh.insert(b"a", m1)
        lsh.insert(b"b", m2)
        for t in lsh.hashtables:
            assert len(t) >= 1
            items = []
            for H in t:
                items.extend(t[H])
            assert b"a" in items
            assert b"b" in items
        assert b"a" in lsh
        assert b"b" in lsh
        for i, H in enumerate(lsh.keys[b"a"]):
            assert b"a" in lsh.hashtables[i][H]

        mg = WeightedMinHashGenerator(10, 5)
        m3 = mg.minhash(np.random.uniform(1, 10, 10))
        with pytest.raises(ValueError):
            lsh.insert(b"c", m3)

    def test_query(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=4, storage_config=storage_config, prepickle=False)
        mg = WeightedMinHashGenerator(10, 4)
        m1 = mg.minhash(np.random.uniform(1, 10, 10))
        m2 = mg.minhash(np.random.uniform(1, 10, 10))
        lsh.insert(b"a", m1)
        lsh.insert(b"b", m2)
        result = lsh.query(m1)
        assert b"a" in result
        result = lsh.query(m2)
        assert b"b" in result

        mg = WeightedMinHashGenerator(10, 5)
        m3 = mg.minhash(np.random.uniform(1, 10, 10))
        with pytest.raises(ValueError):
            lsh.query(m3)

    def test_remove(self, storage_config):
        lsh = MinHashLSH(threshold=0.5, num_perm=4, storage_config=storage_config, prepickle=False)
        mg = WeightedMinHashGenerator(10, 4)
        m1 = mg.minhash(np.random.uniform(1, 10, 10))
        m2 = mg.minhash(np.random.uniform(1, 10, 10))
        lsh.insert(b"a", m1)
        lsh.insert(b"b", m2)

        lsh.remove(b"a")
        assert b"a" not in lsh.keys
        for table in lsh.hashtables:
            for H in table:
                assert len(table[H]) > 0
                assert b"a" not in table[H]

        with pytest.raises(ValueError):
            lsh.remove(b"c")
