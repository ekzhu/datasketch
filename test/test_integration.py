import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

import datasketch.storage as storage_module
from datasketch.lsh import MinHashLSH
from datasketch.lshensemble import MinHashLSHEnsemble
from datasketch.minhash import MinHash
from datasketch.storage import ordered_storage
from datasketch.weighted_minhash import WeightedMinHashGenerator

STORAGE_CONFIG_REDIS = {
    "basename": b"lsh_test",
    "type": "redis",
    "redis": {"host": "localhost", "port": 6379},
}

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
DO_TEST_CASSANDRA = os.environ.get("DO_TEST_CASSANDRA") == "true"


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


@pytest.fixture(
    params=[
        pytest.param(
            STORAGE_CONFIG_REDIS,
            marks=pytest.mark.skipif(not DO_TEST_REDIS, reason="DO_TEST_REDIS not set"),
            id="redis",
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
