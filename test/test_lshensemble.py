import pickle
import re
import unittest
from unittest.mock import patch

import mockredis
import numpy as np
import pytest

from datasketch.lean_minhash import LeanMinHash
from datasketch.lshensemble import MinHashLSHEnsemble
from datasketch.minhash import MinHash
from datasketch.weighted_minhash import WeightedMinHashGenerator


def fake_redis(**kwargs):
    redis = mockredis.mock_redis_client(**kwargs)
    redis.connection_pool = None
    redis.response_callbacks = None
    return redis


class TestMinHashLSHEnsemble(unittest.TestCase):
    def test_init(self):
        lsh = MinHashLSHEnsemble(threshold=0.8)
        self.assertTrue(lsh.is_empty())

    def _data(self, count):
        sizes = np.random.randint(1, 100, count)
        for key, size in enumerate(sizes):
            m = MinHash()
            for i in range(size):
                m.update(("%d" % i).encode("utf8"))
            yield (key, m, size)

    def test_index(self):
        lsh = MinHashLSHEnsemble(threshold=0.8)
        lsh.index(self._data(64))
        self.assertFalse(lsh.is_empty())
        self.assertTrue(41 in lsh)

    def test_query(self):
        lsh = MinHashLSHEnsemble(threshold=0.9)
        data = list(self._data(64))
        lsh.index(data)
        for key, minhash, size in data:
            keys = lsh.query(minhash, size)
            self.assertTrue(key in keys)

    def test_pickle(self):
        lsh = MinHashLSHEnsemble(threshold=0.9)
        data = list(self._data(32))
        lsh.index(data)
        buf = pickle.dumps(lsh)
        lsh2 = pickle.loads(buf)
        for _key, minhash, size in data:
            keys1 = lsh.query(minhash, size)
            keys2 = lsh2.query(minhash, size)
            self.assertTrue(set(keys1) == set(keys2))

    def test_redis_explicit_false_keeps_serialized_bytes_as_keys(self):
        config = {"type": "redis", "redis": {"host": "localhost", "port": 6379}}
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=2, storage_config=config, prepickle=False)
            key = pickle.dumps("ordinary legacy key")
            signature = MinHash(16)
            signature.update(b"value")
            lsh.index([(key, signature, 1)])
            self.assertIn(key, lsh)
            self.assertEqual(list(lsh.query(signature, 1)), [key])

    def test_index_redis(self):
        storage_config = {
            "type": "redis",
            "redis": {
                "host": "localhost",
                "port": 6379,
            },
        }
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSHEnsemble(threshold=0.8, storage_config=storage_config, prepickle=True)
            lsh.index(self._data(64))
            self.assertFalse(lsh.is_empty())
            self.assertTrue(41 in lsh)

    def test_query_redis(self):
        storage_config = {
            "type": "redis",
            "redis": {
                "host": "localhost",
                "port": 6379,
            },
        }
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSHEnsemble(threshold=0.9, storage_config=storage_config, prepickle=True)
            data = list(self._data(64))
            lsh.index(data)
            for key, minhash, size in data:
                keys = lsh.query(minhash, size)
                self.assertTrue(key in keys)


@pytest.mark.parametrize("container", [list, tuple, lambda entries: (entry for entry in entries)])
@pytest.mark.parametrize("size", [0, -1])
@pytest.mark.parametrize("invalid_first", [True, False])
def test_index_rejects_nonpositive_sizes_without_mutating_index(container, size, invalid_first):
    minhash = MinHash(num_perm=16)
    minhash.update(b"token")
    entries = [("invalid", minhash, size), ("valid", minhash, 1)]
    if not invalid_first:
        entries.reverse()
    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=2)

    with pytest.raises(ValueError, match="Set size must be positive"):
        lsh.index(container(entries))

    assert lsh.is_empty()
    assert "invalid" not in lsh
    assert "valid" not in lsh
    lsh.index([("valid", minhash, 1)])
    assert list(lsh.query(minhash, 1)) == ["valid"]


def test_index_keeps_order_of_entries():
    entries = [("large", MinHash(), 50), ("small", MinHash(), 5), ("medium", MinHash(), 20)]
    before = list(entries)
    lsh = MinHashLSHEnsemble(threshold=0.8, num_part=2)
    lsh.index(entries)
    assert entries == before
    assert all(key in lsh for key, _, _ in entries)


@pytest.mark.parametrize("container", [list, tuple, lambda entries: (entry for entry in entries)])
@pytest.mark.parametrize("sizes", [(1, 10), (1, 1)], ids=["different-partitions", "same-partition"])
def test_index_rejects_duplicate_keys_without_mutating_index(container, sizes):
    minhash = MinHash(num_perm=16)
    minhash.update(b"apple")
    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=4, threshold=0.5)
    entries = [("b", minhash, 5), ("a", minhash, sizes[0]), ("a", minhash, sizes[1])]

    with pytest.raises(ValueError, match="already exists"):
        lsh.index(container(entries))

    assert lsh.is_empty()
    assert "a" not in lsh
    assert "b" not in lsh
    lsh.index([("a", minhash, 1), ("b", minhash, 10)])
    assert sorted(lsh.query(minhash, 1)) == ["a", "b"]


@pytest.mark.parametrize("container", [list, tuple, iter])
def test_index_rejects_wrong_minhash_length_before_inserting(container):
    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=4, threshold=0.5)
    valid = MinHash(num_perm=16)
    valid.update(b"apple")
    entries = [("a", valid, 1), ("b", MinHash(num_perm=8), 2)]

    with pytest.raises(ValueError, match="Expecting minhash with length 16, got 8"):
        lsh.index(container(entries))

    assert lsh.is_empty()
    assert "a" not in lsh
    lsh.index(container([("a", valid, 1), ("b", valid, 2)]))
    assert sorted(lsh.query(valid, 1)) == ["a", "b"]


@pytest.mark.parametrize("container", [list, tuple, lambda entries: (entry for entry in entries)])
@pytest.mark.parametrize("sizes", [(1, 100), (1, 1)], ids=["different-partitions", "same-partition"])
@pytest.mark.parametrize("schemes", [("affine32", "affine64"), ("affine32", "legacy")])
def test_index_rejects_mixed_schemes_without_mutating_index(container, sizes, schemes):
    first = MinHash(num_perm=16, scheme=schemes[0])
    first.update(b"apple")
    second = MinHash(num_perm=16, scheme=schemes[1])
    second.update(b"banana")
    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=4, threshold=0.5)
    entries = [("a", first, sizes[0]), ("b", second, sizes[1])]

    with pytest.raises(ValueError, match="MinHash scheme"):
        lsh.index(container(entries))

    assert lsh.is_empty()
    assert all(lower is None for lower in lsh.lowers)
    assert all(upper is None for upper in lsh.uppers)
    assert "a" not in lsh
    assert "b" not in lsh
    lsh.index(container([("a", first, sizes[0]), ("b", first, sizes[1])]))
    assert sorted(lsh.query(first, sizes[0])) == ["a", "b"]


@pytest.mark.parametrize("container", [list, tuple, lambda entries: (entry for entry in entries)])
@pytest.mark.parametrize("sizes", [(1, 100), (1, 1)], ids=["different-partitions", "same-partition"])
@pytest.mark.parametrize("bad_key", ["str_key", 123])
@pytest.mark.parametrize("invalid_first", [False, True])
def test_index_rejects_non_bytes_keys_without_mutating_non_dict_index(container, sizes, bad_key, invalid_first):
    storage_config = {"type": "redis", "redis": {"host": "localhost", "port": 6379}}
    m1 = MinHash(num_perm=16)
    m1.update(b"apple")
    m2 = MinHash(num_perm=16)
    m2.update(b"banana")
    entries = [(b"good", m1, sizes[0]), (bad_key, m2, sizes[1])]
    if invalid_first:
        entries.reverse()

    with patch("redis.Redis", fake_redis):
        lsh = MinHashLSHEnsemble(
            num_perm=16,
            num_part=2,
            m=4,
            threshold=0.5,
            storage_config=storage_config,
            prepickle=False,
        )
        with pytest.raises(TypeError, match="prepickle=False requires bytes keys for non-dict storage"):
            lsh.index(container(entries))

        assert lsh.is_empty()
        assert all(lower is None for lower in lsh.lowers)
        assert all(upper is None for upper in lsh.uppers)
        assert b"good" not in lsh

        # Index remains usable after fixing the keys.
        lsh.index(container([(b"good", m1, sizes[0]), (b"fixed", m2, sizes[1])]))
        assert b"good" in lsh
        assert b"fixed" in lsh
        assert b"good" in list(lsh.query(m1, sizes[0]))


@pytest.mark.parametrize("container", [list, iter])
@pytest.mark.parametrize("size", [1, 100])
@pytest.mark.parametrize("bad_key", [("doc", np.int64(3)), frozenset({("doc", np.int64(3))})])
def test_rejects_unsupported_member_before_writing_partitions(container, size, bad_key):
    index = MinHashLSHEnsemble(num_perm=16, num_part=2, m=2, prepickle=True)
    sketch = MinHash(16)
    sketch.update(b"apple")
    with pytest.raises(TypeError, match="unsupported member"):
        index.index(container([("first", sketch, 1), (bad_key, sketch, size)]))
    assert index.is_empty()
    assert all(bound is None for bound in index.lowers + index.uppers)
    index.index([("first", sketch, 1), (("doc", 3), sketch, size)])
    assert "first" in index
    assert ("doc", 3) in index


def test_index_allows_non_bytes_keys_for_dict_with_prepickle_false():
    m = MinHash(num_perm=16)
    m.update(b"apple")
    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=4, threshold=0.5, prepickle=False)
    lsh.index([("str_key", m, 1), (123, m, 100)])
    assert "str_key" in lsh
    assert 123 in lsh
    assert set(lsh.query(m, 1)) == {"str_key", 123}


def test_index_accepts_same_scheme_lean_and_minhash_and_rejects_mismatched_lean():
    m32 = MinHash(num_perm=16, scheme="affine32")
    m32.update(b"apple")
    m_legacy = MinHash(num_perm=16, scheme="legacy")
    m_legacy.update(b"apple")

    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=4, threshold=0.5)
    with pytest.raises(ValueError, match="MinHash scheme"):
        lsh.index([("a", m32, 1), ("b", LeanMinHash(m_legacy), 100)])
    assert lsh.is_empty()

    lsh.index([("a", m32, 1), ("b", LeanMinHash(m32), 100)])
    assert sorted(lsh.query(m32, 1)) == ["a", "b"]


def test_index_accepts_weighted_minhash_without_scheme():
    gen = WeightedMinHashGenerator(8, sample_size=16, seed=1)
    w1 = gen.minhash([1, 2, 0, 0, 3, 0, 0, 4])
    w2 = gen.minhash([1, 2, 0, 0, 3, 0, 0, 5])
    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=4, threshold=0.5)
    lsh.index([("w1", w1, 1), ("w2", w2, 100)])
    assert sorted(lsh.query(w1, 1)) == ["w1", "w2"]


@pytest.mark.parametrize("container", [list, tuple, lambda entries: (entry for entry in entries)])
def test_index_accepts_positive_sizes_for_each_container(container):
    minhash = MinHash(num_perm=16)
    minhash.update(b"token")
    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=2)

    lsh.index(container([("document", minhash, 1)]))

    assert not lsh.is_empty()
    assert "document" in lsh
    assert list(lsh.query(minhash, 1)) == ["document"]


@pytest.mark.parametrize("size", [0, -1])
@pytest.mark.parametrize("populated", [True, False], ids=["populated", "empty"])
def test_query_rejects_nonpositive_sizes(size, populated):
    minhash = MinHash(num_perm=16)
    minhash.update(b"token")
    lsh = MinHashLSHEnsemble(num_perm=16, num_part=2, m=4, threshold=0.5)
    if populated:
        lsh.index([("document", minhash, 1)])

    with pytest.raises(ValueError, match="Query size must be positive"):
        list(lsh.query(minhash, size))


def test_cassandra_table_names_are_unique_and_valid():
    config = {"type": "cassandra", "cassandra": {}}
    with patch("datasketch.lshensemble.MinHashLSH") as lsh:
        for basename in (b"a", b"sets_1", b"sets_2", b"x" * 100, b"x" * 101):
            MinHashLSHEnsemble(num_part=3, storage_config={**config, "basename": basename})
    names = [call.kwargs["storage_config"]["basename"] for call in lsh.call_args_list]
    # No underscores: CassandraClient drops the text between the first two of them.
    assert all(re.fullmatch(rb"[a-z0-9]+", name) for name in names)
    # Cassandra limits table names to 48 characters.
    assert {len(b"lsh_" + name + b"_bucket_ffff") for name in names} == {48}
    assert len(set(names)) == len(names)


if __name__ == "__main__":
    unittest.main()


def test_tied_partition_query_candidates():
    # Both cuts cost 10/3. Moving size 3 into the second interval drops a0.
    def signature(values):
        sketch = MinHash(num_perm=64, seed=1)
        for value in values:
            sketch.update(str(value).encode("ascii"))
        return sketch

    entries = [(f"a{i}", signature([i]), 1) for i in range(5)]
    entries.extend((f"b{i}", signature(range(i, i + 3)), 3) for i in range(4))
    entries.append(("c", signature(range(18)), 18))
    index = MinHashLSHEnsemble(threshold=0.8, num_perm=64, num_part=2)
    index.index(entries)
    assert list(index.uppers) == [3, 18]
    assert sorted(index.query(signature([0, 1]), 2)) == ["a0", "b0"]


@pytest.mark.parametrize("container", [list, iter])
@pytest.mark.parametrize("size", [1, 100])
@pytest.mark.parametrize("empty_first", [False, True])
def test_empty_raw_redis_key_leaves_ensemble_reusable(container, size, empty_first):
    sketch = MinHash(16)
    sketch.update(b"apple")
    entries = [(b"first", sketch, 1), (b"", sketch, size)]
    if empty_first:
        entries.reverse()
    with patch("redis.Redis", fake_redis):
        index = MinHashLSHEnsemble(
            num_perm=16, num_part=2, m=2, storage_config={"type": "redis", "redis": {}}, prepickle=False
        )
        with pytest.raises(ValueError, match="nonempty bytes"):
            index.index(container(entries))
        assert index.is_empty()
        assert all(bound is None for bound in index.lowers + index.uppers)
        index.index([(b"first", sketch, 1), (b"\x00", sketch, size)])
        assert b"first" in index
        assert b"\x00" in index


@pytest.mark.parametrize("config, prepickle", [({"type": "redis", "redis": {}}, True), ({"type": "dict"}, False)])
def test_empty_key_allowed_outside_raw_redis(config, prepickle):
    with patch("redis.Redis", fake_redis):
        index = MinHashLSHEnsemble(num_perm=16, num_part=2, m=2, storage_config=config, prepickle=prepickle)
        index.index([(b"", MinHash(16), 1)])
        assert b"" in index
