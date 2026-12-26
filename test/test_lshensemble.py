import pickle
import unittest
from unittest.mock import patch

import mockredis
import numpy as np
import pytest

from datasketch.lshensemble import MinHashLSHEnsemble
from datasketch.minhash import MinHash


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

    def test_index_redis(self):
        storage_config = {
            "type": "redis",
            "redis": {
                "host": "localhost",
                "port": 6379,
            },
        }
        with patch("redis.Redis", fake_redis):
            lsh = MinHashLSHEnsemble(threshold=0.8, storage_config=storage_config)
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
            lsh = MinHashLSHEnsemble(threshold=0.9, storage_config=storage_config)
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
