from __future__ import annotations

import pickle

import numpy as np
import pytest

from datasketch import MinHash, MinHashLSHForest, WeightedMinHashGenerator


@pytest.mark.parametrize("scheme", ["affine32", "affine64", "legacy"])
def test_incremental_index_small_and_large_batches(scheme):
    forest = MinHashLSHForest(num_perm=32, l=4)
    base_sketches = [
        MinHash.bulk([[f"base{i}_t{j}".encode() for j in range(10)]], num_perm=32, scheme=scheme)[0] for i in range(40)
    ]
    for i, m in enumerate(base_sketches):
        forest.add(i, m)
    forest.index()
    assert not forest.is_empty()
    for i, m in enumerate(base_sketches):
        assert i in forest.query(m, 5)

    # Calling index() again with no additions must keep sorted tables identical.
    before_tables = [list(t) for t in forest.sorted_hashtables]
    forest.index()
    assert forest.sorted_hashtables == before_tables

    # Adding keys whose bands collide with existing buckets still becomes searchable on index().
    forest.add("dup_band", base_sketches[0])
    assert "dup_band" not in forest.query(base_sketches[0], 50)
    forest.index()
    assert forest.sorted_hashtables == before_tables
    assert "dup_band" in forest.query(base_sketches[0], 50)

    # Small incremental batch (<= 32 new buckets) exercises insort path.
    small_batch = [
        MinHash.bulk([[f"small{i}_x{j}".encode() for j in range(8)]], num_perm=32, scheme=scheme)[0] for i in range(10)
    ]
    for i, m in enumerate(small_batch):
        forest.add(f"s{i}", m)
    forest.index()
    for t in forest.sorted_hashtables:
        assert t == sorted(forest.hashtables[forest.sorted_hashtables.index(t)])
    for i, m in enumerate(small_batch):
        assert f"s{i}" in forest.query(m, 5)

    # Larger incremental batch (> 32 new buckets) exercises Timsort merge path.
    large_batch = [
        MinHash.bulk([[f"large{i}_y{j}".encode() for j in range(8)]], num_perm=32, scheme=scheme)[0] for i in range(60)
    ]
    for i, m in enumerate(large_batch):
        forest.add(f"l{i}", m)
    forest.index()
    for ht, s in zip(forest.hashtables, forest.sorted_hashtables):
        assert s == sorted(ht)
    for i, m in enumerate(large_batch[:10]):
        assert f"l{i}" in forest.query(m, 5)


def test_incremental_index_pickle_and_legacy_without_pending():
    forest = MinHashLSHForest(num_perm=16, l=4)
    mhs = [MinHash.bulk([[f"p{i}_t{j}".encode() for j in range(6)]], num_perm=16)[0] for i in range(15)]
    for i, m in enumerate(mhs[:10]):
        forest.add(i, m)
    forest.index()

    # Round-trip pickle with pending attribute.
    forest.add(10, mhs[10])
    restored = pickle.loads(pickle.dumps(forest))
    assert 10 not in restored.query(mhs[10], 15)
    restored.index()
    forest.index()
    assert 10 in restored.query(mhs[10], 15)
    assert restored.sorted_hashtables == forest.sorted_hashtables

    # Simulate legacy pickle without _pending_buckets.
    forest.__dict__.pop("_pending_buckets", None)
    legacy = pickle.loads(pickle.dumps(forest))
    legacy.add(11, mhs[11])
    legacy.index()
    for ht, s in zip(legacy.hashtables, legacy.sorted_hashtables):
        assert s == sorted(ht)
    assert 11 in legacy.query(mhs[11], 20)


def test_band_hashes_override_noncontiguous_and_weighted():
    mg = WeightedMinHashGenerator(dim=8, sample_size=16, seed=2)
    wm = mg.minhash(np.arange(1, 9, dtype=np.float32))
    forest = MinHashLSHForest(num_perm=16, l=4)
    expected = [forest._H(wm.hashvalues[s:e]) for s, e in forest.hashranges]
    assert forest._band_hashes(wm.hashvalues) == expected
    forest.add("w", wm)
    forest.index()
    np.testing.assert_array_equal(forest.get_minhash_hashvalues("w"), wm.hashvalues)
    assert forest.query_ranked(wm, 1) == [("w", 1.0)]

    # Non-contiguous slice must match _H().
    m = MinHash(num_perm=16, seed=3)
    m.update_batch([b"a", b"b"])
    m.hashvalues = m.hashvalues[::-1]
    assert forest._band_hashes(m.hashvalues) == [forest._H(m.hashvalues[s:e]) for s, e in forest.hashranges]

    # Custom _H override must be called.
    calls = 0
    orig_H = forest._H

    def spy_H(hs):
        nonlocal calls
        calls += 1
        return orig_H(hs)

    forest._H = spy_H
    assert forest._band_hashes(m.hashvalues) == [orig_H(m.hashvalues[s:e]) for s, e in forest.hashranges]
    assert calls == forest.l


def test_query_ranked_nlargest_and_empty_forest():
    forest = MinHashLSHForest(num_perm=32, l=4)
    q = MinHash.bulk([[b"q0", b"q1", b"q2"]], num_perm=32)[0]
    assert forest.query_ranked(q, 5) == []

    shared = [f"common_{i}".encode() for i in range(7)]
    mhs = [MinHash.bulk([[*shared, f"r{i}".encode()]], num_perm=32)[0] for i in range(60)]
    for i, m in enumerate(mhs):
        forest.add(i, m)
    forest.index()
    ranked = forest.query_ranked(mhs[0], 5, num_candidates=40)
    assert len(ranked) == 5
    assert ranked[0] == (0, 1.0)
    assert type(ranked[0][1]) is float
    scores = [score for _, score in ranked]
    assert scores == sorted(scores, reverse=True)
