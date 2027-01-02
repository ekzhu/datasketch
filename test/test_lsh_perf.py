from __future__ import annotations

import numpy as np
import pytest

from datasketch import MinHash, MinHashLSH, MinHashLSHEnsemble, WeightedMinHashGenerator


@pytest.mark.parametrize("scheme", ["affine32", "affine64", "legacy"])
@pytest.mark.parametrize("prepickle", [False, True])
@pytest.mark.parametrize("use_hashfunc", [False, True])
def test_query_and_query_b_exact_parity(scheme, prepickle, use_hashfunc):
    hashfunc = (lambda b: b[:8]) if use_hashfunc else None
    lsh = MinHashLSH(num_perm=64, params=(16, 4), prepickle=prepickle, hashfunc=hashfunc)
    sketches = [
        MinHash.bulk([[f"doc{i}_t{j}".encode() for j in range(12)]], num_perm=64, scheme=scheme)[0] for i in range(60)
    ]
    for i, m in enumerate(sketches):
        lsh.insert(f"doc-{i}" if prepickle else i, m)

    # Check both indexed hits, near misses, and partial b.
    for m in sketches[:20]:
        expected_q = set(lsh.query(m))
        expected_b = lsh._query_b(m, 10)
        assert expected_b.issubset(expected_q)
        assert lsh._query_b(m, 16) == expected_q
        # Verify buffered query matches query().
        lsh.add_to_query_buffer(m)
        assert set(lsh.collect_query_buffer()) == expected_q

    miss = MinHash.bulk([[b"unmatched_x", b"unmatched_y"]], num_perm=64, scheme=scheme)[0]
    assert lsh.query(miss) == []
    assert lsh._query_b(miss, 16) == set()


def test_band_hashes_matches_custom_H_and_noncontiguous_and_weighted():
    mg = WeightedMinHashGenerator(dim=10, sample_size=32, seed=5)
    vecs = np.arange(1, 41, dtype=np.float32).reshape(4, 10)
    wms = [mg.minhash(v) for v in vecs]

    lsh = MinHashLSH(num_perm=32, params=(8, 4))
    for i, wm in enumerate(wms):
        lsh.insert(i, wm)
        expected_bands = [lsh._H(wm.hashvalues[s:e]) for s, e in lsh.hashranges]
        assert lsh._band_hashes(wm) == expected_bands
        assert lsh._band_hashes(wm, 5) == expected_bands[:5]

    # Non-contiguous array (reversed view) must match _H().
    m = MinHash(num_perm=32, seed=9)
    m.update_batch([b"alpha", b"beta", b"gamma"])
    m.hashvalues = m.hashvalues[::-1]
    expected_bands = [lsh._H(m.hashvalues[s:e]) for s, e in lsh.hashranges]
    assert lsh._band_hashes(m) == expected_bands

    # Monkeypatched _H must be respected (no fast-path bypass).
    calls = 0
    orig_H = lsh._H

    def spy_H(hs):
        nonlocal calls
        calls += 1
        return orig_H(hs)

    lsh._H = spy_H
    assert lsh._band_hashes(m) == expected_bands
    assert calls == lsh.b


def test_collect_query_buffer_incremental_intersection_and_edge_cases():
    lsh = MinHashLSH(num_perm=64, params=(16, 4))
    mhs = [MinHash.bulk([[f"k{i}_t{j}".encode() for j in range(10)]], num_perm=64)[0] for i in range(50)]
    for i, m in enumerate(mhs):
        lsh.insert(i, m)

    # Empty buffer returns [].
    assert lsh.collect_query_buffer() == []

    # Multi-query intersection matches repeated query() intersection.
    expected = set(lsh.query(mhs[0]))
    for m in mhs[1:15]:
        expected &= set(lsh.query(m))
        lsh.add_to_query_buffer(mhs[0])
    lsh.collect_query_buffer()

    for m in mhs[:15]:
        lsh.add_to_query_buffer(m)
    assert set(lsh.collect_query_buffer()) == expected

    # Disjoint queries short-circuit cleanly to [].
    miss = MinHash.bulk([[b"completely_absent_token"]], num_perm=64)[0]
    lsh.add_to_query_buffer(mhs[0])
    lsh.add_to_query_buffer(miss)
    assert lsh.collect_query_buffer() == []


def test_get_subset_counts_matches_full_counts_and_deduplicates_merged_keys():
    lsh1 = MinHashLSH(num_perm=64, params=(8, 8))
    lsh2 = MinHashLSH(num_perm=64, params=(8, 8))
    mhs = [MinHash.bulk([[f"g{i}_t{j}".encode() for j in range(10)]], num_perm=64)[0] for i in range(40)]
    for i, m in enumerate(mhs[:20]):
        lsh1.insert(i, m)
    for i, m in enumerate(mhs[20:]):
        lsh2.insert(i + 20, m)

    # Empty subset returns b empty dicts.
    assert lsh1.get_subset_counts() == [{} for _ in range(lsh1.b)]
    # Subset counts equal full counts when all keys are queried.
    assert lsh1.get_subset_counts(*range(20)) == lsh1.get_counts()
    # Subset counts over a slice match an index containing only those keys.
    sub_keys = [0, 5, 10, 15, 19]
    expected_sub = MinHashLSH(num_perm=64, params=(8, 8))
    for k in sub_keys:
        expected_sub.insert(k, mhs[k])
    assert lsh1.get_subset_counts(*sub_keys) == expected_sub.get_counts()

    # Overlapping merge with duplicate band hashes for the same key must deduplicate per band.
    lsh_overlap = MinHashLSH(num_perm=64, params=(8, 8))
    lsh_overlap.insert(0, mhs[0])
    lsh_other = MinHashLSH(num_perm=64, params=(8, 8))
    lsh_other.insert(0, mhs[0])
    lsh_overlap.merge(lsh_other, check_overlap=False)
    counts = lsh_overlap.get_subset_counts(0)
    # Key 0 appears twice in keys storage with identical band hashes, so each band counts it once.
    for band_counts in counts:
        assert all(v == 1 for v in band_counts.values())


def test_lsh_ensemble_query_b_integration():
    ens = MinHashLSHEnsemble(threshold=0.5, num_perm=64, num_part=4, m=4)
    mhs = [MinHash.bulk([[f"ens{i}_t{j}".encode() for j in range(12)]], num_perm=64)[0] for i in range(30)]
    entries = [(i, m, 10 + i) for i, m in enumerate(mhs)]
    ens.index(entries)
    found = set(ens.query(mhs[0], 10))
    assert 0 in found
